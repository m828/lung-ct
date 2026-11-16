"""Scoped feature capture and trainer-independent auxiliary forward/loss.

No image loading, mining, source split decisions or optimizer steps occur here.
The caller owns the projection head and includes it in the training optimizer.
"""
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F

from .losses import (component_descriptor, component_keep_loss,
                     differentiable_zero, highest_resolution, points_in_crop,
                     stop_key_contrastive)


class FeatureCapture:
    """Capture exactly one module output within one auxiliary forward scope."""
    def __init__(self, module):
        self.module = module
        self.feature = None
        self.handle = None

    def _capture(self, module, inputs, output):
        if not isinstance(output, torch.Tensor):
            raise ValueError('full-resolution decoder feature must be a tensor')
        self.feature = output

    def __enter__(self):
        if self.handle is not None:
            raise RuntimeError('feature capture scope cannot be re-entered')
        self.feature = None
        self.handle = self.module.register_forward_hook(self._capture)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.handle.remove()
        self.handle = None
        # The caller can retain a local feature tensor while computing its
        # graph. The capture object never keeps a previous forward alive.
        self.feature = None


@contextmanager
def independent_torch_rng(seed, devices=None):
    """Deterministic auxiliary dropout without changing the main RNG stream."""
    devices = [] if devices is None else list(devices)
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(int(seed))
        for device in devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(int(seed))
        yield


def intensity_views(array_czyx, rng, valid_mask=None):
    """Identity + intensity-only view; independent NumPy RNG is required."""
    if not isinstance(rng, np.random.RandomState):
        raise TypeError('pass a dedicated numpy RandomState (never global RNG)')
    clean = np.asarray(array_czyx, dtype=np.float32).copy()
    strong = clean * np.float32(rng.uniform(0.9, 1.1))
    strong = strong + np.float32(rng.uniform(-0.05, 0.05))
    noise = rng.normal(0, rng.uniform(0, 0.05), size=clean.shape).astype(np.float32)
    strong = strong + noise
    if valid_mask is not None:
        # Padding remains identical, rather than becoming random tissue.
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape == clean.shape[1:]:
            mask = mask[None]
        strong = np.where(mask, strong, clean)
    return clean, strong.astype(np.float32, copy=False)


def _slice_target(target, count):
    if isinstance(target, (tuple, list)):
        return [value[:count] for value in target]
    return target[:count]


def _has_valid_points(batch, key, count):
    if key not in batch or len(batch[key]) < count:
        return False
    shape = batch['data'].shape[-3:]
    for index in range(count):
        points = batch[key][index]
        if points is None or not points_in_crop(points, batch['crop_affines'][index], shape):
            return False
    return True


def _parameter_zero(network):
    return next(network.parameters()).sum() * 0.0


def auxiliary_loss(network, feature_module, projection, batch, variant,
                   segmentation_loss, weights=None, temperature=0.1):
    """Return (weighted loss, JSON-safe statistics) without optimizer mutation.

    Batch contract:
      data [V,1,Z,Y,X], target tensor or native deep-supervision list;
      core_points, ring_points_g2, ring_points_g3, crop_affines: lists[V];
      keep_points: lists[V], ALL GT points for the first two views, None for C;
      has_pair: bool, order [Gclean,Gstrong,Cclean,Cstrong] or GT-only two views.
    G2/G3 validity is checked jointly before forwarding. If either rule is
    invalid, all auxiliary variants use the same two-view GT-only fallback.
    Provider must additionally enforce its common image-valid/support checks.
    """
    if variant not in ('G1', 'G2', 'G3'):
        raise ValueError('auxiliary variant must be G1, G2 or G3')
    coefficients = {'aux_seg': 0.25, 'disc': 0.1, 'keep': 0.1}
    if weights is not None:
        unknown = set(weights) - set(coefficients)
        if unknown:
            raise ValueError('unknown loss weights: ' + str(sorted(unknown)))
        coefficients.update(weights)
    if any(not np.isfinite(value) or value < 0 for value in coefficients.values()):
        raise ValueError('loss weights must be finite and nonnegative')
    if batch is None:
        return _parameter_zero(network), {'mode': 'none', 'reason': 'no_batch',
                                           'aux_seg': 0., 'disc': 0., 'keep': 0., 'views': 0}
    if 'keep_points' not in batch:
        raise ValueError('explicit whole-GT keep_points are required')
    data = batch['data']
    if data.ndim != 5 or data.shape[1] != 1 or len(data) not in (2, 4):
        raise ValueError('auxiliary data must contain 2 or 4 CT views [V,1,Z,Y,X]')
    if len(batch['crop_affines']) != len(data) or len(batch['keep_points']) != len(data):
        raise ValueError('per-view geometry/keep metadata length mismatch')
    # keep needs the entire GT, not merely the (possibly capped) descriptor core.
    if not _has_valid_points(batch, 'keep_points', 2):
        return _parameter_zero(network), {'mode': 'none', 'reason': 'incomplete_gt',
                                           'aux_seg': 0., 'disc': 0., 'keep': 0., 'views': 0}
    pair_requested = bool(batch.get('has_pair', len(data) == 4))
    pair_valid = (pair_requested and len(data) == 4 and
                  _has_valid_points(batch, 'core_points', 4) and
                  _has_valid_points(batch, 'ring_points_g2', 4) and
                  _has_valid_points(batch, 'ring_points_g3', 4))
    count = 4 if pair_valid else 2
    reason = 'paired' if pair_valid else ('common_support_invalid' if pair_requested else 'gt_only')
    data = data[:count]
    target = _slice_target(batch['target'], count)
    with FeatureCapture(feature_module) as capture:
        logits = network(data)
        feature = capture.feature
        if feature is None:
            raise RuntimeError('decoder feature hook was not called by network')
        if feature.ndim != 5 or feature.shape[0] != count or feature.shape[-3:] != data.shape[-3:]:
            raise ValueError('selected feature must be full-resolution and match auxiliary inputs')
    seg = segmentation_loss(logits, target)
    if seg.ndim != 0:
        raise ValueError('segmentation_loss must return a scalar mean over auxiliary views')
    keep = component_keep_loss(logits, batch['keep_points'][:count], batch['crop_affines'][:count])
    disc = differentiable_zero(logits)
    disc_diagnostic = 0.0
    if pair_valid:
        ring_key = 'ring_points_g2' if variant == 'G2' else 'ring_points_g3'
        # G1 uses the G3 descriptor for diagnostic cost/capacity matching, but
        # it has no contrast gradient. All expensive CT forwards are shared.
        descriptions = torch.stack([
            component_descriptor(feature[index], batch['core_points'][index],
                                 batch[ring_key][index], batch['crop_affines'][index])
            for index in range(4)])
        projected = F.normalize(projection(descriptions), dim=-1, eps=1e-8)
        if variant == 'G1':
            with torch.no_grad():
                disc_diagnostic = float(stop_key_contrastive(projected.detach(), temperature))
        else:
            disc = stop_key_contrastive(projected, temperature)
            disc_diagnostic = float(disc.detach())
    total = (coefficients['aux_seg'] * seg + coefficients['keep'] * keep +
             coefficients['disc'] * disc)
    if not torch.isfinite(total):
        raise FloatingPointError('nonfinite CDSD-PM auxiliary loss')
    stats = {'mode': 'paired' if pair_valid else 'gt_only', 'reason': reason,
             'views': count, 'aux_seg': float(seg.detach()),
             'keep': float(keep.detach()), 'disc': float(disc.detach()),
             'disc_diagnostic': disc_diagnostic, 'total': float(total.detach())}
    return total, stats
