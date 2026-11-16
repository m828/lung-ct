"""Differentiable CDSD-PM losses; no upstream trainer or image IO imports.

Coordinates passed to this module are voxel centres in LPS millimetres.  Each
crop affine maps auxiliary input indices in Z,Y,X order to those coordinates.
The decoder feature must be at the *same* full resolution as that input.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def highest_resolution(logits):
    """Both UNETR++ and nnU-Net return a high-to-low deep-supervision list."""
    if isinstance(logits, (list, tuple)):
        if not logits:
            raise ValueError('empty deep-supervision outputs')
        return logits[0]
    return logits


def differentiable_zero(logits):
    return highest_resolution(logits).sum() * 0.0


def _world_points(points, affine, device, dtype):
    points = torch.as_tensor(points, dtype=torch.float64, device=device).detach()
    affine = torch.as_tensor(affine, dtype=torch.float64, device=device).detach()
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('world points must have shape [N,3]')
    if affine.shape != (4, 4) or not torch.isfinite(affine).all():
        raise ValueError('crop affine must be a finite 4x4 matrix')
    if not torch.isfinite(points).all():
        raise ValueError('nonfinite world points')
    inverse = torch.inverse(affine)
    coordinates = points @ inverse[:3, :3].T + inverse[:3, 3]
    return coordinates.to(dtype=dtype)


def points_in_crop(points, crop_affine, shape_zyx, tolerance=1e-4):
    """Check the interpolation grid's closed voxel-cell field of view.

    Grid-sample's border interpolation is used between an edge cell centre and
    that cell's outer face. Explicit CT padding is excluded by the provider's
    valid support check, independently of this geometric test.
    """
    if isinstance(points, torch.Tensor):
        points = points.detach().cpu().numpy()
    if isinstance(crop_affine, torch.Tensor):
        crop_affine = crop_affine.detach().cpu().numpy()
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all():
        return False
    if not len(points):
        return False
    inverse = np.linalg.inv(np.asarray(crop_affine, dtype=np.float64))
    index = points @ inverse[:3, :3].T + inverse[:3, 3]
    shape = np.asarray(shape_zyx, dtype=np.float64)
    return bool(np.all(index >= -0.5 - tolerance) and
                np.all(index <= shape - 0.5 + tolerance))


def sample_features_world(feature, points_world, crop_affine):
    """Sample C,Z,Y,X feature at physical points, returning [N,C].

    Spatial coordinates and affines are deliberately detached. The gradient is
    retained through float conversion, trilinear interpolation and feature
    values. Static support coordinates are never trainable parameters.
    """
    if feature.ndim != 4:
        raise ValueError('feature must be [C,Z,Y,X]')
    if len(points_world) == 0:
        raise ValueError('cannot pool an empty support')
    if not points_in_crop(points_world, crop_affine, feature.shape[1:]):
        raise ValueError('support points outside auxiliary crop')
    # Stable float32 pooling is also supported with an autocast/half backbone.
    sampled_feature = feature.float()
    coordinates = _world_points(points_world, crop_affine,
                                feature.device, sampled_feature.dtype)
    size = sampled_feature.new_tensor(feature.shape[1:])
    grid_zyx = 2.0 * (coordinates + 0.5) / size - 1.0
    grid_xyz = grid_zyx[:, [2, 1, 0]].reshape(1, -1, 1, 1, 3)
    sampled = F.grid_sample(sampled_feature[None], grid_xyz,
                            mode='bilinear', padding_mode='border',
                            align_corners=False)
    return sampled[0, :, :, 0, 0].T


def component_descriptor(feature, core_points, ring_points, crop_affine):
    core = sample_features_world(feature, core_points, crop_affine).mean(0)
    ring = sample_features_world(feature, ring_points, crop_affine).mean(0)
    return torch.cat((core, ring, core - ring), dim=0)


def contrastive_query_loss(queries, positive_keys, negative_keys, temperature=0.1):
    """Two-logit InfoNCE. Keys always stop-gradient, including shared tensors."""
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    if queries.ndim != 2 or queries.shape != positive_keys.shape or queries.shape != negative_keys.shape:
        raise ValueError('query and key shapes must match [N,D]')
    query = F.normalize(queries.float(), dim=-1, eps=1e-8)
    positive = F.normalize(positive_keys.detach().float(), dim=-1, eps=1e-8)
    negative = F.normalize(negative_keys.detach().float(), dim=-1, eps=1e-8)
    logits = torch.stack(((query * positive).sum(-1),
                          (query * negative).sum(-1)), dim=1) / temperature
    targets = torch.zeros(len(query), dtype=torch.long, device=query.device)
    return F.cross_entropy(logits, targets)


def stop_key_contrastive(descriptions, temperature=0.1):
    """Order is G-clean, G-strong, C-clean, C-strong; all four act as query."""
    if descriptions.ndim != 2 or descriptions.shape[0] != 4:
        raise ValueError('one paired episode requires four descriptions')
    positive = descriptions[[1, 0, 3, 2]]
    negative = descriptions[[3, 2, 1, 0]]
    return contrastive_query_loss(descriptions, positive, negative, temperature)


def component_keep_loss(logits, keep_points, crop_affines):
    """Whole-GT mean foreground CE, then mean over its two intensity views.

    keep_points must contain ALL native GT voxel centres, not the capped
    descriptor samples. Negatives have None. At physical points, prediction is
    defined by interpolating foreground/background logits then log-softmax;
    this is finite even for a confidently wrong, almost-zero probability.
    """
    hi = highest_resolution(logits)
    if hi.ndim != 5 or hi.shape[1] != 2:
        raise ValueError('keep loss requires binary logits [V,2,Z,Y,X]')
    if len(keep_points) != len(hi) or len(crop_affines) != len(hi):
        raise ValueError('keep supports and crop affines must match view count')
    losses = []
    for view, points in enumerate(keep_points):
        if points is None or len(points) == 0:
            continue
        sampled = sample_features_world(hi[view], points, crop_affines[view])
        losses.append(-F.log_softmax(sampled, dim=-1)[:, 1].mean())
    return torch.stack(losses).mean() if losses else differentiable_zero(hi)
