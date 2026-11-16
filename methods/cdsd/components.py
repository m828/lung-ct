"""Training-only connected components and ring-independent frozen pair ranking."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, label

from .geometry import (GeometryTrace, common_support_check, transform_points)


@dataclass
class Component:
    case_id: str
    component_id: str
    indices_native: np.ndarray
    geometry: GeometryTrace
    kind: str
    mean_probability: float = 0.
    min_gt_distance_mm: float = 0.

    @property
    def id(self):
        return self.component_id

    @property
    def mask(self):
        mask = np.zeros(self.geometry.native_shape, dtype=bool)
        mask[tuple(self.indices_native.T)] = True
        return mask

    @property
    def points_world(self):
        return self.geometry.native_to_world(self.indices_native)

    @property
    def volume_mm3(self):
        return len(self.indices_native) * self.geometry.voxel_volume_mm3

    @property
    def bbox_max_mm(self):
        bounds = list(zip(self.indices_native.min(axis=0) - 0.5,
                          self.indices_native.max(axis=0) + 0.5))
        corners = self.geometry.native_to_world(np.asarray(list(product(*bounds))))
        return float(np.max(corners.max(axis=0) - corners.min(axis=0)))

    def record(self):
        return {'case_id': self.case_id, 'component_id': self.id, 'kind': self.kind,
                'native_voxels': int(len(self.indices_native)),
                'volume_mm3': float(self.volume_mm3), 'bbox_max_mm': self.bbox_max_mm,
                'centroid_lps_mm': self.points_world.mean(axis=0).tolist(),
                'mean_probability': float(self.mean_probability),
                'min_gt_distance_mm': float(self.min_gt_distance_mm)}


def _components(mask, geometry, case_id, kind, probability=None, gt_distance=None):
    labels, count = label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    components = []
    for number, bounds in enumerate(find_objects(labels), 1):
        if bounds is None:
            continue
        origin = np.asarray([sl.start for sl in bounds])
        points = np.argwhere(labels[bounds] == number) + origin
        indices = tuple(points.T)
        prefix = 'G' if kind == 'gt' else 'F'
        components.append(Component(case_id, '{}:{:s}{:04d}'.format(case_id, prefix, number),
                                    points.astype(np.int32), geometry, kind,
                                    float(probability[indices].mean()) if probability is not None else 0.,
                                    float(gt_distance[indices].min()) if gt_distance is not None else 0.))
    return components, labels


def extract_components(probability, gt, geometry, case_id, threshold=0.5,
                       guard_mm=5., min_negative_voxels=2, uncertain_mask=None):
    probability, gt = np.asarray(probability), np.asarray(gt)
    if probability.shape != geometry.native_shape or gt.shape != geometry.native_shape:
        raise ValueError('native predictions/GT shape differs from geometry')
    if not np.isfinite(probability).all() or np.any(probability < 0) or np.any(probability > 1):
        raise ValueError('foreground probabilities must be finite in [0,1]')
    if not np.isin(gt, [0, 1]).all() or not gt.any():
        raise ValueError('training ground truth must be nonempty and binary')
    gt = gt.astype(bool)
    uncertain = np.zeros_like(gt) if uncertain_mask is None else np.asarray(uncertain_mask, dtype=bool)
    if uncertain.shape != gt.shape:
        raise ValueError('uncertain mask shape differs from GT')
    distance = distance_transform_edt(~gt, sampling=geometry.native_spacing)
    positives, gt_labels = _components(gt, geometry, case_id, 'gt')
    all_predictions, prediction_labels = _components(probability > threshold, geometry,
                                                     case_id, 'fp', probability, distance)
    negatives, rejections = [], []
    for component in all_predictions:
        indices = tuple(component.indices_native.T)
        reason = None
        if gt[indices].any():
            reason = 'overlaps_gt'
        elif uncertain[indices].any():
            reason = 'uncertain_annotation'
        elif len(component.indices_native) < min_negative_voxels:
            reason = 'too_few_native_voxels'
        elif component.min_gt_distance_mm <= guard_mm:
            reason = 'within_gt_guard'
        if reason is None:
            negatives.append(component)
        else:
            rejections.append({'component_id': component.id, 'reason': reason})
    return {'positives': positives, 'negatives': negatives, 'rejections': rejections,
            'gt_labels': gt_labels, 'prediction_labels': prediction_labels}


def calibrate_relative_radius(components, reference_mm=5.):
    sizes = [component.bbox_max_mm for component in components]
    if not sizes:
        raise ValueError('cannot calibrate c without source-training candidates')
    return float(reference_mm / np.median(sizes))


def relative_radius(component, c):
    if not np.isfinite(c) or c <= 0:
        raise ValueError('relative ring coefficient must be positive')
    return float(max(3., c * component.bbox_max_mm))


def support_points(component_mask, all_gt, geometry, outer_mm, inner_mm=2.):
    """Exact native-centre core/ring sets, including out-of-image ring points.

    Padding the local EDT domain keeps the ring denominator honest at CT edges.
    It also allows the caller to measure original-image/crop valid fractions.
    """
    mask, all_gt = np.asarray(component_mask, dtype=bool), np.asarray(all_gt, dtype=bool)
    if mask.shape != geometry.native_shape or all_gt.shape != mask.shape:
        raise ValueError('component/GT geometry mismatch')
    if not np.isfinite(outer_mm) or outer_mm <= inner_mm or inner_mm < 0:
        raise ValueError('ring requires finite outer_mm > inner_mm >= 0')
    core = np.argwhere(mask)
    if len(core) == 0:
        return {'core_world': np.empty((0, 3)), 'ring_world': np.empty((0, 3))}
    padding = np.ceil((outer_mm + 2.) / geometry.native_spacing).astype(int) + 2
    start, stop = core.min(axis=0) - padding, core.max(axis=0) + padding + 1
    local_shape = tuple(stop - start)
    local_mask = np.zeros(local_shape, dtype=bool)
    local_mask[tuple((core - start).T)] = True
    local_gt = np.zeros(local_shape, dtype=bool)
    lo, hi = np.maximum(start, 0), np.minimum(stop, geometry.native_shape)
    src = tuple(slice(a, b) for a, b in zip(lo, hi))
    dst = tuple(slice(a, b) for a, b in zip(lo - start, hi - start))
    local_gt[dst] = all_gt[src]
    distance = distance_transform_edt(~local_mask, sampling=geometry.native_spacing)
    ring = (distance > inner_mm) & (distance <= outer_mm + 1e-7)
    if local_gt.any():
        gt_distance = distance_transform_edt(~local_gt, sampling=geometry.native_spacing)
        ring &= gt_distance > 2.0
    ring_indices = np.argwhere(ring) + start
    return {'core_world': geometry.native_to_world(core),
            'ring_world': geometry.native_to_world(ring_indices)}


def _validate_support(support, geometry, crop, min_ring_fraction):
    core, ring = support['core_world'], support['ring_world']
    if len(core) == 0 or not (geometry.world_valid(core) & crop.world_valid(core)).all():
        return 'core_not_covered'
    if len(ring) == 0:
        return 'empty_ring'
    ring_valid = geometry.world_valid(ring) & crop.world_valid(ring)
    support['ring_valid'] = ring_valid
    support['ring_valid_fraction'] = float(ring_valid.mean())
    if ring_valid.mean() < min_ring_fraction:
        return 'ring_valid_fraction'
    # Pooling must only see actual image support, never a padded CT value.
    support['ring_world'] = ring[ring_valid]
    return None


def pair_supports(gt_component, fp_component, all_gt, geometry, patch_shape, c,
                  min_ring_fraction=0.8):
    if gt_component.case_id != fp_component.case_id:
        return {'valid': False, 'reason': 'different_patient'}
    ratio = fp_component.volume_mm3 / gt_component.volume_mm3
    if not 0.5 <= ratio <= 2.0:
        return {'valid': False, 'reason': 'volume_ratio'}
    outer_gt, outer_fp = relative_radius(gt_component, c), relative_radius(fp_component, c)
    check = common_support_check(gt_component.points_world, fp_component.points_world,
                                 outer_gt, outer_fp, geometry, patch_shape)
    if not check['valid']:
        return check
    check.update(outer_gt_mm=outer_gt, outer_fp_mm=outer_fp, G2={}, G3={})
    for group in ('G2', 'G3'):
        for name, component, crop, outer in (
                ('gt', gt_component, check['gt_crop'], outer_gt),
                ('fp', fp_component, check['fp_crop'], outer_fp)):
            support = support_points(component.mask, all_gt, geometry, outer if group == 'G2' else 5.)
            reason = _validate_support(support, geometry, crop, min_ring_fraction)
            if reason:
                check.update(valid=False, reason='{}_{}_{}'.format(group, name, reason))
                return check
            check[group][name] = support
    return check


def _cosine(first, second):
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if first.ndim != 1 or first.shape != second.shape or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError('core descriptors must be finite matching vectors')
    return float(np.dot(first, second) / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-12))


def select_pairs(positives, negatives, all_gt, geometry, patch_shape, c,
                 core_descriptor_fn, min_ring_fraction=0.8):
    """Freeze one SAME-PATIENT pair per GT; shared eligibility precedes ranking.

    core_descriptor_fn(component, crop_trace) must return the frozen warm-up
    CORE feature mean only.  This function deliberately never passes a ring to
    it. Ranking tie order is descending score then stable FP component ID.
    """
    selected, rejected = [], []
    descriptor_cache = {}
    for positive in sorted(positives, key=lambda item: (item.case_id, item.id)):
        eligible = []
        for negative in sorted(negatives, key=lambda item: (item.case_id, item.id)):
            support = pair_supports(positive, negative, all_gt, geometry,
                                    patch_shape, c, min_ring_fraction)
            if not support['valid']:
                rejected.append({'gt_id': positive.id, 'fp_id': negative.id,
                                 'reason': support['reason']})
                continue
            eligible.append((negative, support))
        # No ranking callback is evaluated for a jointly invalid pair.
        ranked = []
        for negative, support in eligible:
            for component, crop in ((positive, support['gt_crop']), (negative, support['fp_crop'])):
                if component.id not in descriptor_cache:
                    descriptor_cache[component.id] = core_descriptor_fn(component, crop)
            score = _cosine(descriptor_cache[positive.id], descriptor_cache[negative.id]) + 0.25 * negative.mean_probability
            ranked.append((score, negative.id, negative, support))
        if not ranked:
            rejected.append({'gt_id': positive.id, 'fp_id': None, 'reason': 'no_jointly_valid_pair'})
            continue
        score, _, negative, support = sorted(ranked, key=lambda item: (-item[0], item[1]))[0]
        selected.append({'case_id': positive.case_id, 'gt_id': positive.id,
                         'fp_id': negative.id, 'score': float(score),
                         'gt': positive.record(), 'fp': negative.record(),
                         'c': float(c), 'outer_gt_mm': support['outer_gt_mm'],
                         'outer_fp_mm': support['outer_fp_mm'],
                         'common_radius_mm': support['radius_mm'],
                         'gt_crop': support['gt_crop'].to_dict(),
                         'fp_crop': support['fp_crop'].to_dict()})
    return {'pairs': selected, 'rejections': rejected}
