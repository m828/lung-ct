"""Explicit voxel-centre geometry for CDSD-PM (NumPy axes are always z,y,x).

All affine matrices map voxel-centre indices to LPS millimetres.  Crop geometry
is independent of G2/G3: support radii only decide eligibility, never resize CT.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np


def _affine(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError(name + ' must be a finite 4x4 affine')
    if not np.allclose(value[3], [0, 0, 0, 1]) or abs(np.linalg.det(value[:3, :3])) < 1e-12:
        raise ValueError(name + ' is not an invertible homogeneous affine')
    return value


def _shape(value, name):
    result = tuple(int(x) for x in value)
    if len(result) != 3 or min(result) <= 0:
        raise ValueError(name + ' must have three positive dimensions')
    return result


def transform_points(affine, points):
    """Apply a centre affine to a (...,3) float array, preserving leading shape."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim == 0 or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError('points must be finite (...,3) coordinates')
    return points @ np.asarray(affine)[:3, :3].T + np.asarray(affine)[:3, 3]


def inside_indices(points, shape, tolerance=1e-6):
    """Within voxel footprints, including boundary half cells (not padding)."""
    points = np.asarray(points)
    return np.all((points >= -0.5 - tolerance) &
                  (points <= np.asarray(shape) - 0.5 + tolerance), axis=-1)


def affine_from_itk(origin, spacing, direction):
    """ITK xyz metadata -> NumPy zyx-centre to LPS affine."""
    spacing = np.asarray(spacing, dtype=float)
    direction = np.asarray(direction, dtype=float).reshape(3, 3)
    if spacing.shape != (3,) or min(spacing) <= 0 or not np.isfinite(spacing).all():
        raise ValueError('invalid ITK spacing')
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5):
        raise ValueError('nonorthonormal directions are not supported')
    result = np.eye(4)
    result[:3, :3] = direction @ np.diag(spacing) @ np.eye(3)[::-1]
    result[:3, 3] = np.asarray(origin, dtype=float)
    return result


@dataclass
class GeometryTrace:
    native_affine: np.ndarray
    prepared_affine: np.ndarray
    native_shape: tuple
    prepared_shape: tuple

    def __post_init__(self):
        self.native_affine = _affine(self.native_affine, 'native_affine')
        self.prepared_affine = _affine(self.prepared_affine, 'prepared_affine')
        self.native_shape = _shape(self.native_shape, 'native_shape')
        self.prepared_shape = _shape(self.prepared_shape, 'prepared_shape')
        self._native_inverse = np.linalg.inv(self.native_affine)
        self._prepared_inverse = np.linalg.inv(self.prepared_affine)
        # EDT's sampling argument is valid only for orthogonal index axes.
        axes = self.native_affine[:3, :3]
        unit = axes / np.linalg.norm(axes, axis=0)
        if not np.allclose(unit.T @ unit, np.eye(3), atol=1e-5):
            raise ValueError('native grid must have orthogonal axes for physical EDT')

    @classmethod
    def from_unetr_properties(cls, properties, transpose, prepared_shape):
        """Pinned UNETR++ crop->transpose->centre-aligned resize trace.

        Uses the ACTUAL output shape, not nominal plans spacing.  Callers must
        only use this adapter with the audited centre-aligned resampler.
        """
        transpose = tuple(int(i) for i in transpose)
        if sorted(transpose) != [0, 1, 2]:
            raise ValueError('transpose must be a permutation of z,y,x')
        native_shape = _shape(properties['original_size_of_raw_data'], 'native_shape')
        bbox = np.asarray(properties['crop_bbox'], dtype=float)
        if bbox.shape != (3, 2) or np.any(bbox[:, 1] <= bbox[:, 0]):
            raise ValueError('invalid native crop_bbox')
        old_shape = np.asarray(properties['size_after_cropping'], dtype=float)
        if not np.array_equal(old_shape, bbox[:, 1] - bbox[:, 0]):
            raise ValueError('size_after_cropping differs from crop_bbox')
        prepared_shape = _shape(prepared_shape, 'prepared_shape')
        perm = np.eye(3)[list(transpose)]
        ratio = old_shape[list(transpose)] / np.asarray(prepared_shape)
        prepared_to_native = np.eye(4)
        prepared_to_native[:3, :3] = perm.T @ np.diag(ratio)
        prepared_to_native[:3, 3] = bbox[:, 0] + perm.T @ ((ratio - 1.) / 2.)
        native_affine = affine_from_itk(properties['itk_origin'], properties['itk_spacing'],
                                        properties['itk_direction'])
        return cls(native_affine, native_affine @ prepared_to_native,
                   native_shape, prepared_shape)

    @classmethod
    def from_dict(cls, obj):
        if obj.get('coordinate_system', 'LPS_mm') != 'LPS_mm' or obj.get('index_order', 'zyx') != 'zyx':
            raise ValueError('expected zyx indices in LPS_mm geometry')
        return cls(obj['native_affine'], obj['prepared_affine'],
                   obj['native_shape'], obj['prepared_shape'])

    def to_dict(self):
        return {'schema_version': 1, 'coordinate_system': 'LPS_mm',
                'index_order': 'zyx', 'centre_convention': 'voxel_centres',
                'native_affine': self.native_affine.tolist(),
                'prepared_affine': self.prepared_affine.tolist(),
                'native_shape': list(self.native_shape),
                'prepared_shape': list(self.prepared_shape)}

    @property
    def native_spacing(self):
        return np.linalg.norm(self.native_affine[:3, :3], axis=0)

    @property
    def voxel_volume_mm3(self):
        return float(abs(np.linalg.det(self.native_affine[:3, :3])))

    def native_to_world(self, points):
        return transform_points(self.native_affine, points)

    def world_to_native(self, points):
        return transform_points(self._native_inverse, points)

    def prepared_to_world(self, points):
        return transform_points(self.prepared_affine, points)

    def world_to_prepared(self, points):
        return transform_points(self._prepared_inverse, points)

    def world_valid(self, points):
        return (inside_indices(self.world_to_native(points), self.native_shape) &
                inside_indices(self.world_to_prepared(points), self.prepared_shape))


@dataclass
class CropTrace:
    start_zyx: tuple
    shape: tuple
    affine: np.ndarray

    def __post_init__(self):
        self.start_zyx = tuple(int(i) for i in self.start_zyx)
        self.shape = _shape(self.shape, 'crop shape')
        self.affine = _affine(self.affine, 'crop affine')
        self._inverse = np.linalg.inv(self.affine)

    def to_dict(self):
        return {'start_zyx': list(self.start_zyx), 'shape': list(self.shape),
                'affine': self.affine.tolist(), 'index_order': 'zyx',
                'coordinate_system': 'LPS_mm'}

    @classmethod
    def from_dict(cls, obj):
        return cls(obj['start_zyx'], obj['shape'], obj['affine'])

    def world_to_crop(self, points):
        return transform_points(self._inverse, points)

    def crop_to_world(self, points):
        return transform_points(self.affine, points)

    def world_valid(self, points):
        return inside_indices(self.world_to_crop(points), self.shape)


def make_crop_trace(center_world, patch_shape, geometry):
    """Deterministic native-scale crop, shifted into image when it can fit."""
    patch_shape = _shape(patch_shape, 'patch_shape')
    center = geometry.world_to_prepared(np.asarray(center_world, dtype=float))
    start = np.floor(center - (np.asarray(patch_shape) - 1) / 2.).astype(int)
    for axis, (size, patch) in enumerate(zip(geometry.prepared_shape, patch_shape)):
        if size >= patch:
            start[axis] = np.clip(start[axis], 0, size - patch)
    translation = np.eye(4)
    translation[:3, 3] = start
    return CropTrace(tuple(start), patch_shape, geometry.prepared_affine @ translation)


def extract_crop(array, crop, pad_value=0):
    array = np.asarray(array)
    if array.ndim not in (3, 4):
        raise ValueError('CT/label array must be ZYX or CZYX')
    shape = array.shape[-3:]
    output = np.full(array.shape[:-3] + crop.shape, pad_value, dtype=array.dtype)
    valid = np.zeros(crop.shape, dtype=bool)
    source, destination = [], []
    for start, wanted, available in zip(crop.start_zyx, crop.shape, shape):
        lo, hi = max(start, 0), min(start + wanted, available)
        if lo >= hi:
            return output, valid
        source.append(slice(lo, hi))
        destination.append(slice(lo - start, hi - start))
    output[(Ellipsis,) + tuple(destination)] = array[(Ellipsis,) + tuple(source)]
    valid[tuple(destination)] = True
    return output, valid


def crop_array(array, center_world, patch_shape, geometry, pad_value=0):
    crop = make_crop_trace(center_world, patch_shape, geometry)
    data, valid = extract_crop(array, crop, pad_value)
    return data, valid, crop


def common_support_check(gt_world, fp_world, outer_gt, outer_fp, geometry, patch_shape):
    """Check BOTH rules' largest support before ranking a pair.

    The shared LPS cube contains both components' maximum centre extent plus
    max(5,r_G,r_C).  Its corners must fit the original/prepared image and each
    component's one fixed backbone crop.  Crop CT never depends on group.
    """
    gt_world, fp_world = np.asarray(gt_world), np.asarray(fp_world)
    if gt_world.ndim != 2 or fp_world.ndim != 2 or len(gt_world) == 0 or len(fp_world) == 0:
        return {'valid': False, 'reason': 'empty_core'}
    if not np.isfinite([outer_gt, outer_fp]).all() or min(outer_gt, outer_fp) <= 0:
        raise ValueError('support radii must be finite and positive')
    radius = float(max(5., outer_gt, outer_fp))
    centers = [gt_world.mean(axis=0), fp_world.mean(axis=0)]
    half_extent = max(np.max(np.abs(gt_world - centers[0])),
                      np.max(np.abs(fp_world - centers[1]))) + radius
    crops = [make_crop_trace(center, patch_shape, geometry) for center in centers]
    result = {'valid': True, 'reason': None, 'radius_mm': radius,
              'half_extent_mm': float(half_extent), 'gt_crop': crops[0], 'fp_crop': crops[1]}
    offsets = np.asarray(list(product([-half_extent, half_extent], repeat=3)))
    for name, center, crop, core in zip(('gt', 'fp'), centers, crops, (gt_world, fp_world)):
        if not (geometry.world_valid(core).all() and crop.world_valid(core).all()):
            result.update(valid=False, reason=name + '_core_not_covered')
            return result
        corners = offsets + center
        if not geometry.world_valid(corners).all():
            result.update(valid=False, reason=name + '_common_support_outside_image')
            return result
        if not crop.world_valid(corners).all():
            result.update(valid=False, reason=name + '_common_support_exceeds_patch')
            return result
    return result


def world_to_grid(points_world, crop, feature_shape=None):
    """NumPy grid_sample coordinates (xyz), align_corners=False.

    Single-scale decoder feature must share the crop grid; non-fullres features
    need a separately audited decoder affine and are deliberately rejected.
    """
    if feature_shape is not None and tuple(feature_shape) != crop.shape:
        raise ValueError('only full-resolution decoder grid is supported')
    points = crop.world_to_crop(points_world)
    normalized_zyx = 2. * (points + 0.5) / np.asarray(crop.shape) - 1.
    return normalized_zyx[..., ::-1].copy()
