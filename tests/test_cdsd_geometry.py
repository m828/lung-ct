"""Native physical support, common-crop and frozen-ranking acceptance tests."""
import unittest

import numpy as np

from methods.cdsd.components import (Component, calibrate_relative_radius,
                                     extract_components, pair_supports,
                                     select_pairs, support_points)
from methods.cdsd.geometry import (CropTrace, GeometryTrace, affine_from_itk,
                                   common_support_check, crop_array,
                                   extract_crop, world_to_grid)


def geometry(shape=(96, 96, 96), spacing=(1., 1., 1.)):
    affine = np.diag(list(spacing) + [1.])
    return GeometryTrace(affine, affine, shape, shape)


def component(geo, start, size=(8, 8, 8), number='G0001', probability=0.8, case='patient01'):
    index = np.indices(size).reshape(3, -1).T + start
    return Component(case, case + ':' + number, index, geo,
                     'gt' if number.startswith('G') else 'fp', probability)


class GeometryTests(unittest.TestCase):
    def test_anisotropy_flip_and_roundtrip(self):
        affine = np.diag([-3., 1.5, .7, 1.])
        affine[:3, 3] = [90., -12., 6.]
        geo = GeometryTrace(affine, affine, (20, 30, 40), (20, 30, 40))
        native = np.array([[0., 0., 0.], [3.2, 5.1, 10.7], [19., 29., 39.]])
        points = geo.native_to_world(native)
        np.testing.assert_allclose(points[1], [80.4, -4.35, 13.49])
        np.testing.assert_allclose(geo.world_to_native(points), native, atol=1e-12)
        np.testing.assert_allclose(geo.native_spacing, [3., 1.5, .7])
        self.assertAlmostEqual(geo.voxel_volume_mm3, 3 * 1.5 * .7)
        restored = GeometryTrace.from_dict(geo.to_dict())
        np.testing.assert_array_equal(restored.native_affine, affine)

    def test_unetr_crop_transpose_actual_shape_centres(self):
        props = dict(original_size_of_raw_data=[9, 13, 17], crop_bbox=[[1, 8], [2, 12], [3, 15]],
                     size_after_cropping=[7, 10, 12], itk_origin=[10., 20., -30.],
                     itk_spacing=[.7, 1.1, 3.], itk_direction=[-1., 0, 0, 0, 1., 0, 0, 0, -1.])
        geo = GeometryTrace.from_unetr_properties(props, [2, 0, 1], [6, 14, 5])
        u = np.array([[1., 2., 3.], [4., 8., 1.]])
        transposed_old = (u + .5) * np.array([2., .5, 2.]) - .5
        old = transposed_old[:, [1, 2, 0]] + [1, 2, 3]
        np.testing.assert_allclose(geo.prepared_to_world(u), geo.native_to_world(old))
        np.testing.assert_allclose(geo.world_to_prepared(geo.prepared_to_world(u)), u, atol=1e-12)

    def test_fixed_crop_padding_has_separate_valid_mask(self):
        geo = geometry((3, 5, 7))
        ct = np.arange(105, dtype=np.float32).reshape(1, 3, 5, 7) + 1
        result, valid, crop = crop_array(ct, [1., 2., 3.], (9, 9, 9), geo)
        self.assertEqual(result.shape, (1, 9, 9, 9))
        self.assertEqual(int(valid.sum()), 105)
        np.testing.assert_array_equal(np.sort(result[0][valid]), np.sort(ct.ravel()))
        self.assertTrue((result[0][~valid] == 0).all())
        np.testing.assert_array_equal(CropTrace.from_dict(crop.to_dict()).affine, crop.affine)
        centre_crop = crop.world_to_crop([[1., 2., 3.]])
        grid = world_to_grid([[1., 2., 3.]], crop)
        expected = (2 * (centre_crop + .5) / 9 - 1)[:, ::-1]
        np.testing.assert_allclose(grid, expected)
        with self.assertRaisesRegex(ValueError, 'full-resolution'):
            world_to_grid([[1., 2., 3.]], crop, feature_shape=(3, 3, 3))

    def test_ring_uses_anisotropic_mm_and_reflections(self):
        geo = geometry((31, 31, 31), (4., 1., .8))
        geo.native_affine[0, 0] = -4.
        # Recreate to refresh inverse after the reflected affine is specified.
        geo = GeometryTrace(geo.native_affine, geo.native_affine, geo.native_shape, geo.native_shape)
        mask = np.zeros(geo.native_shape, bool); mask[15, 15, 15] = True
        support = support_points(mask, mask, geo, 5.)
        ring_native = {tuple(np.rint(p).astype(int)) for p in geo.world_to_native(support['ring_world'])}
        self.assertIn((16, 15, 15), ring_native)  # 4 mm, not 1 mm
        self.assertIn((15, 18, 15), ring_native)  # 3 mm
        self.assertNotIn((15, 17, 15), ring_native)  # <=2 mm excluded
        self.assertNotIn((15, 15, 22), ring_native)  # 5.6 mm excluded

    def test_ring_denominator_includes_outside_image(self):
        geo = geometry((15, 15, 15))
        mask = np.zeros(geo.native_shape, bool); mask[0, 0, 0] = True
        support = support_points(mask, mask, geo, 5.)
        valid_fraction = geo.world_valid(support['ring_world']).mean()
        self.assertLess(valid_fraction, .4)
        self.assertTrue((geo.world_to_native(support['ring_world']) < 0).any())

    def test_large_g2_radius_sets_shared_support_and_identical_crops(self):
        geo = geometry()
        gt = component(geo, [24, 24, 24])
        fp = component(geo, [62, 62, 62], number='F0001')
        support = pair_supports(gt, fp, gt.mask, geo, (32, 32, 32), c=1.25)
        self.assertTrue(support['valid'], support['reason'])
        self.assertEqual(support['radius_mm'], 10.)  # G2's r_A exceeds G3's 5mm
        self.assertGreater(len(support['G2']['gt']['ring_world']),
                           len(support['G3']['gt']['ring_world']))
        ct = np.arange(96 ** 3, dtype=np.float32).reshape(1, 96, 96, 96)
        # Both groups consume the very same persisted crop, not radius-sized CT.
        for name in ('gt_crop', 'fp_crop'):
            g2_ct, g2_valid = extract_crop(ct, support[name])
            g3_ct, g3_valid = extract_crop(ct, support[name])
            np.testing.assert_array_equal(g2_ct, g3_ct)
            np.testing.assert_array_equal(g2_valid, g3_valid)

    def test_shared_support_does_not_shrink_to_g3_to_fit_patch(self):
        geo = geometry()
        gt = component(geo, [24, 24, 24])
        fp = component(geo, [62, 62, 62], number='F0001')
        regular = common_support_check(gt.points_world, fp.points_world, 5., 5., geo, (24, 24, 24))
        large = common_support_check(gt.points_world, fp.points_world, 12., 12., geo, (24, 24, 24))
        self.assertTrue(regular['valid'])
        self.assertFalse(large['valid'])
        self.assertIn('exceeds_patch', large['reason'])

    def test_extract_safe_components_guard_and_no_fragmenting(self):
        geo = geometry((72, 72, 72))
        gt = np.zeros(geo.native_shape, bool); gt[20:24, 20:24, 20:24] = True
        p = np.zeros(geo.native_shape, np.float32)
        p[20:24, 20:24, 20:24] = .9  # GT-overlapping component is not cut up
        p[26:28, 20:24, 20:24] = .9  # 3mm from GT
        p[45:49, 45:49, 45:49] = .8
        p[50, 10, 10] = .99
        found = extract_components(p, gt, geo, 'case')
        self.assertEqual(len(found['positives']), 1)
        self.assertEqual(len(found['negatives']), 1)
        reasons = {item['reason'] for item in found['rejections']}
        self.assertEqual(reasons, {'overlaps_gt', 'within_gt_guard', 'too_few_native_voxels'})
        self.assertAlmostEqual(found['negatives'][0].volume_mm3, 64.)
        self.assertEqual(calibrate_relative_radius(found['positives'] + found['negatives']), 1.25)
        p[45:49, 45:49, 45:49] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            extract_components(p, gt, geo, 'case')

    def test_joint_eligibility_precedes_core_only_ranking_and_stable_ties(self):
        geo = geometry()
        gt = component(geo, [40, 40, 40])
        invalid = component(geo, [0, 0, 0], number='F0001', probability=.99)
        first = component(geo, [64, 64, 64], number='F0002')
        second = component(geo, [64, 20, 64], number='F0003')
        calls = []
        def core_descriptor(comp, crop):
            calls.append(comp.id)
            if comp.id == invalid.id:
                raise AssertionError('an invalid candidate reached feature ranking')
            return np.array([1., 0.]) if comp.kind == 'gt' else np.array([.5, np.sqrt(.75)])
        result = select_pairs([gt], [second, invalid, first], gt.mask, geo,
                              (32, 32, 32), .625, core_descriptor)
        self.assertEqual(len(result['pairs']), 1)
        self.assertEqual(result['pairs'][0]['fp_id'], first.id)
        self.assertAlmostEqual(result['pairs'][0]['score'], .5 + .25 * .8)
        self.assertNotIn(invalid.id, calls)
        self.assertEqual(calls.count(gt.id), 1)
        self.assertTrue(any('outside_image' in item['reason'] for item in result['rejections']))

    def test_empty_rings_different_patients_and_volume_fail(self):
        geo = geometry((20, 20, 20), (10., 10., 10.))
        gt = component(geo, [5, 5, 5], size=(1, 1, 1))
        fp = component(geo, [12, 12, 12], size=(1, 1, 2), number='F0001')
        support = pair_supports(gt, fp, gt.mask, geo, (7, 7, 7), c=.1)
        self.assertFalse(support['valid'])
        self.assertIn('empty_ring', support['reason'])
        other = component(geo, [12, 12, 12], size=(1, 1, 2), number='F0001', case='other')
        self.assertEqual(pair_supports(gt, other, gt.mask, geo, (7, 7, 7), .1)['reason'], 'different_patient')
        huge = component(geo, [12, 12, 12], size=(2, 2, 2), number='F0002')
        self.assertEqual(pair_supports(gt, huge, gt.mask, geo, (7, 7, 7), .1)['reason'], 'volume_ratio')


if __name__ == '__main__':
    unittest.main(verbosity=2)
