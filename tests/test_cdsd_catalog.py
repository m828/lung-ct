"""Synthetic prepared/catalog checks: shared CT inputs, RNG and provenance."""
import copy
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from methods.cdsd.catalog import CatalogProvider
from methods.cdsd.components import Component, select_pairs
from methods.cdsd.geometry import GeometryTrace
from methods.cdsd.io import digest, object_hash, read_json, write_json


def fixture(root, relative_coefficient=2.5):
    shape = (72, 72, 72)
    affine = np.eye(4)
    geometry = GeometryTrace(affine, affine, shape, shape)
    gt_indices = np.indices((4, 4, 4)).reshape(3, -1).T + [16, 16, 16]
    fp_indices = np.indices((4, 4, 4)).reshape(3, -1).T + [46, 46, 46]
    gt = Component('train01', 'train01:G0001', gt_indices, geometry, 'gt')
    fp = Component('train01', 'train01:F0002', fp_indices, geometry, 'fp', .8, 30.)
    masks = root / 'masks.npz'
    gt_labels = np.zeros(shape, np.int16); gt_labels[tuple(gt_indices.T)] = 1
    fp_labels = np.zeros(shape, np.int16); fp_labels[tuple(fp_indices.T)] = 2
    np.savez_compressed(masks, gt=gt_labels, fp=fp_labels)
    z, y, x = np.indices(shape)
    data = np.stack(((.01 * z + .02 * y - .005 * x).astype(np.float32),
                     (gt_labels > 0).astype(np.float32)))
    data_file = root / 'train01.npz'; np.savez_compressed(data_file, data=data)
    props_file = root / 'train01.pkl'
    with props_file.open('wb') as stream: pickle.dump({'synthetic': True}, stream)
    image = root / 'train_image.fixture'; image.write_bytes(b'synthetic train CT metadata')
    label_file = root / 'train_label.fixture'; label_file.write_bytes(b'synthetic primary label metadata')
    row = {'case_id': 'train01', 'patient_id': 'source-patient01', 'split': 'train',
           'image': str(image), 'label': str(label_file), 'image_sha256': digest(image),
           'label_sha256': digest(label_file), 'data_file': str(data_file),
           'properties_file': str(props_file), 'data_sha256': digest(data_file),
           'properties_sha256': digest(props_file), 'geometry': geometry.to_dict()}
    split = {'train': ['train01'], 'val': ['heldout']}
    index = {'split': split, 'split_sha256': object_hash(split), 'plans_sha256': 'a' * 64,
             'cases': {'train01': row, 'heldout': dict(row, case_id='heldout', patient_id='heldout', split='val')}}
    selected = select_pairs([gt], [fp], gt.mask, geometry, (32, 32, 32),
                            relative_coefficient, lambda component, crop: np.array([1., .5]))
    assert selected['pairs'], selected['rejections']
    catalog = {'schema_version': 1, 'source_split': 'train', 'train_cases': ['train01'],
               'split_sha256': index['split_sha256'], 'plans_sha256': index['plans_sha256'],
               'warmup_sha256': 'b' * 64, 'c': relative_coefficient, 'patch_shape': [32, 32, 32],
               'cases': {'train01': dict(row, masks_file=str(masks), masks_sha256=digest(masks),
                                          positives=[gt.record()], negatives=[fp.record()])},
               'pairs': selected['pairs'], 'rejections': [], 'num_pairs': 1, 'num_gt_components': 1}
    path = root / 'catalog.json'; write_json(path, catalog)
    return path, index


def equal_episode(test, first, second):
    test.assertEqual(first['pair_id'], second['pair_id'])
    test.assertEqual(first['has_pair'], second['has_pair'])
    test.assertTrue(torch.equal(first['data'], second['data']))
    test.assertTrue(torch.equal(first['target'], second['target']))
    np.testing.assert_array_equal(first['valid_masks'], second['valid_masks'])
    for key in ('core_points', 'ring_points_g2', 'ring_points_g3', 'crop_affines', 'keep_points'):
        for left, right in zip(first[key], second[key]):
            if left is None or right is None:
                test.assertIs(left, right)
            else:
                np.testing.assert_array_equal(left, right)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.trainer = SimpleNamespace(network=nn.Conv3d(1, 1, 1))

    def tearDown(self):
        self.tmp.cleanup()

    def test_g1_g2_g3_share_four_views_targets_valid_and_sampling(self):
        path, index = fixture(self.root)
        providers = {group: CatalogProvider(path, index, seed=23, max_points=31)
                     for group in ('G1', 'G2', 'G3')}
        for step in (100, 104, 108):
            episodes = {group: provider.prepare(self.trainer, step)
                        for group, provider in providers.items()}
            self.assertTrue(episodes['G3']['has_pair'])
            self.assertEqual(len(episodes['G3']['data']), 4)
            equal_episode(self, episodes['G1'], episodes['G2'])
            equal_episode(self, episodes['G2'], episodes['G3'])

    def test_restored_provider_has_identical_sequence_and_inputs(self):
        path, index = fixture(self.root)
        original = CatalogProvider(path, index, seed=42, max_points=31)
        original.prepare(self.trainer, 100)
        state = copy.deepcopy(original.state_dict())
        expected = original.prepare(self.trainer, 104)
        restored = CatalogProvider(path, index, seed=987, max_points=31)
        restored.load_state_dict(state)
        actual = restored.prepare(self.trainer, 104)
        equal_episode(self, expected, actual)
        self.assertEqual(original.counter, restored.counter)

    def test_large_adaptive_radius_keeps_one_backbone_crop_per_component(self):
        path, index = fixture(self.root, relative_coefficient=2.5)
        catalog = read_json(path); pair = catalog['pairs'][0]
        self.assertEqual(pair['outer_gt_mm'], 10.)
        self.assertEqual(pair['common_radius_mm'], 10.)
        provider = CatalogProvider(path, index, seed=17, max_points=0x10000)
        batch = provider.prepare(self.trainer, 100)
        self.assertTrue(batch['has_pair'])
        for view in (0, 1):
            np.testing.assert_array_equal(batch['crop_affines'][view], pair['gt_crop']['affine'])
        for view in (2, 3):
            np.testing.assert_array_equal(batch['crop_affines'][view], pair['fp_crop']['affine'])
        self.assertGreater(len(batch['ring_points_g2'][0]), len(batch['ring_points_g3'][0]))
        self.assertEqual(tuple(batch['data'].shape[-3:]), (32, 32, 32))

    def test_identical_g2_g3_supports_reuse_identical_capped_points(self):
        # c=1.25 times a 4mm bbox gives r_A=5mm, so G2 and G3 are identical.
        # Their point count exceeds the cap: independent RNG draws would break
        # loss/gradient equivalence even though the physical rules are equal.
        path, index = fixture(self.root, relative_coefficient=1.25)
        provider = CatalogProvider(path, index, seed=31, max_points=23)
        batch = provider.prepare(self.trainer, 100)
        self.assertTrue(batch['has_pair'])
        for g2, g3 in zip(batch['ring_points_g2'], batch['ring_points_g3']):
            np.testing.assert_array_equal(g2, g3)

    def test_no_pair_uses_same_gt_only_fallback_for_all_groups(self):
        path, index = fixture(self.root)
        catalog = read_json(path); catalog['pairs'] = []; catalog['num_pairs'] = 0
        write_json(path, catalog)
        providers = [CatalogProvider(path, index, seed=8) for _ in range(3)]
        batches = [provider.prepare(self.trainer, 100) for provider in providers]
        self.assertFalse(batches[0]['has_pair'])
        self.assertEqual(len(batches[0]['data']), 2)
        self.assertIn('GT-only', batches[0]['pair_id'])
        self.assertEqual(len(batches[0]['keep_points'][0]), 64)
        equal_episode(self, batches[0], batches[1]); equal_episode(self, batches[1], batches[2])

    def test_source_validation_case_injection_rejected_on_attach(self):
        path, index = fixture(self.root)
        catalog = read_json(path)
        catalog['cases']['heldout'] = dict(catalog['cases']['train01'], case_id='heldout', split='val')
        write_json(path, catalog)
        with self.assertRaises(ValueError):
            CatalogProvider(path, index)

    def test_foreign_pair_id_rejected_before_any_auxiliary_read(self):
        path, index = fixture(self.root)
        catalog = read_json(path); catalog['pairs'][0]['fp_id'] = 'heldout:F0002'
        write_json(path, catalog)
        with self.assertRaises(ValueError):
            CatalogProvider(path, index)

    def test_geometry_mismatch_from_index_rejected_on_attach(self):
        path, index = fixture(self.root)
        catalog = read_json(path)
        catalog['cases']['train01']['geometry']['prepared_affine'][0][3] += 2.
        write_json(path, catalog)
        with self.assertRaises(ValueError):
            CatalogProvider(path, index)


if __name__ == '__main__':
    unittest.main(verbosity=2)
