"""CDSD-PM numerical and gradient acceptance on CPU; no clinical claims."""
import copy
import io
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from methods.cdsd.auxiliary import (FeatureCapture, auxiliary_loss,
                                    independent_torch_rng, intensity_views)
from methods.cdsd.losses import (component_keep_loss, contrastive_query_loss,
                                 differentiable_zero, highest_resolution,
                                 sample_features_world, stop_key_contrastive)


class ToySegmentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv3d(1, 4, 3, padding=1)
        self.decoder2 = nn.Sequential(nn.Conv3d(4, 4, 1), nn.Tanh())
        self.out1 = nn.Conv3d(4, 2, 1)
        self.dropout = nn.Dropout3d(0.15)

    def forward(self, data):
        feature = self.decoder2(self.encoder(data))
        logits = self.out1(self.dropout(feature))
        return [logits, F.avg_pool3d(logits, 2)]


def segmentation_loss(logits, target):
    return F.cross_entropy(highest_resolution(logits), target[:, 0].long())


def episode():
    generator = torch.Generator().manual_seed(17)
    data = torch.randn((4, 1, 8, 8, 8), generator=generator)
    target = torch.zeros((4, 1, 8, 8, 8))
    target[:2, :, 2:4, 2:4, 2:4] = 1
    core_g = np.array([[z, y, x] for z in range(2, 4)
                       for y in range(2, 4) for x in range(2, 4)], dtype=float)
    core_c = np.array([[4., 4., 4.], [4., 4., 5.]])
    ring = np.array([[1., 1., 1.], [1., 6., 1.], [6., 1., 6.], [6., 6., 6.]])
    return {'data': data, 'target': target, 'has_pair': True,
            'core_points': [core_g.copy(), core_g.copy(), core_c.copy(), core_c.copy()],
            'ring_points_g2': [ring.copy() for _ in range(4)],
            'ring_points_g3': [ring.copy() for _ in range(4)],
            'crop_affines': [np.eye(4) for _ in range(4)],
            'keep_points': [core_g.copy(), core_g.copy(), None, None]}


class TestLosses(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)

    def test_world_pooling_anisotropic_flipped_affine_and_gradients(self):
        z, y, x = torch.meshgrid(torch.arange(5.), torch.arange(6.), torch.arange(7.), indexing='ij')
        feature = (2 * z + 3 * y - x)[None].requires_grad_()
        affine = np.array([[0, 0, -0.7, 30.], [0, 1.2, 0, -8.], [4., 0, 0, 6.], [0, 0, 0, 1.]])
        index = np.array([[1.25, 2.5, 3.5], [3., 1., 2.]])
        world = index @ affine[:3, :3].T + affine[:3, 3]
        result = sample_features_world(feature, world, affine)
        expected = 2 * index[:, 0] + 3 * index[:, 1] - index[:, 2]
        np.testing.assert_allclose(result.detach().numpy()[:, 0], expected, atol=1e-5)
        result.sum().backward()
        self.assertTrue(torch.isfinite(feature.grad).all())
        self.assertAlmostEqual(float(feature.grad.sum()), 2., places=5)

    def test_keys_and_coordinates_stop_gradient(self):
        query = torch.randn(4, 7, requires_grad=True)
        positive = torch.randn(4, 7, requires_grad=True)
        negative = torch.randn(4, 7, requires_grad=True)
        loss = contrastive_query_loss(query, positive, negative)
        loss.backward()
        self.assertGreater(float(query.grad.abs().sum()), 0.)
        self.assertIsNone(positive.grad)
        self.assertIsNone(negative.grad)
        points = torch.tensor([[1., 1., 1.]], requires_grad=True)
        feature = torch.randn(2, 3, 3, 3, requires_grad=True)
        sample_features_world(feature, points, np.eye(4)).sum().backward()
        self.assertIsNone(points.grad)
        self.assertGreater(float(feature.grad.abs().sum()), 0.)

    def test_all_four_descriptions_are_queries_and_loss_is_stable(self):
        descriptions = torch.randn(4, 6, requires_grad=True)
        loss = stop_key_contrastive(descriptions, temperature=1e-3)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(descriptions.grad).all())
        self.assertTrue((descriptions.grad.abs().sum(1) > 0).all())

    def test_keep_cannot_be_satisfied_by_one_high_response_voxel(self):
        points = np.array([[0., 0., float(x)] for x in range(100)])
        logits = torch.zeros(2, 2, 1, 1, 100)
        logits[:, 1] = -12
        logits[:, 1, :, :, 0] = 12
        logits.requires_grad_()
        loss = component_keep_loss([logits], [points, points], [np.eye(4), np.eye(4)])
        self.assertGreater(float(loss), 10.)
        loss.backward()
        self.assertTrue((logits.grad[:, 1, 0, 0, 1:] < 0).all())
        perfect = logits.detach().clone(); perfect[:, 1] = 12
        good = component_keep_loss(perfect, [points, points], [np.eye(4), np.eye(4)])
        self.assertLess(float(good), 1e-4)
        extreme = logits.detach().clone(); extreme[:, 1] = -1e4; extreme.requires_grad_()
        extreme_loss = component_keep_loss(extreme, [points, points], [np.eye(4), np.eye(4)])
        self.assertTrue(torch.isfinite(extreme_loss))
        extreme_loss.backward()
        self.assertTrue(torch.isfinite(extreme.grad).all())

    def test_deep_supervision_zero(self):
        hi = torch.randn(1, 2, 3, 4, 5, requires_grad=True)
        zero = differentiable_zero([hi, hi[:, :, ::2, ::2, ::2]])
        self.assertEqual(float(zero), 0.)
        zero.backward()
        self.assertEqual(float(hi.grad.abs().sum()), 0.)

    def test_equal_rings_g2_g3_have_identical_loss_and_gradients(self):
        model = ToySegmentation(); projection = nn.Linear(12, 32, bias=False)
        state, head_state = copy.deepcopy(model.state_dict()), copy.deepcopy(projection.state_dict())
        results = []
        for variant in ('G2', 'G3'):
            model.load_state_dict(state); projection.load_state_dict(head_state)
            model.zero_grad(); projection.zero_grad()
            with independent_torch_rng(19):
                loss, stats = auxiliary_loss(model, model.decoder2, projection, episode(),
                                             variant, segmentation_loss)
            loss.backward()
            self.assertEqual(stats['views'], 4)
            self.assertGreater(stats['disc'], 0.)
            gradients = [p.grad.clone() for p in list(model.parameters()) + list(projection.parameters())]
            results.append((loss.detach().clone(), gradients))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
        for a, b in zip(results[0][1], results[1][1]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_g1_same_views_without_projection_gradient(self):
        model = ToySegmentation(); projection = nn.Linear(12, 32, bias=False)
        loss, stats = auxiliary_loss(model, model.decoder2, projection, episode(), 'G1', segmentation_loss)
        loss.backward()
        self.assertEqual(stats['views'], 4)
        self.assertEqual(stats['disc'], 0.)
        self.assertGreater(stats['disc_diagnostic'], 0.)
        self.assertIsNone(projection.weight.grad)
        self.assertGreater(float(model.encoder.weight.grad.abs().sum()), 0.)

    def test_empty_either_ring_falls_back_identically_for_g2_g3(self):
        batch = episode(); batch['ring_points_g2'][2] = np.empty((0, 3))
        model = ToySegmentation(); model.eval()
        projection = nn.Linear(12, 32, bias=False)
        outputs = [auxiliary_loss(model, model.decoder2, projection, batch, group, segmentation_loss)
                   for group in ('G1', 'G2', 'G3')]
        for loss, stats in outputs:
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(stats['mode'], 'gt_only')
            self.assertEqual(stats['views'], 2)
            self.assertEqual(stats['disc'], 0.)
        torch.testing.assert_close(outputs[0][0], outputs[1][0], rtol=0, atol=0)
        torch.testing.assert_close(outputs[1][0], outputs[2][0], rtol=0, atol=0)

    def test_outside_crop_and_missing_whole_gt_are_not_silent(self):
        model = ToySegmentation(); projection = nn.Linear(12, 32, bias=False)
        batch = episode(); batch['keep_points'][0] = np.array([[100., 0., 0.]])
        loss, stats = auxiliary_loss(model, model.decoder2, projection, batch, 'G3', segmentation_loss)
        self.assertEqual(float(loss), 0.)
        self.assertEqual(stats['reason'], 'incomplete_gt')
        loss.backward()
        batch = episode(); del batch['keep_points']
        with self.assertRaisesRegex(ValueError, 'whole-GT'):
            auxiliary_loss(model, model.decoder2, projection, batch, 'G3', segmentation_loss)
        with self.assertRaisesRegex(ValueError, 'outside'):
            sample_features_world(torch.zeros(1, 3, 3, 3), [[20., 0., 0.]], np.eye(4))

    def test_intensity_rng_recovery_and_no_main_rng_consumption(self):
        ct = np.arange(64, dtype=np.float32).reshape(1, 4, 4, 4)
        main_np_state = np.random.get_state(); main_torch_state = torch.random.get_rng_state().clone()
        auxiliary_rng = np.random.RandomState(7)
        checkpoint_rng = auxiliary_rng.get_state()
        first = intensity_views(ct, auxiliary_rng)
        auxiliary_rng.set_state(checkpoint_rng)
        resumed = intensity_views(ct, auxiliary_rng)
        np.testing.assert_array_equal(first[0], ct)
        np.testing.assert_array_equal(first[1], resumed[1])
        after_np_state = np.random.get_state()
        np.testing.assert_array_equal(main_np_state[1], after_np_state[1])
        self.assertEqual(main_np_state[2:], after_np_state[2:])
        with independent_torch_rng(42):
            torch.rand(100)
        torch.testing.assert_close(main_torch_state, torch.random.get_rng_state(), rtol=0, atol=0)

    def test_capture_scope_disabled_equivalence_and_pure_export(self):
        model = ToySegmentation(); model.eval()
        data = episode()['data'][:1]
        original = highest_resolution(model(data))
        capture = FeatureCapture(model.decoder2)
        with capture:
            captured = highest_resolution(model(data))
            self.assertIsNotNone(capture.feature)
        self.assertIsNone(capture.feature)
        self.assertIsNone(capture.handle)
        self.assertEqual(len(model.decoder2._forward_hooks), 0)
        torch.testing.assert_close(original, captured, rtol=0, atol=0)
        # The training-only projection does not enter the backbone state_dict.
        projection = nn.Linear(12, 32, bias=False)
        optimizer = torch.optim.SGD(list(model.parameters()) + list(projection.parameters()), lr=.01, momentum=.99)
        checkpoint = {'network': copy.deepcopy(model.state_dict()), 'head': copy.deepcopy(projection.state_dict()),
                      'optimizer': copy.deepcopy(optimizer.state_dict())}
        restored = ToySegmentation(); restored.eval(); restored.load_state_dict(checkpoint['network'])
        torch.testing.assert_close(highest_resolution(restored(data)), original, rtol=0, atol=0)
        self.assertFalse(any('projection' in name for name in checkpoint['network']))
        with self.assertRaisesRegex(RuntimeError, 'sentinel'):
            with FeatureCapture(model.decoder2):
                model(data)
                raise RuntimeError('sentinel')
        self.assertEqual(len(model.decoder2._forward_hooks), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
