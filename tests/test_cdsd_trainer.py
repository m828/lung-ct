"""Actual pinned UNETR++ trainer methods with a small injected CPU network.

Set UNETRPP_TEST_UPSTREAM. These are not clinical/model-performance tests; they
exercise the real research subclass and author's G0 iteration/checkpoint code.
"""
import copy
import importlib
import json
import os
import pickle
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM = os.environ.get('UNETRPP_TEST_UPSTREAM')
_IMPORT_ERROR = None
if UPSTREAM:
    sys.path.insert(0, UPSTREAM)
try:
    from methods.cdsd.trainer import (UNETRPPCDSDTrainer, ResearchBoundary,
                                     export_backbone_checkpoint, isolated_aux_rng,
                                     _torch_load)
    from unetr_pp.training.network_training.unetr_pp_trainer_lung import unetr_pp_trainer_lung
except ImportError as error:
    _IMPORT_ERROR = str(error)


class TinyUNETR(nn.Module):
    """Only the heavy network is replaced; trainer/optimizer/checkpoints are real."""
    def __init__(self):
        super().__init__()
        self.decoder2 = nn.Conv3d(1, 16, 1)
        self.out1 = nn.Conv3d(16, 2, 1)
        self.do_ds = True

    def forward(self, x):
        out = self.out1(torch.tanh(self.decoder2(x)))
        if self.do_ds:
            return [out, F.avg_pool3d(out, 2), F.avg_pool3d(out, 4)]
        return out


class ToyDeepSupervisionLoss(nn.Module):
    def forward(self, logits, target):
        if isinstance(logits, (list, tuple)):
            return sum(F.cross_entropy(logit, truth[:, 0].long()) / (2 ** i)
                       for i, (logit, truth) in enumerate(zip(logits, target)))
        return F.cross_entropy(logits, target[:, 0].long())


def main_batch():
    data = np.random.RandomState(4).normal(size=(2, 1, 8, 8, 8)).astype('float32')
    target = np.zeros_like(data)
    target[:, :, 3:5, 3:5, 3:5] = 1
    return {'data': data, 'target': [target, target[:, :, ::2, ::2, ::2], target[:, :, ::4, ::4, ::4]]}


class Provider:
    def __init__(self):
        self.counter = 0

    def prepare(self, trainer, step):
        self.counter += 1
        device = next(trainer.network.parameters()).device
        data = torch.from_numpy(np.random.RandomState(7).normal(size=(4, 1, 8, 8, 8)).astype('float32')).to(device)
        target = torch.zeros_like(data)
        target[:2, :, 3:5, 3:5, 3:5] = 1
        core = np.array([[3., 3., 3.], [4., 4., 4.]])
        ring = np.array([[2., 3., 3.], [5., 4., 4.]])
        all_gt = np.argwhere(np.ones((2, 2, 2))) + 3
        return {'data': data, 'target': target, 'core_points': [core] * 4,
                'ring_points_g2': [ring] * 4, 'ring_points_g3': [ring] * 4,
                'crop_affines': [np.eye(4)] * 4,
                'keep_points': [all_gt, all_gt, None, None],
                'has_pair': True, 'pair_id': 'synthetic-source-pair'}

    def state_dict(self):
        return {'counter': self.counter}

    def load_state_dict(self, state):
        self.counter = state['counter']


@unittest.skipIf(_IMPORT_ERROR is not None, 'reference UNETR++ dependencies unavailable: ' + str(_IMPORT_ERROR))
class ActualTrainerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.plans = self.root / 'plans.pkl'
        with self.plans.open('wb') as stream:
            pickle.dump({'plans_per_stage': {0: {'patch_size': [32, 192, 192]}},
                         'num_modalities': 1, 'num_classes': 1}, stream)

    def tearDown(self):
        self.directory.cleanup()

    def make_trainer(self, variant='G3', **config_updates):
        config = {'variant': variant, 'split': {'train': ['source_train'], 'val': ['source_val']},
                  'seed': 42, 'warmup_steps': 0, 'ramp_steps': 1,
                  'hashes': {'manifest': 'synthetic-manifest'}, 'auxiliary_every': 1}
        config.update(config_updates)
        trainer = UNETRPPCDSDTrainer(str(self.plans), 0, output_folder=str(self.root / ('run_' + variant)),
                                    dataset_directory=str(self.root), stage=0,
                                    deterministic=False, fp16=False, research_config=config)
        with isolated_aux_rng(99):
            trainer.network = TinyUNETR()
        trainer.loss = ToyDeepSupervisionLoss()
        trainer.optimizer = torch.optim.SGD(trainer.network.parameters(), lr=.01, momentum=.99, weight_decay=3e-5, nesterov=True)
        trainer.was_initialized = True
        trainer.num_batches_per_epoch = 1
        trainer.attach_auxiliary_provider(Provider())
        return trainer

    def test_disabled_delegates_exactly_to_authors_iteration(self):
        reference = self.make_trainer('G0')
        disabled = self.make_trainer('G3', enabled=False)
        original_rng = torch.get_rng_state().clone()
        expected = unetr_pp_trainer_lung.run_iteration(reference, iter([main_batch()]), True, False)
        expected_rng = torch.get_rng_state().clone()
        torch.set_rng_state(original_rng)
        observed = disabled.run_iteration(iter([main_batch()]), True, False)
        self.assertEqual(float(expected), float(observed))
        for name, tensor in reference.network.state_dict().items():
            self.assertTrue(torch.equal(tensor, disabled.network.state_dict()[name]), name)
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        self.assertIsNone(disabled.projection)
        self.assertEqual(disabled.auxiliary_provider.counter, 0)

    def test_one_optimizer_step_and_fullres_hook_loss(self):
        trainer = self.make_trainer('G3')
        trainer.global_step = 1
        calls = []
        original_step = trainer.optimizer.step
        def step(*args, **kwargs):
            calls.append(1)
            return original_step(*args, **kwargs)
        trainer.optimizer.step = step
        result = trainer.run_iteration(iter([main_batch()]), True, False)
        self.assertTrue(np.isfinite(result))
        self.assertEqual(len(calls), 1)
        self.assertEqual(trainer.global_step, 2)
        self.assertEqual(trainer.aux_counter, 1)
        self.assertEqual(trainer.auxiliary_provider.counter, 1)
        self.assertEqual(tuple(trainer.projection.weight.shape), (32, 48))
        ids = [id(p) for group in trainer.optimizer.param_groups for p in group['params']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn(id(trainer.projection.weight), ids)
        self.assertTrue(torch.isfinite(trainer.projection.weight.grad).all())
        self.assertGreater(float(trainer.projection.weight.grad.abs().sum()), 0.)
        self.assertFalse(trainer.network.decoder2._forward_hooks)
        self.assertTrue((Path(trainer.output_folder) / 'auxiliary_iterations.jsonl').is_file())

    def test_resume_keeps_head_optimizer_aux_sampler_and_prediction(self):
        whole = self.make_trainer('G3')
        for _ in range(3):
            whole.run_iteration(iter([main_batch()]), True, False)
        first = self.make_trainer('G3')
        first.run_iteration(iter([main_batch()]), True, False)
        checkpoint = self.root / 'checkpoint.model'
        first.save_checkpoint(checkpoint)
        restored = self.make_trainer('G3')
        restored.load_checkpoint(checkpoint, train=True)
        self.assertEqual(restored.auxiliary_provider.counter, 1)
        for _ in range(2):
            restored.run_iteration(iter([main_batch()]), True, False)
        self.assertEqual(restored.global_step, whole.global_step)
        self.assertEqual(restored.aux_counter, whole.aux_counter)
        self.assertEqual(restored.auxiliary_provider.counter, whole.auxiliary_provider.counter)
        for name, tensor in whole.network.state_dict().items():
            torch.testing.assert_close(tensor, restored.network.state_dict()[name], rtol=0, atol=0)
        torch.testing.assert_close(whole.projection.weight, restored.projection.weight, rtol=0, atol=0)
        changed = self.make_trainer('G3', hashes={'manifest': 'changed'})
        with self.assertRaisesRegex(ValueError, 'provenance changed'):
            changed.load_checkpoint(checkpoint, train=True)

    def test_common_warmup_fork_adds_head_after_base_optimizer(self):
        first = self.make_trainer('G0', warmup_steps=2)
        for _ in range(2): first.run_iteration(iter([main_batch()]), True, False)
        checkpoint = self.root / 'warmup.model'; first.save_checkpoint(checkpoint)
        g2 = self.make_trainer('G2', warmup_steps=2, hashes={'manifest': 'synthetic-manifest', 'catalog': 'common-bank'})
        g3 = self.make_trainer('G3', warmup_steps=2, hashes={'manifest': 'synthetic-manifest', 'catalog': 'common-bank'})
        for trainer in (g2, g3): trainer.load_checkpoint(checkpoint, train=True, fork_from_warmup=True)
        self.assertEqual(g2.global_step, 2)
        torch.testing.assert_close(g2.projection.weight, g3.projection.weight, rtol=0, atol=0)
        for name, tensor in g2.network.state_dict().items():
            torch.testing.assert_close(tensor, g3.network.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(len(g2.optimizer.param_groups), 1)
        self.assertEqual(len(g2.optimizer.param_groups[0]['params']), 5)

    def test_export_removes_head_optimizer_and_restores_author_metadata(self):
        trainer = self.make_trainer('G3'); trainer.global_step = 1
        trainer.run_iteration(iter([main_batch()]), True, False)
        source = self.root / 'method.model'; trainer.save_checkpoint(source)
        exported = self.root / 'export/model_final_checkpoint.model'
        export_backbone_checkpoint(source, exported)
        payload = _torch_load(exported)
        self.assertNotIn('cdsd_research', payload)
        self.assertIsNone(payload['optimizer_state_dict'])
        self.assertTrue(all('projection' not in key for key in payload['state_dict']))
        with Path(str(exported) + '.pkl').open('rb') as stream:
            self.assertEqual(pickle.load(stream)['name'], 'unetr_pp_trainer_lung')
        pure = TinyUNETR(); pure.load_state_dict(payload['state_dict'])
        data = torch.ones((1, 1, 8, 8, 8))
        torch.testing.assert_close(trainer.network(data)[0], pure(data)[0], rtol=0, atol=0)

    def test_source_manifest_split_excludes_unlisted_cases(self):
        trainer = self.make_trainer('G0')
        trainer.dataset = {'source_train': {}, 'source_val': {}}
        trainer.do_split()
        self.assertEqual(list(trainer.dataset_tr), ['source_train'])
        self.assertEqual(list(trainer.dataset_val), ['source_val'])
        trainer.dataset['external_target'] = {}
        with self.assertRaisesRegex(ValueError, 'extra'):
            trainer.do_split()

    def test_bounded_warmup_never_marks_full_training_final(self):
        trainer = self.make_trainer('G0', warmup_epochs=2, stop_after_epochs=2)
        trainer.epoch = 1; trainer.global_step = 2
        trainer.all_tr_losses = [1., 1.]; trainer.all_val_losses = [1., 1.]
        with patch.object(unetr_pp_trainer_lung, 'on_epoch_end', return_value=True):
            with self.assertRaises(ResearchBoundary) as caught:
                trainer.on_epoch_end()
        self.assertEqual(caught.exception.completed_epochs, 2)
        self.assertTrue(Path(caught.exception.checkpoint).is_file())
        self.assertEqual(trainer.max_num_epochs, 1000)
        self.assertFalse((Path(trainer.output_folder) / 'model_final_checkpoint.model').exists())

    def test_real_author_auxiliary_dicece_masks_padding_and_preserves_target(self):
        from unetr_pp.training.loss_functions.dice_loss import DC_and_CE_loss
        from unetr_pp.training.loss_functions.deep_supervision import MultipleOutputLoss2
        trainer = self.make_trainer('G3')
        base_loss = DC_and_CE_loss({'batch_dice': False, 'smooth': 1e-5, 'do_bg': False}, {})
        trainer.loss = MultipleOutputLoss2(base_loss, [0.5, 0.3, 0.2])
        hi = torch.randn(2, 2, 8, 8, 8, requires_grad=True)
        logits = [hi, F.avg_pool3d(hi, 2), F.avg_pool3d(hi, 4)]
        target = torch.zeros(2, 1, 8, 8, 8)
        target[:, :, 0] = -1
        target[:, :, 3:5, 3:5, 3:5] = 1
        before = target.clone()
        loss = trainer.aux_seg_loss_adapter(logits, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.equal(target, before))
        self.assertIsNone(base_loss.ignore_label)
        self.assertEqual(base_loss.ce.reduction, 'mean')
        # A full-resolution-only check isolates padding gradients from the
        # intentional coarse cell pooling receptive fields.
        trainer._auxiliary_segmentation_loss = None
        trainer.loss = base_loss
        direct = torch.randn(2, 2, 8, 8, 8, requires_grad=True)
        trainer.aux_seg_loss_adapter(direct, target).backward()
        self.assertEqual(float(direct.grad[:, :, 0].abs().sum()), 0.)
        self.assertGreater(float(direct.grad[:, :, 1:].abs().sum()), 0.)
        all_invalid = torch.full_like(target, -1)
        zero = trainer.aux_seg_loss_adapter(direct, all_invalid)
        self.assertTrue(torch.isfinite(zero))
        self.assertEqual(float(zero), 0.)

    def test_real_upstream_epoch_loop_stops_at_warmup_and_restores_do_ds(self):
        class StaticIterator:
            def __iter__(self): return self
            def __next__(self): return main_batch()
            def next(self): return next(self)
        trainer = self.make_trainer('G0', warmup_epochs=1, warmup_steps=1, stop_after_epochs=1)
        trainer.tr_gen = StaticIterator(); trainer.val_gen = StaticIterator()
        trainer.num_val_batches_per_epoch = 1
        # Only optional plotting is omitted, not the actual upstream epoch loop,
        # online evaluation, loss update, schedule, checkpoint or boundary hook.
        with patch.object(trainer, 'plot_network_architecture', return_value=None), \
             patch.object(trainer, 'plot_progress', return_value=None):
            with self.assertRaises(ResearchBoundary) as caught:
                trainer.run_training()
        self.assertEqual(trainer.global_step, 1)
        self.assertEqual(len(trainer.all_tr_losses), 1)
        self.assertEqual(len(trainer.all_val_losses), 1)
        self.assertTrue(trainer.network.do_ds)
        checkpoint = _torch_load(caught.exception.checkpoint)
        self.assertEqual(checkpoint['epoch'], 1)
        self.assertEqual(checkpoint['cdsd_research']['phase'], 'warmup_boundary')
        self.assertFalse((Path(trainer.output_folder) / 'model_final_checkpoint.model').exists())

    def test_aux_rng_does_not_consume_main_stream(self):
        random.seed(12); np.random.seed(12); torch.manual_seed(12)
        expected = (random.random(), np.random.rand(), torch.rand(3))
        random.seed(12); np.random.seed(12); torch.manual_seed(12)
        with isolated_aux_rng(1234):
            random.random(); np.random.rand(); torch.rand(100)
        observed = (random.random(), np.random.rand(), torch.rand(3))
        self.assertEqual(expected[:2], observed[:2])
        self.assertTrue(torch.equal(expected[2], observed[2]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
