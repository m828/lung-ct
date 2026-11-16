"""CPU acceptance tests using synthetic volumes only; no public CT downloads."""
import ast
import copy
import json
import os
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from common import (HERE, PLANS, SPLIT_SHA, TASK, check_cases, check_split, extract_split,
                    fixed_split, split_hash, split_method, write_json)
from data import adapt_fallback_plans, pp_audit, raw_audit, stage_raw
from metrics import evaluate, export_metrics, foreground_metrics
from worker import install_hooks

UPSTREAM = os.environ.get('UNETRPP_TEST_UPSTREAM')


def volume(path, array=None, origin=(0., 0., 0.)):
    if array is None:
        array = np.zeros((7, 8, 9), dtype=np.uint8)
        array[2:4, 3:5, 4:6] = 1
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((0.8, 1.5, 3.0)); image.SetOrigin(origin)
    sitk.WriteImage(image, str(path))


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.raw = self.root / 'Task06_Lung'
        self.split = fixed_split()
        for group in ('imagesTr', 'labelsTr', 'imagesTs'):
            (self.raw / group).mkdir(parents=True)
        for case in self.split['train'] + self.split['val']:
            volume(self.raw / 'imagesTr' / (case + '.nii.gz'))
            volume(self.raw / 'labelsTr' / (case + '.nii.gz'))
        volume(self.raw / 'imagesTs/lung_999.nii.gz')

    def tearDown(self):
        self.tmp.cleanup()

    def test_fixed_split_and_duplicates(self):
        self.assertEqual(split_hash(self.split), SPLIT_SHA)
        wrong = copy.deepcopy(self.split); wrong['train'][0] = wrong['train'][1]
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            check_split(wrong)
        wrong = copy.deepcopy(self.split); wrong['val'].reverse()
        with self.assertRaisesRegex(ValueError, 'order'):
            check_split(wrong)

    @unittest.skipUnless(UPSTREAM, 'set UNETRPP_TEST_UPSTREAM to pinned checkout')
    def test_source_extraction_and_actual_do_split(self):
        self.assertEqual(extract_split(UPSTREAM), self.split)
        # Execute the original method AST without importing torch. Existing split
        # deliberately contains a wrong selection; author's in-method override wins.
        task = self.root / 'pp'; task.mkdir()
        with (task / 'splits_final.pkl').open('wb') as stream:
            pickle.dump([{'train': [], 'val': []}], stream)
        def load(path):
            with open(path, 'rb') as stream:
                return pickle.load(stream)
        namespace = dict(np=np, OrderedDict=OrderedDict, join=os.path.join,
                         isfile=os.path.isfile, load_pickle=load)
        module = ast.Module(body=[split_method(UPSTREAM)], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), '<pinned-do_split>', 'exec'), namespace)
        trainer = types.SimpleNamespace(fold=0, dataset_directory=str(task),
                    dataset={c: c for c in self.split['train'] + self.split['val']},
                    print_to_log_file=lambda *a, **kw: None)
        namespace['do_split'](trainer)
        self.assertEqual(list(trainer.dataset_tr), sorted(self.split['train']))
        self.assertEqual(list(trainer.dataset_val), sorted(self.split['val']))

    def test_raw_and_blind_preservation(self):
        self.assertEqual(raw_audit(self.raw)['labeled_count'], 63)
        stage_raw(self.raw, self.root / 'derived' / TASK)
        self.assertTrue((self.raw / 'imagesTs/lung_999.nii.gz').is_file())
        self.assertEqual(list((self.root / 'derived' / TASK / 'imagesTs').iterdir()), [])
        self.assertEqual(len(list((self.root / 'derived' / TASK / 'imagesTr').glob('*_0000.nii.gz'))), 63)

    def test_missing_unexpected_and_geometry_errors(self):
        case = self.split['val'][0]
        label = self.raw / 'labelsTr' / (case + '.nii.gz')
        label.unlink()
        with self.assertRaisesRegex(ValueError, case): raw_audit(self.raw)
        volume(label, origin=(2., 0., 0.))
        with self.assertRaisesRegex(ValueError, 'Origin mismatch'): raw_audit(self.raw)
        volume(label)
        volume(self.raw / 'imagesTr/lung_999.nii.gz')
        with self.assertRaisesRegex(ValueError, 'unexpected=.*lung_999'): raw_audit(self.raw)

    def test_empty_corrupt_and_nonbinary_masks(self):
        label = self.raw / 'labelsTr' / (self.split['train'][0] + '.nii.gz')
        volume(label, np.zeros((7, 8, 9), np.uint8))
        with self.assertRaisesRegex(ValueError, 'empty ground truth'): raw_audit(self.raw)
        volume(label, np.full((7, 8, 9), 2, np.uint8))
        with self.assertRaisesRegex(ValueError, 'labels 0,1'): raw_audit(self.raw)
        label.write_bytes(b'not a NIfTI')
        with self.assertRaises(RuntimeError): raw_audit(self.raw)

    def test_preprocessed_validation(self):
        root = self.root / 'pp'; task = root / TASK; folder = task / 'test_stage0'; folder.mkdir(parents=True)
        (task / 'gt_segmentations').mkdir()
        plans = dict(num_modalities=1, num_classes=1, data_identifier='test', plans_per_stage={0: dict(batch_size=2, patch_size=[32, 192, 192])})
        with (task / PLANS).open('wb') as stream: pickle.dump(plans, stream)
        for case in self.split['train'] + self.split['val']:
            arr = np.zeros((2, 7, 8, 9), np.float32); arr[-1, 2:4, 3:5, 4:6] = 1
            np.savez_compressed(folder / (case + '.npz'), data=arr)
            props = {key: [] for key in ('original_size_of_raw_data', 'original_spacing', 'crop_bbox', 'itk_spacing', 'itk_origin', 'itk_direction', 'size_after_cropping')}
            props['list_of_data_files'] = ['/author/path/' + case + '_0000.nii.gz']
            with (folder / (case + '.pkl')).open('wb') as stream: pickle.dump(props, stream)
            volume(task / 'gt_segmentations' / (case + '.nii.gz'))
        self.assertEqual(pp_audit(root, self.raw)['batch_size_from_plans'], 2)
        (folder / (self.split['val'][0] + '.npz')).unlink()
        with self.assertRaisesRegex(ValueError, 'preprocessed npz: missing'): pp_audit(root, self.raw)

    def test_physical_hd95_and_empty_conventions(self):
        p = np.zeros((5, 5, 5), np.uint8); p[1, 2, 2] = 1
        g = np.zeros_like(p); g[2, 2, 2] = 1
        result = foreground_metrics(p, g, (3., 1., 1.))
        self.assertEqual(result['dice'], 0.)
        self.assertEqual(result['hd95_mm'], 3.)
        self.assertEqual(foreground_metrics(g, g, (3., 1., 1.))['dice'], 1.)
        for pred, gt, dice in [(p * 0, g, 0.), (p, g * 0, 0.), (p * 0, g * 0, 1.)]:
            result = foreground_metrics(pred, gt, (3., 1., 1.))
            self.assertEqual(result['dice'], dice); self.assertIsNone(result['hd95_mm'])

    def test_full_fixed13_export_and_mismatch(self):
        pred = self.root / 'pred'; pred.mkdir()
        for i, case in enumerate(self.split['val']):
            volume(pred / (case + '.nii.gz'), np.zeros((7, 8, 9), np.uint8) if i == 0 else None)
        summary = export_metrics(pred, self.raw / 'labelsTr', self.root / 'metrics', 'author')
        self.assertAlmostEqual(summary['mean_foreground_dice'], 12 / 13)
        self.assertEqual(summary['hd95_valid_count'], 12)
        self.assertEqual(summary['empty_prediction_count'], 1)
        self.assertAlmostEqual(summary['delta_from_paper_percentage_points'], 1200 / 13 - 80.68)
        self.assertTrue((self.root / 'metrics/per_case.csv').is_file())
        volume(pred / (self.split['val'][1] + '.nii.gz'), origin=(0., 0., 4.))
        with self.assertRaisesRegex(ValueError, 'Origin mismatch'): evaluate(pred, self.raw / 'labelsTr', self.split['val'])

    def test_cli_help_and_missing_data(self):
        for command in ['', 'split', 'check-data', 'preprocess', 'eval', 'train', 'metrics']:
            args = [sys.executable, str(HERE / 'run.py')] + ([command] if command else []) + ['--help']
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([sys.executable, str(HERE / 'run.py'), 'check-data', '--raw-data', str(self.root / 'missing'), '--output', str(self.root / 'report.json')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('missing folder', result.stderr)

    def test_runtime_hook_smoke_and_final_reload(self):
        split = self.split; root = self.root
        class Fake:
            def do_split(self):
                self.dataset_tr = OrderedDict((c, c) for c in sorted(split['train']))
                self.dataset_val = OrderedDict((c, c) for c in sorted(split['val']))
            def initialize(self): pass
            def load_final_checkpoint(self, train=False): self.reloaded_final = True
            def validate(self, **kwargs): return dict(kwargs, actual=list(self.dataset_val))
        install_hooks(Fake, root, 'eval', split['val'][0])
        trainer = Fake(); trainer.fold = 0
        trainer.dataset = dict.fromkeys(split['train'] + split['val'])
        trainer.output_folder = str(root)
        (root / 'model_final_checkpoint.model').write_bytes(b'synthetic checkpoint, never loaded')
        trainer.do_split()
        result = trainer.validate(run_postprocessing_on_folds=True)
        self.assertEqual(result['actual'], [split['val'][0]])
        self.assertFalse(result['run_postprocessing_on_folds'])
        trainer.dataset['lung_999'] = None
        with self.assertRaisesRegex(ValueError, 'unexpected'): trainer.do_split()
        class Final(Fake):
            def do_split(self): Fake.do_split(self)
            def validate(self, **kwargs): return kwargs
        install_hooks(Final, root, 'train', None)
        trainer = Final(); trainer.output_folder = str(root)
        trainer.dataset_val = OrderedDict.fromkeys(sorted(split['val']))
        trainer.validate()
        self.assertTrue(trainer.reloaded_final)


    def test_fallback_adaptation_is_explicit_and_records_original(self):
        root = self.root / 'fallback'; task = root / TASK; task.mkdir(parents=True)
        plans = {'plans_per_stage': {0: {'patch_size': [64, 64, 64]}, 1: {'patch_size': [64, 128, 128]}}}
        with (task / PLANS).open('wb') as stream: pickle.dump(plans, stream)
        with self.assertRaisesRegex(ValueError, '--adapt-fullres-patch'):
            adapt_fallback_plans(root, self.root, False)
        report = adapt_fallback_plans(root, self.root, True)
        self.assertTrue(report['changed'])
        self.assertNotEqual(report['original_plans_sha256'], report['actual_plans_sha256'])
        with (self.root / 'planner_generated_plans.pkl').open('rb') as stream:
            self.assertEqual(pickle.load(stream), plans)
        with (task / PLANS).open('rb') as stream:
            self.assertEqual(list(pickle.load(stream)['plans_per_stage'][1]['patch_size']), [32, 192, 192])

    def test_output_cannot_overlap_inputs(self):
        from run import safe_output
        for output in (self.raw, self.raw / 'derived', self.root):
            with self.assertRaisesRegex(ValueError, 'disjoint'):
                safe_output(output, [self.raw])
        safe_output(self.root / 'sibling', [self.raw])

    def test_hd95_matches_reference_medpy(self):
        try:
            from medpy.metric.binary import hd95, dc
        except ImportError:
            self.skipTest('MedPy is exercised separately in the Python 3.8 reference-metrics environment')
        rng = np.random.RandomState(42)
        for index in range(4):
            p, g = rng.rand(9, 8, 7) > 0.7, rng.rand(9, 8, 7) > 0.8
            spacing = (3.0, 1.5, 0.8)
            result = foreground_metrics(p, g, spacing)
            self.assertAlmostEqual(result['hd95_mm'], hd95(p, g, voxelspacing=spacing, connectivity=1), places=12)
            self.assertAlmostEqual(result['dice'], dc(p, g), places=12)

    def test_python38_syntax(self):
        for path in HERE.glob('*.py'):
            ast.parse(path.read_text(), filename=str(path), feature_version=(3, 8))


if __name__ == '__main__':
    unittest.main(verbosity=2)
