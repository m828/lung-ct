"""Manifest CLI and actual upstream source-only preprocessing on synthetic CT."""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from methods.cdsd.io import load_manifest, write_json

UPSTREAM = os.environ.get('UNETRPP_TEST_UPSTREAM')
ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_manifest_patient_leak_and_path_alias(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{'case_id': 'a', 'patient_id': 'p', 'split': 'train', 'image': 'a.nii.gz', 'label': 'a_y.nii.gz'},
                    {'case_id': 'b', 'patient_id': 'p', 'split': 'val', 'image': 'b.nii.gz', 'label': 'b_y.nii.gz'}]
            write_json(root / 'patients.json', {'cases': rows})
            with self.assertRaisesRegex(ValueError, 'patient leakage'):
                load_manifest(root / 'patients.json')
            rows[1]['patient_id'] = 'q'; rows[1]['image'] = 'a.nii.gz'
            write_json(root / 'patients.json', {'cases': rows})
            with self.assertRaisesRegex(ValueError, 'image reused'):
                load_manifest(root / 'patients.json')

    def test_cli_help_and_bad_input(self):
        for command in ['', 'audit', 'prepare', 'warmup', 'mine', 'train', 'evaluate', 'export']:
            result = subprocess.run([sys.executable, '-m', 'methods.cdsd.run'] + ([command] if command else []) + ['--help'], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([sys.executable, '-m', 'methods.cdsd.run', 'audit', '--manifest', temp + '/missing.json', '--output', temp + '/audit.json'], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)

    @unittest.skipUnless(UPSTREAM, 'set UNETRPP_TEST_UPSTREAM for real preprocessing')
    def test_real_source_only_prepare_cli(self):
        # Execute planner + preprocessor in its own interpreter, so upstream
        # module-level path globals cannot leak between research runs/tests.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); rows = []
            expected_train = []
            for i in range(4):
                case = 'source_' + str(i)
                arr = np.random.RandomState(i + 51).normal(-600 if i < 3 else 5000, 15, (18, 40, 44)).astype(np.float32)
                mask = np.zeros(arr.shape, np.uint8); mask[7:11, 17:23, 18:24] = 1
                if i < 3: expected_train.extend(arr[mask.astype(bool)][::10].tolist())
                for name, array in [('ct', arr), ('gt', mask)]:
                    image = sitk.GetImageFromArray(array); image.SetSpacing((0.8, 0.9, 2.5))
                    sitk.WriteImage(image, str(root / (case + '_' + name + '.nii.gz')))
                rows.append({'case_id': case, 'patient_id': case, 'split': 'train' if i < 3 else 'val',
                             'image': str(root / (case + '_ct.nii.gz')), 'label': str(root / (case + '_gt.nii.gz'))})
            write_json(root / 'patients.json', {'cases': rows})
            result = subprocess.run([sys.executable, '-m', 'methods.cdsd.run', 'prepare', '--upstream', UPSTREAM,
                                     '--manifest', str(root / 'patients.json'), '--output', str(root / 'prepared'), '--threads', '1'],
                                    cwd=ROOT, capture_output=True, text=True)
            log = (root / 'prepared/prepare.log').read_text() if (root / 'prepared/prepare.log').exists() else ''
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout + log)
            index = json.loads((root / 'prepared/index.json').read_text())
            self.assertEqual(index['fit_cases'], ['source_0', 'source_1', 'source_2'])
            self.assertEqual(set(index['cases']), {r['case_id'] for r in rows})
            with open(index['plans_path'], 'rb') as stream: plans = pickle.load(stream)
            stats = plans['dataset_properties']['intensityproperties'][0]
            self.assertAlmostEqual(stats['mean'], float(np.mean(expected_train)), places=4)
            self.assertLess(stats['mean'], 0)  # held-out CT intensity=5000 was never fitted
            self.assertEqual(list(plans['plans_per_stage'][index['stage']]['patch_size']), [32, 192, 192])
            with open(index['cases']['source_3']['properties_file'], 'rb') as stream:
                props = pickle.load(stream)
            self.assertIn('class_locations', props)
            self.assertTrue(props['list_of_data_files'][0].endswith('source_3_0000.nii.gz'))


if __name__ == '__main__':
    unittest.main()
