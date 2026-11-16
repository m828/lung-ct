"""Guards at the launcher boundary and the actual official NIfTI exporter."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import SimpleITK as sitk

from methods.cdsd.run import check_training_boundary, validate_evaluation_rows, run_stage

UPSTREAM = os.environ.get('UNETRPP_TEST_UPSTREAM')


class HandoffTests(unittest.TestCase):
    def test_completed_epoch_boundary_cannot_update_again(self):
        with self.assertRaisesRegex(ValueError, 'already reached'):
            check_training_boundary(SimpleNamespace(epoch=200), {'stop_after_epochs': 200})
        with self.assertRaisesRegex(ValueError, 'already reached'):
            check_training_boundary(SimpleNamespace(epoch=1000), {})
        check_training_boundary(SimpleNamespace(epoch=201), {'stop_after_epochs': 202})

    def test_external_evaluation_rejects_source_identity(self):
        source = {'case_id': 'a', 'patient_id': 'patient-a', 'image': '/source/a.nii.gz', 'label': '/source/a_y.nii.gz'}
        index = {'cases': {'a': source}, 'split': {'train': ['a'], 'val': []}}
        target = dict(source, case_id='anonymous-target', image='/target/x.nii.gz')
        with self.assertRaisesRegex(ValueError, 'overlaps source'):
            validate_evaluation_rows([target], index, 'target')
        target['patient_id'] = 'unseen-patient'
        validate_evaluation_rows([target], index, 'target')
        with self.assertRaisesRegex(ValueError, 'empty'):
            validate_evaluation_rows([], index, 'train')

    @unittest.skipUnless(UPSTREAM, 'requires actual pinned upstream')
    def test_mine_rejects_nonwarmup_before_model_or_image_access(self):
        state = {'config': {'variant': 'G3'}}
        args = SimpleNamespace(command='mine', checkpoint=Path('/not-read'), output=Path('/not-created'))
        with patch('methods.cdsd.trainer._torch_load', return_value={'cdsd_research': state}), patch('methods.cdsd.run.create_trainer') as factory:
            with self.assertRaisesRegex(ValueError, 'common G0 warmup'):
                run_stage(args, {})
            factory.assert_not_called()

    @unittest.skipUnless(UPSTREAM, 'requires actual pinned exporter')
    def test_official_export_and_native_probability_reconstruction(self):
        from methods.cdsd.inference import predict_case, evaluate_predictions
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            props = {'original_size_of_raw_data': [7, 8, 9], 'size_after_cropping': [5, 6, 6],
                     'crop_bbox': [[1, 6], [1, 7], [2, 8]], 'original_spacing': [2.5, .9, .8],
                     'spacing_after_resampling': [2.5, .9, .8], 'itk_spacing': [.8, .9, 2.5],
                     'itk_origin': [10., 20., 30.], 'itk_direction': [1.,0.,0.,0.,1.,0.,0.,0.,1.]}
            probabilities = np.stack([np.full((3,3,3), .25, np.float32), np.full((3,3,3), .75, np.float32)])
            trainer = SimpleNamespace(network=Mock(), plans={}, regions_class_order=None, fp16=False,
                                      transpose_backward=[0,1,2], preprocess_patient=lambda files: (None,None,props),
                                      predict_preprocessed_data_return_seg_and_softmax=lambda *args, **kwargs: (None, probabilities))
            pred = root / 'pred/heldout.nii.gz'
            native = predict_case(trainer, '/no-image-read-by-stub', pred, root / 'probabilities.npz')
            expected = np.zeros((7,8,9), np.uint8); expected[1:6,1:7,2:8] = 1
            self.assertTrue(np.array_equal(native, expected * .75))
            image = sitk.ReadImage(str(pred)); self.assertTrue(np.allclose(image.GetSpacing(), (.8,.9,2.5), atol=1e-6))
            self.assertTrue(np.array_equal(sitk.GetArrayFromImage(image), expected))
            label = root / 'label.nii.gz'; sitk.WriteImage(image, str(label))
            rows = evaluate_predictions([{'case_id': 'heldout', 'label': str(label)}], root / 'pred', root / 'metrics.json')
            self.assertEqual(rows[0]['dice'], 1.0)
            self.assertEqual(rows[0]['hd95_mm'], 0.0)


if __name__ == '__main__': unittest.main()
