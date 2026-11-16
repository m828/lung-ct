"""Pinned upstream sliding-window prediction and original-space exports."""
from copy import deepcopy
from pathlib import Path

import numpy as np

from .io import require


def predict_case(trainer, image, output_file, probability_file=None):
    from unetr_pp.inference.segmentation_export import save_segmentation_nifti_from_softmax
    data, _, properties = trainer.preprocess_patient([str(image)])
    trainer.network.eval()
    _, softmax = trainer.predict_preprocessed_data_return_seg_and_softmax(
        data, do_mirroring=True, use_sliding_window=True, step_size=0.5,
        use_gaussian=True, all_in_gpu=False, mixed_precision=trainer.fp16)
    softmax = softmax.transpose([0] + [axis + 1 for axis in trainer.transpose_backward])
    export = trainer.plans.get('segmentation_export_params', {})
    output_file = Path(output_file); output_file.parent.mkdir(parents=True, exist_ok=True)
    # The original official export is retained; its optional probabilities are
    # float16 in native cropped space. Mining records that precision explicitly.
    save_segmentation_nifti_from_softmax(
        softmax, str(output_file), deepcopy(properties),
        order=export.get('interpolation_order', 1), region_class_order=trainer.regions_class_order,
        resampled_npz_fname=str(probability_file) if probability_file else None,
        force_separate_z=export.get('force_separate_z'),
        interpolation_order_z=export.get('interpolation_order_z', 0))
    if probability_file is None:
        return None
    with np.load(probability_file, allow_pickle=False) as archive:
        cropped = archive['softmax'][1].astype(np.float32)
    native = np.zeros(tuple(properties['original_size_of_raw_data']), dtype=np.float32)
    bbox = properties['crop_bbox']
    slices = tuple(slice(int(lo), int(lo) + size) for (lo, _), size in zip(bbox, cropped.shape))
    require(native[slices].shape == cropped.shape, 'native probability crop shape mismatch')
    native[slices] = cropped
    return native


def evaluate_predictions(rows, prediction_dir, output):
    """Reuse the public metric contract without imposing MSD case IDs."""
    import sys
    repo = Path(__file__).resolve().parents[2]
    metric_dir = repo / 'repro/unetrpp_msd_lung'
    # The old standalone modules use absolute sibling imports.
    sys.path.insert(0, str(metric_dir))
    try:
        from metrics import foreground_metrics
        from data import read_image, same_geometry
        results = []
        for row in rows:
            if not row.get('label'):
                continue
            p_image, p = read_image(Path(prediction_dir) / (row['case_id'] + '.nii.gz'), True)
            y_image, y = read_image(row['label'], True)
            same_geometry(p_image, y_image, row['case_id'])
            results.append(dict(case_id=row['case_id'], **foreground_metrics(p, y, y_image.GetSpacing()[::-1])))
    finally:
        sys.path.pop(0)
    from .io import write_json
    dice = [r['dice'] for r in results]; hd = [r['hd95_mm'] for r in results if r['hd95_mm'] is not None]
    write_json(output, {'per_case': results, 'summary': {
        'count': len(results), 'mean_dice': float(np.mean(dice)) if dice else None,
        'mean_hd95_mm_valid': float(np.mean(hd)) if hd else None,
        'hd95_valid_count': len(hd), 'empty_predictions': sum(r['prediction_empty'] for r in results),
        'prediction_type': 'raw; no target-fitted postprocessing',
        'empty_rule': 'one empty: Dice0, HD95null; both empty: Dice1, HD95null'}})
    return results
