"""Foreground metrics in original physical space; no resampling or postprocessing."""
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

from common import check_cases, fixed_split, require, write_json
from data import nifti_index, read_image, same_geometry

EMPTY_RULE = {'both_empty': {'dice': 1.0, 'hd95_mm': None},
              'one_empty': {'dice': 0.0, 'hd95_mm': None},
              'hd95_aggregation': 'mean of finite nonempty pairs only; count and empty-prediction count reported',
              'surface': 'connectivity=1, pooled bidirectional surface distances, percentile=95 (MedPy convention)'}


def foreground_metrics(prediction, reference, spacing_zyx):
    p, g = prediction.astype(bool), reference.astype(bool)
    require(p.shape == g.shape and p.ndim == 3, 'metrics require matching 3D arrays')
    require(len(spacing_zyx) == 3 and min(spacing_zyx) > 0 and np.isfinite(spacing_zyx).all(), 'invalid metric spacing')
    pn, gn = int(p.sum()), int(g.sum())
    dice = 2.0 * int((p & g).sum()) / (pn + gn) if pn + gn else 1.0
    hd = None
    if pn and gn:
        structure = generate_binary_structure(3, 1)
        ps = p ^ binary_erosion(p, structure=structure, border_value=0)
        gs = g ^ binary_erosion(g, structure=structure, border_value=0)
        d_to_g = distance_transform_edt(~gs, sampling=spacing_zyx)[ps]
        d_to_p = distance_transform_edt(~ps, sampling=spacing_zyx)[gs]
        hd = float(np.percentile(np.concatenate([d_to_g, d_to_p]), 95))
    return {'dice': dice, 'hd95_mm': hd, 'prediction_empty': not pn,
            'reference_empty': not gn, 'prediction_voxels': pn, 'reference_voxels': gn}


def evaluate(predictions, labels, cases):
    pred_index = nifti_index(predictions)
    gt_index = nifti_index(labels)
    check_cases(pred_index, cases, 'predictions')
    require(set(cases) <= set(gt_index), 'missing reference labels: ' + str(sorted(set(cases) - set(gt_index))))
    rows = []
    for case in cases:
        p_image, p = read_image(pred_index[case], mask=True)
        g_image, g = read_image(gt_index[case], mask=True)
        same_geometry(p_image, g_image, case)
        rows.append(dict(case=case, **foreground_metrics(p, g, g_image.GetSpacing()[::-1])))
    valid_hd = [r['hd95_mm'] for r in rows if r['hd95_mm'] is not None]
    mean_dice = float(np.mean([r['dice'] for r in rows]))
    return rows, {'cases': cases, 'count': len(rows), 'mean_foreground_dice': mean_dice,
                  'mean_dice_percent': mean_dice * 100, 'paper_reference_percent': 80.68,
                  'delta_from_paper_percentage_points': mean_dice * 100 - 80.68 if cases == fixed_split()['val'] else None,
                  'mean_hd95_mm_valid_cases': float(np.mean(valid_hd)) if valid_hd else None,
                  'hd95_valid_count': len(valid_hd), 'empty_prediction_count': sum(r['prediction_empty'] for r in rows),
                  'empty_rule': EMPTY_RULE,
                  'paper_comparison_applicable': cases == fixed_split()['val']}


def export_metrics(predictions, labels, output, source, cases=None, postprocessing=None):
    cases = fixed_split()['val'] if cases is None else cases
    if postprocessing is not None:
        check_cases(postprocessing['postprocessing_rule_selection_cases'], fixed_split()['val'], 'postprocessing rule selection')
    rows, summary = evaluate(predictions, labels, cases)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    with (output / 'per_case.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary.update(source=source, predictions=str(Path(predictions).resolve()),
                   labels=str(Path(labels).resolve()), postprocessing=postprocessing)
    write_json(output / 'metrics.json', {'summary': summary, 'per_case': rows})
    return summary
