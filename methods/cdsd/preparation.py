"""Source-only plans fitting and fixed-plans held-out preprocessing."""
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .io import (PLANS_NAME, TASK, audit_manifest, check_upstream, digest,
                 load_manifest, object_hash, read_json, require, source_split, write_json)


def configure_upstream(upstream, prepared, results):
    upstream = check_upstream(upstream)
    root = Path(prepared).resolve()
    os.environ.update(unetr_pp_preprocessed=str(root / 'preprocessed'),
                      unetr_pp_raw_data_base=str(root / 'raw_base'), RESULTS_FOLDER=str(Path(results).resolve()))
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    return upstream


def _copy_case(row, image_dir, label_dir):
    image_dir.mkdir(parents=True, exist_ok=True); label_dir.mkdir(parents=True, exist_ok=True)
    image = image_dir / (row['case_id'] + '_0000.nii.gz')
    label = label_dir / (row['case_id'] + '.nii.gz')
    shutil.copy2(row['image'], image); shutil.copy2(row['label'], label)
    return image, label


def prepare(manifest, upstream, output, threads=4):
    rows = load_manifest(manifest)
    output = Path(output).resolve()
    require(not output.exists(), 'preparation output must be new')
    for row in rows:
        for key in ('image', 'label'):
            if row.get(key):
                source = Path(row[key])
                require(output != source and output not in source.parents and source not in output.parents,
                        'preparation output overlaps input')
    audit = audit_manifest(rows)
    require(threads > 0, 'threads must be positive')
    output.mkdir(parents=True)
    write_json(output / 'input_audit.json', audit)
    write_json(output / 'manifest.json', {'schema_version': 1, 'cases': rows})
    upstream = configure_upstream(upstream, output, output / 'unused_results')
    task_raw = output / 'raw_base/unetr_pp_raw_data' / TASK
    train = [row for row in rows if row['split'] == 'train']
    val = [row for row in rows if row['split'] == 'val']
    for row in train:
        _copy_case(row, task_raw / 'imagesTr', task_raw / 'labelsTr')
    (task_raw / 'imagesTs').mkdir(parents=True)
    write_json(task_raw / 'dataset.json', {
        'name': 'Lung1 source training only', 'tensorImageSize': '3D', 'modality': {'0': 'CT'},
        'labels': {'0': 'background', '1': 'primary_tumour'}, 'numTraining': len(train), 'numTest': 0,
        'training': [{'image': './imagesTr/' + r['case_id'] + '.nii.gz',
                      'label': './labelsTr/' + r['case_id'] + '.nii.gz'} for r in train], 'test': []})
    command = [sys.executable, str(upstream / 'unetr_pp/experiment_planning/nnFormer_plan_and_preprocess.py'),
               '-t', '501', '-pl3d', 'ExperimentPlanner3D_v21', '-pl2d', 'None',
               '-tl', str(threads), '-tf', str(threads), '--verify_dataset_integrity']
    with (output / 'prepare.log').open('w') as stream:
        stream.write('COMMAND ' + repr(command) + '\n'); stream.flush()
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    task_dir = output / 'preprocessed' / TASK
    plans_path = task_dir / PLANS_NAME
    shutil.copy2(plans_path, output / 'planner_generated_plans.pkl')
    with plans_path.open('rb') as stream:
        plans = pickle.load(stream)
    stage = list(plans['plans_per_stage'])[-1]
    original_patch = np.asarray(plans['plans_per_stage'][stage]['patch_size']).tolist()
    # The lung architecture is fixed; apply the same explicit source-task
    # metadata adaptation to ALL four variants, never to the public baseline.
    plans['plans_per_stage'][stage]['patch_size'] = np.array([32, 192, 192])
    with plans_path.open('wb') as stream:
        pickle.dump(plans, stream)
    data_dir = task_dir / (plans['data_identifier'] + '_stage' + str(stage))
    from unetr_pp.preprocessing.preprocessing import GenericPreprocessor
    from unetr_pp.preprocessing.cropping import ImageCropper
    require(plans.get('preprocessor_name', 'GenericPreprocessor') == 'GenericPreprocessor', 'unsupported preprocessor')
    preprocessor = GenericPreprocessor(plans['normalization_schemes'], plans['use_mask_for_norm'],
                                      plans['transpose_forward'], plans['dataset_properties']['intensityproperties'])
    # Validation never enters DatasetAnalyzer or planner. Use the fixed train
    # normalization/current_spacing through the SAME upstream preprocessor.
    if val:
        val_lists = []
        for row in val:
            im, gt = _copy_case(row, output / 'fixed_val/images', output / 'fixed_val/labels')
            val_lists.append([str(im), str(gt)])
        val_crop = output / 'fixed_val/cropped'
        ImageCropper(threads, str(val_crop)).run_cropping(val_lists, overwrite_existing=False)
        for row in val:
            preprocessor._run_internal(plans['plans_per_stage'][stage]['current_spacing'], row['case_id'],
                                       str(data_dir), str(val_crop), None, plans['all_classes'])
            shutil.copy2(row['label'], task_dir / 'gt_segmentations' / (row['case_id'] + '.nii.gz'))
    from .geometry import GeometryTrace
    index_cases = {}
    audit_cases = {r['case_id']: r for r in audit['cases']}
    for row in train + val:
        case = row['case_id']; npz = data_dir / (case + '.npz'); properties = data_dir / (case + '.pkl')
        with properties.open('rb') as stream:
            props = pickle.load(stream)
        with np.load(npz, allow_pickle=False) as archive:
            prepared_data = archive['data']
            require(prepared_data.ndim == 4 and prepared_data.shape[0] == 2 and np.isfinite(prepared_data).all(), 'invalid normalized CT/GT array: ' + case)
            require(np.isin(prepared_data[-1], [-1, 0, 1]).all() and (prepared_data[-1] == 1).any(), 'primary GT vanished/invalid after fixed preprocessing: ' + case)
            shape = prepared_data.shape[1:]
        geometry = GeometryTrace.from_unetr_properties(props, plans['transpose_forward'], shape)
        index_cases[case] = dict(row, image_sha256=audit_cases[case]['image_sha256'],
                                label_sha256=audit_cases[case]['label_sha256'], data_file=str(npz), properties_file=str(properties),
                                data_sha256=digest(npz), properties_sha256=digest(properties),
                                geometry=geometry.to_dict())
    index = {'schema_version': 1, 'task_dir': str(task_dir), 'plans_path': str(plans_path),
             'plans_sha256': digest(plans_path), 'manifest_sha256': object_hash(rows),
             'split': source_split(rows), 'split_sha256': object_hash(source_split(rows)),
             'stage': stage, 'data_dir': str(data_dir), 'cases': index_cases,
             'fit_cases': [r['case_id'] for r in train], 'fit_split': 'train',
             'upstream_commit': 'dcba1c6e8179b77e2ec72b5f4daced8926259f01',
             'original_planner_patch': original_patch, 'research_patch': [32, 192, 192],
             'geometry_adapter': 'unetr_crop_transpose_resize_voxel_centres_v1'}
    write_json(output / 'index.json', index)
    print('Prepared source-only plans and fixed-plans validation:', output / 'index.json')
    return index


def load_prepared(root, verify_data=True):
    root = Path(root).resolve(); index = read_json(root / 'index.json')
    require(index['fit_split'] == 'train' and set(index['fit_cases']) == set(index['split']['train']), 'source plans provenance invalid')
    require(index['plans_sha256'] == digest(index['plans_path']), 'plans modified after preparation')
    require(index['split_sha256'] == object_hash(index['split']), 'source split hash mismatch')
    expected = set(index['split']['train']) | set(index['split']['val'])
    require(set(index['cases']) == expected, 'prepared cases differ from source split')
    if verify_data:
        for case, row in index['cases'].items():
            require(digest(row['image']) == row['image_sha256'], 'raw CT changed: ' + case)
            require(digest(row['label']) == row['label_sha256'], 'raw GT changed: ' + case)
            require(digest(row['data_file']) == row['data_sha256'], 'prepared data changed: ' + case)
            require(digest(row['properties_file']) == row['properties_sha256'], 'prepared properties changed: ' + case)
    return index
