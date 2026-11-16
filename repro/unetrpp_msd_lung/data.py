"""Read-only raw/preprocessed audits and isolated fallback preprocessing."""
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from common import PLANS, TASK, check_cases, fixed_split, require, sha256, write_json


def read_image(path, mask=False):
    image = sitk.ReadImage(str(path))
    require(image.GetDimension() == 3 and image.GetNumberOfComponentsPerPixel() == 1, 'expected scalar 3D volume: ' + str(path))
    arr = sitk.GetArrayFromImage(image)
    require(np.isfinite(arr).all(), 'nonfinite voxels: ' + str(path))
    require(np.isfinite(image.GetSpacing()).all() and min(image.GetSpacing()) > 0, 'invalid spacing: ' + str(path))
    direction = np.array(image.GetDirection()).reshape(3, 3)
    require(np.allclose(direction.T @ direction, np.eye(3), atol=1e-5), 'nonorthonormal direction: ' + str(path))
    if mask:
        require(np.isin(arr, [0, 1]).all(), 'mask must contain only labels 0,1: ' + str(path))
    return image, arr


def same_geometry(a, b, context):
    require(a.GetSize() == b.GetSize(), context + ': size mismatch')
    for key in ('Spacing', 'Origin', 'Direction'):
        require(np.allclose(getattr(a, 'Get' + key)(), getattr(b, 'Get' + key)(), rtol=0, atol=1e-5), context + ': ' + key + ' mismatch')


def nifti_index(folder, modality=False):
    folder = Path(folder)
    require(folder.is_dir(), 'missing folder: ' + str(folder))
    result = {}
    for path in sorted(folder.glob('*.nii.gz')):
        if path.name.startswith('.'):
            continue
        case = path.name[:-7]
        if modality and case.endswith('_0000'):
            case = case[:-5]
        require(case not in result, 'duplicate case: ' + case)
        result[case] = path
    return result


def raw_audit(root):
    root = Path(root)
    split = fixed_split()
    cases = split['train'] + split['val']
    images, labels = nifti_index(root / 'imagesTr', True), nifti_index(root / 'labelsTr')
    check_cases(images, cases, 'imagesTr'); check_cases(labels, cases, 'labelsTr')
    blind = nifti_index(root / 'imagesTs', True)
    require(not set(blind) & set(cases), 'imagesTs overlaps labeled cases')
    rows = []
    for case in cases:
        im, arr = read_image(images[case])
        gt, mask = read_image(labels[case], mask=True)
        same_geometry(im, gt, case)
        require(mask.any(), case + ': empty ground truth')
        rows.append({'case': case, 'size_xyz': im.GetSize(), 'spacing_xyz_mm': im.GetSpacing(),
                     'foreground_voxels': int(mask.sum()), 'image_sha256': sha256(images[case]),
                     'label_sha256': sha256(labels[case])})
    return {'root': str(root.resolve()), 'labeled_count': len(rows), 'cases': rows,
            'blind_imagesTs_count': len(blind), 'blind_imagesTs_used': False}


def load_plans(root):
    path = Path(root) / TASK / PLANS
    require(path.is_file(), 'missing plans: ' + str(path) + '; --preprocessed must be the PARENT of Task006_Lung')
    with path.open('rb') as stream:
        plans = pickle.load(stream)
    require(plans['num_modalities'] == 1 and plans['num_classes'] == 1, 'expected CT-only binary plans')
    stage = list(plans['plans_per_stage'])[-1]  # exactly get_default_configuration(3d_fullres)
    # initialize() overwrites stage 0 only; do not silently change a different fullres stage.
    effective_patch = [32, 192, 192] if stage == 0 else list(plans['plans_per_stage'][stage]['patch_size'])
    require(effective_patch == [32, 192, 192], 'fullres plans patch incompatible with lung network: ' + str(effective_patch))
    return path, plans, stage


def pp_audit(root, raw=None):
    path, plans, stage = load_plans(root)
    task = Path(root) / TASK
    folder = task / (plans['data_identifier'] + '_stage' + str(stage))
    split = fixed_split(); cases = split['train'] + split['val']
    check_cases([p.stem for p in folder.glob('*.npz') if 'segFromPrevStage' not in p.stem], cases, 'preprocessed npz')
    labels = nifti_index(task / 'gt_segmentations')
    check_cases(labels, cases, 'gt_segmentations')
    raw_labels = nifti_index(Path(raw) / 'labelsTr') if raw else None
    rows = []
    for case in cases:
        with np.load(folder / (case + '.npz'), allow_pickle=False) as npz:
            data = npz['data']
            require(data.ndim == 4 and data.shape[0] == 2 and np.isfinite(data).all(), case + ': invalid preprocessed CT/seg array')
            require(np.isin(data[-1], [-1, 0, 1]).all() and (data[-1] == 1).any(), case + ': bad/empty preprocessed segmentation')
        prop_path = folder / (case + '.pkl')
        with prop_path.open('rb') as stream:
            props = pickle.load(stream)
        source_name = Path(props['list_of_data_files'][0]).name
        require(source_name == case + '_0000.nii.gz', case + ': properties source filename differs')
        for key in ('original_size_of_raw_data', 'original_spacing', 'crop_bbox', 'itk_spacing', 'itk_origin', 'itk_direction', 'size_after_cropping'):
            require(key in props, case + ': properties missing ' + key)
        gt, arr = read_image(labels[case], True)
        require(arr.any(), case + ': empty preprocessed GT')
        if raw_labels:
            original, original_arr = read_image(raw_labels[case], True)
            same_geometry(gt, original, case + ' preprocessed/raw GT')
            require(np.array_equal(arr, original_arr), case + ': GT differs from original public label')
        rows.append({'case': case, 'data_sha256': sha256(folder / (case + '.npz')), 'properties_sha256': sha256(prop_path),
                     'gt_sha256': sha256(labels[case])})
    return {'root': str(Path(root).resolve()), 'plans_path': str(path), 'plans_sha256': sha256(path),
            'plans': plans, 'stage': stage, 'cases': rows,
            'batch_size_from_plans': plans['plans_per_stage'][stage]['batch_size'],
            'trainer_effective_patch': [32, 192, 192]}


def stage_raw(raw, destination):
    """Copy 63 labeled pairs only; preserve official imagesTs in the source folder."""
    raw = Path(raw).resolve(); destination = Path(destination).resolve()
    require(raw != destination and raw not in destination.parents, 'derived folder must be outside original data')
    require(not destination.exists(), 'derived raw task already exists: ' + str(destination))
    images = nifti_index(raw / 'imagesTr', True); labels = nifti_index(raw / 'labelsTr')
    split = fixed_split(); cases = split['train'] + split['val']
    for sub in ('imagesTr', 'labelsTr', 'imagesTs'):
        (destination / sub).mkdir(parents=True)
    for case in cases:
        shutil.copy2(images[case], destination / 'imagesTr' / (case + '_0000.nii.gz'))
        shutil.copy2(labels[case], destination / 'labelsTr' / (case + '.nii.gz'))
    meta = {'name': 'Lung', 'description': 'MSD Task06_Lung labeled public cases', 'tensorImageSize': '3D',
            'modality': {'0': 'CT'}, 'labels': {'0': 'background', '1': 'tumour'},
            'numTraining': 63, 'numTest': 0, 'test': [],
            'training': [{'image': './imagesTr/' + c + '.nii.gz', 'label': './labelsTr/' + c + '.nii.gz'} for c in cases]}
    write_json(destination / 'dataset.json', meta)


def adapt_fallback_plans(root, work, allow):
    """Optional declared fallback difference; original author's package is never edited."""
    path = Path(root) / TASK / PLANS
    with path.open('rb') as stream:
        plans = pickle.load(stream)
    stage = list(plans['plans_per_stage'])[-1]
    before = sha256(path)
    shutil.copy2(path, Path(work) / 'planner_generated_plans.pkl')
    original_patch = list(plans['plans_per_stage'][stage]['patch_size'])
    changed = stage != 0 and original_patch != [32, 192, 192]
    if changed:
        require(allow, 'fallback fullres stage patch is incompatible; generated plans preserved. Explicit --adapt-fullres-patch is required (see README).')
        plans['plans_per_stage'][stage]['patch_size'] = np.array([32, 192, 192])
        with path.open('wb') as stream:
            pickle.dump(plans, stream)
    return {'changed': changed, 'stage': stage, 'planner_patch': original_patch,
            'effective_lung_patch': [32, 192, 192], 'original_plans_sha256': before,
            'actual_plans_sha256': sha256(path),
            'effect': 'patch metadata for fixed architecture only; spacing/normalization and generated batch size retained; not certified equivalent to author package'}
