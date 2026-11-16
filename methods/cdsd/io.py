"""Research manifests and hashes. Patient information stays in experiment directories."""
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

UPSTREAM_COMMIT = 'dcba1c6e8179b77e2ec72b5f4daced8926259f01'
PLANS_NAME = 'unetr_pp_Plansv2.1_plans_3D.pkl'
TASK = 'Task501_Lung1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), default=json_default).encode()).hexdigest()


def json_default(obj):
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False, default=json_default) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def load_manifest(path, require_source=True):
    """CSV columns or JSON {'cases': [...]}: case_id,patient_id,split,image,label."""
    path = Path(path).resolve()
    if path.suffix.lower() == '.csv':
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
    else:
        document = read_json(path)
        rows = document['cases'] if isinstance(document, dict) else document
    require(rows, 'manifest is empty')
    seen_cases, seen_images, patients = set(), set(), {}
    result = []
    for original in rows:
        row = dict(original)
        for key in ('case_id', 'patient_id', 'split', 'image'):
            require(row.get(key), 'manifest row missing ' + key)
        case = row['case_id']; patient = row['patient_id']; split = row['split']
        require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', case) is not None, 'unsafe case_id: ' + case)
        require(case not in seen_cases, 'duplicate case_id: ' + case)
        require(split in ('train', 'val', 'test', 'target'), 'unknown split: ' + split)
        require(patient not in patients or patients[patient] == split, 'patient leakage across splits: ' + patient)
        patients[patient] = split; seen_cases.add(case)
        require(split == 'target' or row.get('label'), 'source case requires label: ' + case)
        for key in ('image', 'label'):
            if row.get(key):
                candidate = Path(row[key]).expanduser()
                row[key] = str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())
        require(row['image'] not in seen_images, 'image reused under different case IDs')
        seen_images.add(row['image']); result.append(row)
    if require_source:
        require(any(r['split'] == 'train' for r in result), 'source manifest needs train cases')
        require(any(r['split'] == 'val' for r in result), 'source manifest needs val cases')
    return result


def source_split(rows):
    return {split: sorted(r['case_id'] for r in rows if r['split'] == split) for split in ('train', 'val')}


def check_upstream(path):
    path = Path(path).resolve()
    head = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    require(head == UPSTREAM_COMMIT, 'upstream commit mismatch')
    require(not subprocess.check_output(['git', '-C', str(path), 'diff', 'HEAD', '--'], text=True), 'upstream tracked modifications detected')
    return path


def audit_manifest(rows):
    import numpy as np
    import SimpleITK as sitk
    records = []; decoded_hashes = {}
    for row in rows:
        image = sitk.ReadImage(row['image'])
        require(image.GetDimension() == 3 and image.GetNumberOfComponentsPerPixel() == 1, row['case_id'] + ': CT must be scalar 3D')
        array = sitk.GetArrayFromImage(image)
        require(np.isfinite(array).all(), row['case_id'] + ': nonfinite CT')
        direction = np.asarray(image.GetDirection()).reshape(3, 3)
        require(np.allclose(direction.T @ direction, np.eye(3), atol=1e-5), 'nonorthonormal direction')
        content = hashlib.sha256(array.tobytes()).hexdigest()
        require(content not in decoded_hashes, 'duplicate decoded CT: ' + row['case_id'] + '/' + decoded_hashes.get(content, ''))
        decoded_hashes[content] = row['case_id']
        record = dict(row, image_sha256=digest(row['image']), decoded_ct_sha256=content,
                      shape_zyx=array.shape, spacing_xyz=image.GetSpacing())
        if row.get('label'):
            gt = sitk.ReadImage(row['label']); mask = sitk.GetArrayFromImage(gt)
            require(gt.GetSize() == image.GetSize(), row['case_id'] + ': label size mismatch')
            for field in ('Origin', 'Spacing', 'Direction'):
                require(np.allclose(getattr(gt, 'Get' + field)(), getattr(image, 'Get' + field)(), atol=1e-5, rtol=0), row['case_id'] + ': label ' + field + ' mismatch')
            require(np.isin(mask, [0, 1]).all() and mask.any(), row['case_id'] + ': primary GT must be nonempty binary')
            record.update(label_sha256=digest(row['label']), foreground_voxels=int(mask.sum()))
        records.append(record)
    return {'cases': records, 'split': source_split(rows), 'manifest_content_sha256': object_hash(rows)}
