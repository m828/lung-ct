"""Identity, public split and audit helpers; importing this needs only stdlib."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

COMMIT = 'dcba1c6e8179b77e2ec72b5f4daced8926259f01'
SPLIT_SHA = '9b56f95179aa9b64dacf31f9d582546a6d7c266aff7b48b0bffe2e1cfaa44138'
TRAINER = 'unetr_pp/training/network_training/unetr_pp_trainer_lung.py'
TASK = 'Task006_Lung'
PLANS = 'unetr_pp_Plansv2.1_plans_3D.pkl'
MODEL_DIR = Path('unetr_pp/3d_fullres/Task006_Lung/unetr_pp_trainer_lung__unetr_pp_Plansv2.1/fold_0')
VAL = ['lung_058', 'lung_025', 'lung_046', 'lung_070', 'lung_001', 'lung_062',
       'lung_083', 'lung_081', 'lung_093', 'lung_044', 'lung_027', 'lung_048', 'lung_003']
HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def split_hash(split):
    return hashlib.sha256(json.dumps(split, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def check_split(split):
    require(set(split) == {'train', 'val'}, 'split must contain exactly train and val')
    for name, size in [('train', 50), ('val', 13)]:
        require(len(split[name]) == size and len(set(split[name])) == size, name + ': wrong count or duplicate cases')
    require(not set(split['train']) & set(split['val']), 'train/val overlap')
    require(split['val'] == VAL, 'validation order differs from author list')
    require(split_hash(split) == SPLIT_SHA, 'split SHA-256 mismatch')
    return split


def fixed_split():
    return check_split(json.loads((HERE / 'author_split.json').read_text()))


def split_method(upstream):
    tree = ast.parse((Path(upstream) / TRAINER).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'unetr_pp_trainer_lung')
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'do_split')


def extract_split(upstream):
    """Read the actual np.array assignments, without importing torch or executing source."""
    split = {}
    for node in ast.walk(split_method(upstream)):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    key = target.slice
                    if isinstance(key, ast.Index):  # Python 3.8 AST
                        key = key.value
                    if isinstance(key, ast.Constant) and key.value in ('train', 'val'):
                        if node.value.args and isinstance(node.value.args[0], ast.List):
                            require(key.value not in split, 'ambiguous split assignments')
                            split[key.value] = ast.literal_eval(node.value.args[0])
    return check_split(split)


def git(upstream, *args):
    return subprocess.check_output(['git', '-C', str(upstream), *args], text=True).strip()


def check_upstream(upstream):
    upstream = Path(upstream).resolve()
    require(git(upstream, 'rev-parse', 'HEAD') == COMMIT, 'upstream HEAD differs from pinned commit')
    require(not git(upstream, 'status', '--porcelain', '--untracked-files=no'), 'upstream tracked files must be clean')
    # Also compare tracked source against Git, so assume-unchanged flags cannot hide edits.
    for name in git(upstream, 'ls-files', '*.py', '*.sh', 'requirements.txt').splitlines():
        blob = subprocess.check_output(['git', '-C', str(upstream), 'show', 'HEAD:' + name])
        require((upstream / name).read_bytes() == blob, 'modified upstream file: ' + name)
    require(extract_split(upstream) == fixed_split(), 'source and checked-in split differ')
    return {'commit': COMMIT, 'split_sha256': SPLIT_SHA, 'trainer_sha256': sha256(upstream / TRAINER)}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False, default=json_default) + '\n')


def json_default(obj):
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError('cannot serialize ' + type(obj).__name__)


def check_cases(actual, expected, what):
    actual, expected = set(actual), set(expected)
    require(actual == expected, '{}: missing={} unexpected={}'.format(what, sorted(expected - actual), sorted(actual - expected)))
