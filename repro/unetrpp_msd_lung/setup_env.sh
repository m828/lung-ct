#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo 'Usage: bash setup_env.sh UPSTREAM_DIR VENV_DIR' >&2
  exit 2
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
upstream_dir=$(realpath -m -- "$1")
venv_dir=$(realpath -m -- "$2")
commit=dcba1c6e8179b77e2ec72b5f4daced8926259f01
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 2; }
if [[ ! -e "$upstream_dir" ]]; then
  git clone https://github.com/Amshaker/unetr_plus_plus.git "$upstream_dir"
  git -C "$upstream_dir" checkout --detach "$commit"
fi
[[ $(git -C "$upstream_dir" rev-parse HEAD) == "$commit" ]] || { echo 'Wrong upstream commit; use a dedicated pinned checkout' >&2; exit 2; }
# uv may download a managed Python 3.8. No global environment is modified.
[[ ! -e "$venv_dir" ]] || { echo 'VENV_DIR must be a new directory' >&2; exit 2; }
uv venv --python 3.8 --seed "$venv_dir"
py="$venv_dir/bin/python"
"$py" "$script_dir/run.py" split --upstream "$upstream_dir"
uv pip install --python "$py" 'pip==24.0' 'setuptools==59.5.0' 'wheel==0.38.4'
uv pip install --python "$py" 'torch==1.11.0+cu113' 'torchvision==0.12.0+cu113' --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match
# These three upstream entries are stdlib/obsolete metapackages; scikit-learn stays pinned.
"$py" - "$upstream_dir" "$venv_dir" "$script_dir" <<'PY'
import pathlib, sys
src, dest, scripts = map(pathlib.Path, sys.argv[1:])
lines = (src / 'requirements.txt').read_text().splitlines()
locked = set((scripts / 'requirements-server-py38.txt').read_text().splitlines())
for item in lines:
    if item.split('==')[0] not in {'argparse', 'typing', 'sklearn'}:
        assert item.lower() in locked, 'lock differs from upstream: ' + item
(dest / 'upstream-requirements.txt').write_text('\n'.join(x for x in lines if x.split('==')[0] not in {'argparse', 'typing', 'sklearn'}) + '\n')
PY
uv pip install --python "$py" -r "$script_dir/requirements-server-py38.txt" --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match --build-constraint "$script_dir/constraints-build-py38.txt"
"$py" -m pip check
"$py" -c 'import torch, numpy, scipy, SimpleITK, medpy, monai, batchgenerators; print(torch.__version__, torch.version.cuda)'
"$py" -m pip freeze > "$venv_dir/installed-freeze.txt"
echo "Ready: $py (freeze: $venv_dir/installed-freeze.txt)"
