"""Launch one frozen Lung1 stage with the local adaptive runner. See README.md."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

from fit_head import SOURCE_SHA, digest, fit, restore_head
from region_correction import inference


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def adapter_from(path):
    spec = importlib.util.spec_from_file_location("lung1_site_adapter", str(path))
    if spec is None or spec.loader is None:
        raise ValueError("Expected a local Python adapter")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _check_split(train_ids, val_ids):
    train = [str(key) for key in train_ids]
    val = [str(key) for key in val_ids]
    if (len(train) != 332 or len(val) != 88 or len(set(train + val)) != 420
            or any(not key or Path(key).name != key or key in (".", "..")
                   for key in train + val)):
        raise ValueError("Require 332/88 distinct, safe case keys")
    data = json.dumps([sorted(train), sorted(val)], ensure_ascii=True).encode()
    return hashlib.sha256(data).hexdigest()


def run(stage, source, root, adapter_path):
    if stage not in ("smoke", "train", "bypass", "plain", "projected"):
        raise ValueError("Unknown stage")
    training = stage in ("smoke", "train")
    weight_hash = sha256(source)
    if weight_hash != SOURCE_SHA:
        raise ValueError("Wrong source checkpoint")
    out = root / ("training" if stage == "train" else stage)
    if out.exists():
        raise FileExistsError("Stage already exists. Inspect before resuming: " + str(out))
    work = root / "runtime" / stage
    work.mkdir(parents=True, exist_ok=False)
    adapter = adapter_from(adapter_path)
    adapter_hash = sha256(adapter_path)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    net, gen, train, val = adapter.build(source, training, work)
    net.eval().requires_grad_(False)
    net.do_ds = False
    train, val = list(train), list(val)
    split = _check_split(train, val)
    if training:
        if stage == "train":
            smoke = json.loads((root / "smoke" / "stage.json").read_text())
            if (smoke["stage"] != "smoke" or smoke["updates"] != 2
                    or smoke["split"] != split or smoke["source"] != weight_hash
                    or smoke["adapter"] != adapter_hash or smoke["model"] != digest(net)):
                raise ValueError("Smoke check differs from formal setup")
        status = fit(net, gen, train, val, out, weight_hash, smoke=stage == "smoke")
        record = dict(model=status["frozen_model_digest"], updates=status["updates"],
                      head_file=sha256(out / "head_final.pth"))
    else:
        if gen is not None:
            raise ValueError("Evaluation must not instantiate a training stream")
        trained = root / "training"
        record_train = json.loads((trained / "stage.json").read_text())
        head_file = trained / "head_final.pth"
        if (record_train["stage"] != "train" or record_train["split"] != split
                or record_train["source"] != weight_hash
                or record_train["head_file"] != sha256(head_file)):
            raise ValueError("Training endpoint or split changed")
        device = next(net.parameters()).device
        head, info = restore_head(head_file, device)
        model_hash = digest(net)
        if info["frozen_model_digest"] != model_hash or record_train["model"] != model_hash:
            raise ValueError("Strict reload mismatch")
        selected = val[:1] if stage == "bypass" else val
        pred = out / "predictions"
        pred.mkdir(parents=True, exist_ok=False)
        for case in selected:
            dst = pred / (str(case) + ".nii.gz")
            with inference(net, head, stage):
                adapter.predict(net, case, dst)
            if not dst.is_file() or dst.stat().st_size == 0:
                raise ValueError("Native prediction was not written")
        if (digest(net) != model_hash or digest(head) != info["head_digest"]
                or len(list(pred.glob("*.nii.gz"))) != len(selected)):
            raise ValueError("Weights changed or prediction count mismatch")
        record = dict(model=model_hash, cases=len(selected), head_file=record_train["head_file"])
    record.update(stage=stage, source=weight_hash, adapter=adapter_hash, split=split)
    (out / "stage.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "train", "bypass", "plain", "projected"])
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.stage, args.source.resolve(), args.out.resolve(), args.adapter.resolve())
