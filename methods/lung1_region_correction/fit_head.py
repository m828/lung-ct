"""Frozen-A training loop. The server adapter supplies A and the original loader."""
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from region_correction import RegionCorrection, new_optimizer, train_step

SOURCE_SHA = "02d6d95be2e4331963cd9398e46b9233fa92028d12adcd517f527dcbd0165ba0"


def digest(net):
    sha = hashlib.sha256()
    for key, value in net.state_dict().items():
        sha.update(key.encode("utf8"))
        sha.update(value.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def _keys(batch, allowed):
    if "keys" not in batch:
        raise ValueError("Require original batch keys for split enforcement")
    ids = [str(x) for x in batch["keys"]]
    if len(ids) != 2 or not set(ids).issubset(allowed):
        raise ValueError("Unknown patient key or batch size")
    return ids


def _batch(batch, device):
    target = batch["target"]
    if isinstance(target, (tuple, list)):
        target = target[0]
    x, y = [torch.as_tensor(a, device=device, dtype=torch.float32)
            for a in (batch["data"], target)]
    if x.shape != (2, 1, 32, 192, 192) or y.shape != x.shape:
        raise ValueError("Expected original full-resolution CT and GT batch")
    if not bool(torch.isfinite(x).all()):
        raise FloatingPointError("Nonfinite CT")
    return x, y


def _save(path, state):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, str(tmp))
    os.replace(str(tmp), str(path))


def fit(net, tr_gen, train_ids, val_ids, directory, source_sha, smoke=False):
    """Fresh start. Use a separate disposable process, loader and directory for smoke.

    source_sha must be computed on the file used for strict loading, by the adapter.
    IDs must use exactly the loader key convention. A must already be on one device.
    Seed all loader workers in the adapter before calling this function.
    """
    if source_sha != SOURCE_SHA:
        raise ValueError("Unexpected source checkpoint")
    allowed = set(map(str, train_ids))
    heldout = set(map(str, val_ids))
    if len(allowed) != 332 or len(heldout) != 88 or allowed & heldout:
        raise ValueError("Require original disjoint split")
    dst = Path(directory)
    dst.mkdir(parents=True, exist_ok=False)
    net.eval().requires_grad_(False)
    net.do_ds = False
    for p in net.parameters():
        p.grad = None
        if p.dtype != torch.float32:
            raise ValueError("Use the real FP32 A model")
    before = digest(net)
    device = next(net.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        head = RegionCorrection().to(device).train()
    initial_head = digest(head)
    optimizer = new_optimizer(head)
    params = sum(p.numel() for p in head.parameters())
    if params != 1363:
        raise RuntimeError("Unexpected parameter count")
    epochs, batches = (1, 2) if smoke else (25, 250)
    n = 0
    observed = set()
    stream = hashlib.sha256()
    with (dst / "progress.jsonl").open("x", encoding="utf8") as f:
        for epoch in range(1, epochs + 1):
            sums = dict(regional=0.0, spatial=0.0, total=0.0)
            tic = time.monotonic()
            for _ in range(batches):
                batch = next(tr_gen)
                keys = _keys(batch, allowed)
                observed.update(keys)
                stream.update((json.dumps(keys) + "\n").encode())
                x, y = _batch(batch, device)
                vals = train_step(net, head, optimizer, x, y)
                n += 1
                for k in sums:
                    sums[k] += vals[k]
                if n == 1:
                    for part in (head.regional, head.offset):
                        if sum(float(p.grad.abs().sum()) for p in part.parameters()) == 0:
                            raise RuntimeError("Head received zero gradient")
                del batch, x, y
            if not all(bool(torch.isfinite(p).all()) for p in head.parameters()):
                raise FloatingPointError("Nonfinite head")
            record = dict(epoch=epoch, updates=n, observed=len(observed),
                          seconds=time.monotonic()-tic,
                          losses={k:v/batches for k, v in sums.items()})
            f.write(json.dumps(record, allow_nan=False)+"\n")
            f.flush()
            print(record, flush=True)
            if epoch < epochs:
                _save(dst / "latest.pth", dict(head=head.state_dict(),
                      optimizer=optimizer.state_dict(), updates=n, epoch=epoch,
                      source_sha=source_sha, model_digest=before))
    if digest(net) != before or any(p.grad is not None for p in net.parameters()):
        raise RuntimeError("Base A changed")
    if digest(head) == initial_head or n != epochs*batches:
        raise RuntimeError("Invalid update count or static head")
    info = dict(updates=n, epochs=epochs, seed=42, parameters=params, smoke=smoke,
                train_ids_seen=len(observed), stream_sha=stream.hexdigest(),
                source_sha=source_sha, frozen_model_digest=before,
                head_digest=digest(head), initial_head_digest=initial_head)
    _save(dst / "head_final.pth", dict(head=head.state_dict(), info=info))
    (dst / "run.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")
    return info


def restore_head(path, device):
    """Only load the locally written, trusted endpoint in a fresh process."""
    state = torch.load(str(path), map_location="cpu")
    info = state["info"]
    if (info["smoke"] or info["updates"] != 6250 or info["epochs"] != 25
            or info["source_sha"] != SOURCE_SHA or info["seed"] != 42):
        raise ValueError("Unexpected endpoint")
    model = RegionCorrection()
    model.load_state_dict(state["head"], strict=True)
    if digest(model) != info["head_digest"]:
        raise ValueError("Head fingerprint mismatch")
    return model.to(device).eval().requires_grad_(False), info
