"""Optional full-size synthetic smoke on the upstream Lung model or old pilot.

Set PYTHONPATH to the pinned upstream checkout. The pilot option also requires
the original pilot's runner on PYTHONPATH. No checkpoint or CT is read.
"""
import argparse
import hashlib
import io
import json
import platform
import torch
from region_correction import (RegionCorrection, as_logits, capture, inference,
                               new_optimizer, readout, train_step)


def fingerprint(module):
    digest = hashlib.sha256()
    for name, t in module.state_dict().items():
        digest.update(name.encode())
        digest.update(t.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", choices=["upstream", "pilot"], required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    options = dict(in_channels=1, out_channels=2, dims=[32, 64, 128, 256], do_ds=True)
    if args.network == "upstream":
        from unetr_pp.network_architecture.lung.unetr_pp_lung import UNETR_PP
        net = UNETR_PP(**options)
    else:
        from medical_variant import MedicalUNETRPP
        net = MedicalUNETRPP(medical_variant="a2ms_coupled", **options)
        with torch.no_grad():
            # Exercise non-identity writes without importing any patient weights.
            net.correction.gate.bias.fill_(0.1)
    net.eval().requires_grad_(False)
    net.do_ds = False
    base_hash = fingerprint(net)
    head = RegionCorrection().train()
    original_head = fingerprint(head)
    opt = new_optimizer(head)
    x = torch.randn(1, 1, 32, 192, 192)
    y = torch.zeros_like(x)
    y[..., 9:20, 72:99, 80:114] = 1
    losses = train_step(net, head, opt, x, [y])
    assert not any(p.grad is not None for p in net.parameters())
    assert original_head != fingerprint(head)
    checkpoint = io.BytesIO()
    torch.save(head.state_dict(), checkpoint)
    loaded = RegionCorrection().eval()
    checkpoint.seek(0)
    loaded.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    assert fingerprint(loaded) == fingerprint(head)
    result = dict(network=args.network, python=platform.python_version(),
                  torch=torch.__version__, device="cpu", synthetic=True,
                  full_input=list(x.shape), losses=losses, strict_head_reload=True,
                  head_parameters=sum(p.numel() for p in head.parameters()))
    with torch.no_grad():
        tap = capture(net, x)
        result["tap_shapes"] = {k: list(t.shape) for k, t in zip(tap._fields, tap)}
        scores = loaded(tap)
        for mode in ("plain", "projected"):
            expected = as_logits(readout(scores, mode))
            with inference(net, loaded, mode):
                actual = net(x)
            assert bool(torch.isfinite(actual).all())
            err = (actual - expected).abs().max().item()
            result[mode + "_max_abs_logit_error"] = err
            assert err < 1e-5
        with inference(net, loaded, "bypass"):
            orig = net(x)
        result["bypass_max_abs_logit_error"] = (orig - tap.logits).abs().max().item()
        assert torch.equal(orig, tap.logits)
    assert all(len(m._forward_hooks) == 0 for m in net.modules())
    assert base_hash == fingerprint(net)
    result.update(base_state_unchanged=True, hooks_removed=True, passed=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
