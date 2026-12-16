"""Exercise all driver steps on tiny synthetic tensors only, never on patient data."""
import contextlib
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import fit_head
from test_region_correction import Tiny
from region_correction import inference


def batches():
    g = torch.Generator().manual_seed(1337)
    for i in range(6250):
        x = torch.randn(2, 1, 2, 8, 8, generator=g)
        yield {"keys": [str(2*i % 332), str((2*i + 1) % 332)],
               "data": x, "target": [(x > 1.2).float()]}


def main():
    torch.manual_seed(42)
    net = Tiny()
    old = fit_head.digest(net)
    def batch(b, device):
        return b["data"].to(device), b["target"][0].to(device)
    with tempfile.TemporaryDirectory() as td, patch.object(fit_head, "_batch", batch), \
            patch.object(fit_head, "SOURCE_SHA", "synthetic_not_a_patient_model"):
        directory = Path(td) / "scratch"
        with contextlib.redirect_stdout(io.StringIO()):
            info = fit_head.fit(net, batches(), range(332), range(332, 420), directory,
                                fit_head.SOURCE_SHA)
        head, loaded = fit_head.restore_head(directory / "head_final.pth", "cpu")
        assert info == loaded and old == fit_head.digest(net)
        assert info["updates"] == 6250 and info["train_ids_seen"] == 332
        assert len((directory / "progress.jsonl").read_text().splitlines()) == 25
        x = next(batches())["data"]
        for mode in ("plain", "projected"):
            with inference(net, head, mode):
                assert torch.isfinite(net(x)).all()
        print(json.dumps({"synthetic": True, "mocked": ["tiny_network", "input_shape",
                          "generated_keys", "source_identifier"], "input": list(x.shape),
                          "python_torch": torch.__version__, "strict_reload": True,
                          "state_unchanged": True, "progress_lines": 25,
                          "updates": info["updates"], "passed": True}, indent=2))


if __name__ == "__main__":
    main()
