"""Test harness with generated CT tensors and mock identities. No historical input."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import fit_head
from test_region_correction import Tiny


class DriverTest(unittest.TestCase):
    def test_input_checks(self):
        with self.assertRaises(ValueError):
            fit_head._keys({"keys":["0", "99"]}, {"0", "1"})
        with self.assertRaises(ValueError):
            fit_head._keys({}, set())
        x = torch.zeros(2, 1, 32, 192, 192)
        u, v = fit_head._batch({"data":x, "target":[x]}, "cpu")
        self.assertEqual(u.shape, v.shape)
        with self.assertRaises(ValueError):
            fit_head._batch({"data":x[:1], "target":[x]}, "cpu")

    def test_disposable_run(self):
        # Only the spatial dimensions and checkpoint identifier are mocked here.
        def tiny_batch(batch, device):
            return batch["data"].to(device), batch["target"][0].to(device)
        torch.manual_seed(42)
        net = Tiny()
        old = fit_head.digest(net)
        x = torch.randn(2, 1, 2, 12, 8)
        batch = {"keys":["0", "1"], "data":x, "target":[(x>0).float()]}
        with tempfile.TemporaryDirectory() as td, patch.object(
            fit_head, "_batch", tiny_batch), patch.object(fit_head, "SOURCE_SHA", "synthetic"):
            out = Path(td) / "smoke"
            info = fit_head.fit(net, iter([batch, batch]), range(332), range(332,420),
                                out, "synthetic", smoke=True)
            self.assertEqual(info["updates"], 2)
            self.assertEqual(info["train_ids_seen"], 2)
            self.assertEqual(fit_head.digest(net), old)
            self.assertNotEqual(info["initial_head_digest"], info["head_digest"])
            self.assertTrue((out / "head_final.pth").exists())
            with self.assertRaises(ValueError):
                fit_head.restore_head(out / "head_final.pth", "cpu")
            with self.assertRaises(ValueError):
                fit_head.fit(net, iter([]), range(332), range(331,419),
                             out.parent / "bad", "synthetic", smoke=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
