"""Check stage boundaries without a server or private adaptive checkpoint."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import fit_head
import run_stage
from test_region_correction import Tiny


class StageTest(unittest.TestCase):
    def test_split(self):
        train, val = list(range(332)), list(range(332, 420))
        self.assertEqual(run_stage._check_split(train, val),
                         run_stage._check_split(reversed(train), reversed(val)))
        for bad in (train[:-1], train[:-1] + [332], train[:-1] + ['../bad']):
            with self.assertRaises(ValueError):
                run_stage._check_split(bad, val)

    def test_checks_before_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            wrong = root / "wrong"
            wrong.write_bytes(b'synthetic')
            with self.assertRaisesRegex(ValueError, 'Wrong source'):
                run_stage.run("smoke", wrong, root, root / "missing.py")
            self.assertFalse((root / "runtime").exists())

    def test_synthetic_smoke(self):
        def build(source, training, work):
            net = Tiny()
            x = torch.randn(2, 1, 2, 8, 8)
            batch = dict(keys=['0', '1'], data=x, target=(x > 0).float())
            return net, iter([batch, batch]), range(332), range(332, 420)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "mock"
            source.write_bytes(b'synthetic')
            sha = run_stage.sha256(source)
            adapter = root / "adapter.py"
            adapter.write_text("# mock local adapter")
            with patch.object(run_stage, "SOURCE_SHA", sha), \
                    patch.object(fit_head, "SOURCE_SHA", sha), \
                    patch.object(run_stage, "adapter_from") as get, \
                    patch.object(fit_head, "_batch", lambda b, d: (b['data'], b['target'])):
                get.return_value.build.side_effect = build
                run_stage.run("smoke", source, root, adapter)
                self.assertTrue((root / "smoke" / "stage.json").exists())
                with self.assertRaises(FileExistsError):
                    run_stage.run("smoke", source, root, adapter)
                adapter.write_text("# changed")
                with self.assertRaisesRegex(ValueError, 'Smoke check'):
                    run_stage.run("train", source, root, adapter)
                self.assertFalse((root / "training").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
