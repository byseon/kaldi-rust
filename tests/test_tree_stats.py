import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import _native
from test_align_cli import fm, model


class TreeStatsTest(unittest.TestCase):
    def test_frame_counts_context_and_summation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model").write_bytes(model())
            (root / "feats").write_bytes(b"u \0B" + fm([[0], [1], [2], [3]]))
            (root / "ali").write_text("u 1 2 1 2\n")
            paths = [Path(sys.executable).parent]
            if os.environ.get("KALDI_RUST_NATIVE_BIN"):
                paths.append(Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve())
            for options in ([], ["--ci-phones=1"]):
                outputs = []
                for bins in paths:
                    subprocess.run([bins / "acc-tree-stats", *options, "model", "ark:feats", "ark:ali", "a"],
                                   cwd=root, check=True, capture_output=True)
                    subprocess.run([bins / "sum-tree-stats", "sum", "a", "a"],
                                   cwd=root, check=True, capture_output=True)
                    outputs.append(((root / "a").read_bytes(), (root / "sum").read_bytes()))
                self.assertEqual(outputs[0], outputs[-1])
                self.assertNotEqual(*outputs[0])
                self.assertTrue(outputs[0][0].startswith(b"\0BBTS "))
            (root / "ali").write_text("u 1 2\n")
            ret = subprocess.run([paths[0] / "acc-tree-stats", "model", "ark:feats", "ark:ali", "a"],
                                 cwd=root, capture_output=True)
            self.assertNotEqual(ret.returncode, 0)
            with self.assertRaises(ValueError):
                _native.TreeStats().merge_bytes(outputs[0][0][:-1])
