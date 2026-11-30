import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import _native
from test_fst_cli import states, vector


class DecodingGraphTools(unittest.TestCase):
    def test_local_epsilon_and_label_removal(self):
        fst = vector([(math.inf, [(3, 0, 0.5, 1)]), (math.inf, [(0, 5, 1.5, 2)]), (2., [])])
        out = _native.fst_rm_eps_local(fst, False, True)
        self.assertEqual(states(out), [(math.inf, [(3, 5, 2., 1)]), (2., [])])
        self.assertEqual(states(_native.fst_remove_symbols(out, {5}, True, False, None))[0][1][0],
                         (3, 0, 2., 1))
        self.assertEqual(states(_native.fst_remove_symbols(out, {3}, False, False, 0.25))[0][1][0],
                         (3, 5, 2.25, 1))
        self.assertEqual(states(_native.fst_remove_symbols(out, {3}, False, True, None)), [])

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires native FST tools")
    def test_graph_tools_match_native(self):
        bins = Path(os.environ["KALDI_RUST_NATIVE_BIN"])
        rust = Path(sys.executable).parent
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = vector([(math.inf, [(2, 1, 1., 1), (3, 2, 0.5, 2)]),
                           (0.5, [(0, 4, 1., 2)]), (0.25, [(2, 0, 1., 0)])])
            (root/"left").write_bytes(data)
            (root/"right").write_bytes(vector([(1., [(1, 3, 0.5, 0), (2, 0, 1., 0), (4, 2, 0., 0)])]))
            for tool, flags, inputs in [
                    ("fsttablecompose", [], ["left","right"]),
                    ("fstminimizeencoded", [], ["left"]),
                    ("fstpushspecial", [], ["left"]),
                    ("fstrmepslocal", [], ["left"]),
                    ("fstrmepslocal", ["--use-log=true"], ["left"])]:
                with self.subTest(tool=tool,flags=flags):
                    for binary, dest in ((bins,"native"), (rust,"ours")):
                        subprocess.run([binary/tool,*flags,*inputs,dest],cwd=root,check=True,capture_output=True)
                    proc = subprocess.run([bins/"fstisomorphic","--delta=0.0001","native","ours"],
                                          cwd=root, capture_output=True)
                    self.assertEqual(proc.returncode,0,proc.stderr)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_MINI_LIBRISPEECH") and os.environ.get("KALDI_RUST_NATIVE_BIN"),
                         "requires native reference tree")
    def test_real_tree_info(self):
        tree = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]) / "exp/tri3b/tree"
        expected = subprocess.check_output([Path(os.environ["KALDI_RUST_NATIVE_BIN"])/"tree-info",tree],
                                           stderr=subprocess.DEVNULL)
        self.assertEqual(subprocess.check_output([Path(sys.executable).parent/"tree-info",tree]), expected)
