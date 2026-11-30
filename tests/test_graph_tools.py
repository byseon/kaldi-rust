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
    def test_cyclic_minimization_preserves_openfst_representatives(self):
        def acceptor(finals, outgoing):
            return [(0.0 if s in finals else math.inf,
                     [(label, label, 0.0, dest) for label, dest in arcs])
                    for s, arcs in enumerate(outgoing)]

        # States 4/6 and 8/9 have equivalent cyclic suffixes. OpenFst
        # keeps the first member of each refined partition when renumbering.
        graph = acceptor({1, 5}, [
            [(1, 1)], [(1, 4)], [(4, 1)], [(2, 9)],
            [(1, 10), (2, 9), (3, 8), (4, 5)], [(1, 6), (3, 7)],
            [(1, 10), (2, 9), (3, 9), (4, 5)], [(1, 10)],
            [(1, 8), (2, 2), (3, 3), (4, 8)],
            [(1, 9), (2, 2), (3, 3), (4, 9)], [(4, 5)],
        ])
        expected = acceptor({1, 4}, [
            [(1, 1)], [(1, 5)], [(4, 1)], [(2, 7)], [(1, 5), (3, 6)],
            [(1, 8), (4, 4), (2, 7), (3, 7)], [(1, 8)],
            [(1, 7), (4, 7), (2, 2), (3, 3)], [(4, 4)],
        ])
        self.assertEqual(states(_native.fst_minimize_encoded(vector(graph), 1 / 1024)), expected)

    def test_epsilon_removal_rounds_the_log_reweight_once(self):
        graph = vector([(math.inf, [(1, 0, 0., 1)]),
                        (math.inf, [(0, 2, -1.5, 2), (3, 4, -1.4, 2)]), (0., [])])
        expected = [(math.inf, [(1, 0, 0.7443965673446655, 1), (1, 2, -1.5, 2)]),
                    (math.inf, [(3, 4, -2.1443965435028076, 2)]), (0., [])]
        self.assertEqual(states(_native.fst_rm_eps_local(graph, False, True)), expected)

    def test_real_epsilon_and_final_weight_have_distinct_encoded_labels(self):
        # State 0's synthetic final arc is encountered before either arc of
        # state 1. Reusing its encoded label would move the real epsilon first.
        graph = [(0., [(1, 1, 0., 1)]), (math.inf, [(2, 2, 0., 0), (0, 0, 0., 0)])]
        self.assertEqual(states(_native.fst_minimize_encoded(vector(graph), 1 / 1024)), graph)

    def test_adjacent_quantized_weights_stay_distinct(self):
        for delta in (1 / 1024, 1 / 65536):
            with self.subTest(delta=delta):
                arcs = [(7, 8, i * delta, 0) for i in range(4096)]
                graph = [(0., arcs)]
                self.assertEqual(states(_native.fst_minimize_encoded(vector(graph), delta)), graph)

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
