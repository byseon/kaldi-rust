import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from kaldi_rust import _native
from test_train_graph import fst_bytes, read_graph


class HmmGraphTest(unittest.TestCase):
    def test_context_flush_disambiguation_and_hmm_transition_labels(self):
        inf = math.inf
        graph = fst_bytes([(inf, [(1, 10, .5, 1)]),
                           (inf, [(8, 0, 0., 2)]),
                           (inf, [(2, 20, .75, 3)]), (.25, [])])
        fst, labels, dis = _native.fst_compose_context(graph, [8], 3, 1, False)
        self.assertEqual(labels, b"5 [ ]\n[ 0 ]\n[ -8 ]\n[ 0 1 2 ]\n[ 1 2 0 ]\n")
        self.assertEqual(dis, [1, 2])
        _, states = read_graph(fst)
        self.assertEqual([arcs for _, arcs in states],
                         [[(1, 10, .5, 1)], [(2, 0, 0., 2)], [(3, 20, .75, 3)],
                          [(4, 0, .25, 4)], []])
        self.assertEqual([i for i, (f, _) in enumerate(states) if math.isfinite(f)], [4])

        mono_fst, mono_labels, dis = _native.fst_compose_context(graph, [8], 1, 0, True)
        self.assertEqual(dis, [2])
        self.assertEqual(len(read_graph(mono_fst)[1]), 4)
        topo = """<Topology> <TopologyEntry> <ForPhones> 1 2 </ForPhones>
        <State> 0 <PdfClass> 0 <Transition> 0 0.75 <Transition> 1 0.25 </State>
        <State> 1 </State> </TopologyEntry> </Topology>"""
        model, tree = _native.initialize_mono(topo, 1)
        h, tids = _native.make_h_transducer(mono_labels, tree, model, 1., -1)
        self.assertEqual(tids, [5])
        self.assertEqual([(i, o) for i, o, _, _ in read_graph(h)[1][0][1]],
                         [(2, 1), (5, 2), (4, 3)])
        for reorder in (True, False):
            loops = _native.add_hmm_self_loops(h, model, tids, .5, reorder)
            added = [(label, w) for s, (_, arcs) in enumerate(read_graph(loops)[1])
                     for label, _, w, dst in arcs if dst == s and label]
            self.assertEqual(sorted(x[0] for x in added), [1, 3])
            for _, w in added:
                self.assertAlmostEqual(w, -.5 * math.log(.75))
            with self.assertRaisesRegex(ValueError, "already has"):
                _native.add_hmm_self_loops(loops, model, tids, 1., reorder)
        with self.assertRaisesRegex(ValueError, "unknown transition"):
            _native.add_hmm_self_loops(h, model, [], 1., True)

    def test_standalone_hclg_decodes_the_grammar_word(self):
        from kaldi_rust import build_hclg
        topo = """<Topology> <TopologyEntry> <ForPhones> 1 2 </ForPhones>
        <State> 0 <PdfClass> 0 <Transition> 0 0.75 <Transition> 1 0.25 </State>
        <State> 1 </State> </TopologyEntry> </Topology>"""
        model, tree = _native.initialize_mono(topo, 1)
        lexicon = fst_bytes([(0., [(1, 10, 0., 0), (2, 20, 0., 0)])])
        for word in (10, 20):
            grammar = fst_bytes([(math.inf, [(word, word, 0., 1)]), (0., [])])
            graph = build_hclg(lexicon, grammar, tree, model, [])
            self.assertIn(b"const", graph[:16])
            decoder = _native._GmmDecoder(model, graph)
            frames = _native._encode_feature_matrix([[0.]] * 3, False, False, 1)
            words, alignment, final = decoder.decode(frames, .1, 10., 1, 100, .5, False)
            self.assertTrue(final)
            self.assertEqual(words, [word])
            self.assertEqual(len(alignment), 3)

    def test_left_biphone_grammar_calls(self):
        labels = [11, 10, 1, 14, 2, 12]
        graph = fst_bytes([(math.inf, [(p, p, 0., i+1)]) for i, p in enumerate(labels)] + [(0., [])])
        _, info, dis = _native.fst_compose_context(graph, [], 2, 1, False, 10)
        self.assertEqual(info, b"6 [ ]\n[ -11 10 ]\n[ 0 1 ]\n[ -14 1 ]\n[ -13 2 ]\n[ -12 2 ]\n")
        self.assertFalse(dis)
        native = os.environ.get("KALDI_RUST_NATIVE_BIN")
        if native:
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "labels"
                reference = subprocess.run(
                    [Path(native)/"fstcomposecontext", "--context-size=2", "--central-position=1",
                     "--nonterm-phones-offset=10", "--binary=false", output], input=graph,
                    stdout=subprocess.PIPE, check=True).stdout
                fst, _, _ = _native.fst_compose_context(graph, [], 2, 1, False, 10)
                self.assertEqual(reference[66:], fst[66:])
                self.assertEqual(output.read_bytes(), info)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires the complete corpus tgsmall graph and native Kaldi")
    def test_full_tgsmall_context_and_tri3b_hmm_graph(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        lang = s5 / "data/lang_nosp_test_tgsmall"
        graph = lang / "tmp"
        am = s5 / "exp/tri3b"
        input_ids = list(map(int, (lang/"phones/disambig.int").read_bytes().split()))
        model = (am/"final.mdl").read_bytes()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            clg, labels, dis = _native.fst_compose_context((graph/"LG.fst").read_bytes(), input_ids, 3, 1, True)
            self.assertEqual(labels, (graph/"ilabels_3_1").read_bytes())
            self.assertEqual(dis, list(map(int, (graph/"disambig_ilabels_3_1.int").read_bytes().split())))
            self.assertEqual(struct.unpack_from("<q", clg, 50)[0], 2590415)
            (d/"CLG").write_bytes(clg)
            del clg
            subprocess.run([native/"fstarcsort", "--sort_type=ilabel", d/"CLG", d/"sorted"], check=True)
            with (d/"sorted").open("rb") as actual, (graph/"CLG_3_1.fst").open("rb") as expected:
                actual.seek(66)
                expected.seek(66)
                while chunk := expected.read(1 << 20):
                    self.assertEqual(chunk, actual.read(len(chunk)))
                self.assertFalse(actual.read(1))
            h, tids = _native.make_h_transducer(labels, (am/"tree").read_bytes(), model, 1., -1)
            subprocess.run([native/"make-h-transducer", f"--disambig-syms-out={d/'tids'}",
                            graph/"ilabels_3_1", am/"tree", am/"final.mdl", d/"H"], check=True)
            self.assertEqual(tids, list(map(int, (d/"tids").read_bytes().split())))
            self.assertEqual(h[66:], (d/"H").read_bytes()[66:])
            for reorder in (True, False):
                subprocess.run([native/"add-self-loops", f"--disambig-syms={d/'tids'}",
                                "--self-loop-scale=0.1", f"--reorder={str(reorder).lower()}",
                                am/"final.mdl", d/"H", d/"loops"], check=True)
                loops = _native.add_hmm_self_loops(h, model, tids, .1, reorder)
                self.assertEqual(loops[66:], (d/"loops").read_bytes()[66:])
