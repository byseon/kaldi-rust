import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from kaldi_rust import _native
from kaldi_rust.align_cli import _graphs, _VECTOR_TAG
from kaldi_rust.train_graph_cli import _compile


def fst_bytes(states):
    data = bytearray(_VECTOR_TAG + struct.pack("<iiQqqq", 2, 0, 3, 0, len(states), 0))
    for final, arcs in states:
        data.extend(struct.pack("<fq", final, len(arcs)))
        for arc in arcs:
            data.extend(struct.pack("<iifi", *arc))
    return bytes(data)


def read_graph(data):
    start, count = struct.unpack_from("<qq", data, len(_VECTOR_TAG) + 16)
    pos = len(_VECTOR_TAG) + 40
    states = []
    for _ in range(count):
        final, n = struct.unpack_from("<fq", data, pos)
        pos += 12
        arcs = list(struct.iter_unpack("<iifi", data[pos:pos + 16*n]))
        pos += 16*n
        states.append((final, arcs))
    return start, states


def check_transcript(test, data, words):
    start, states = read_graph(data)
    seen = {(start, 0)}
    queue = [(start, 0)]
    finals = 0
    while queue:
        state, pos = queue.pop()
        final, arcs = states[state]
        if math.isfinite(final):
            test.assertEqual(pos, len(words))
            finals += 1
        for _, word, _, dest in arcs:
            if word:
                test.assertTrue(pos < len(words) and words[pos] == word)
            item = (dest, pos + int(word != 0))
            if item not in seen:
                seen.add(item)
                queue.append(item)
    test.assertGreater(finals, 0)


def input_cost(data, labels):
    start, states = read_graph(data)
    queue = [(start, 0, 0.)]
    totals = []
    while queue:
        s, pos, cost = queue.pop()
        final, arcs = states[s]
        if pos == len(labels) and math.isfinite(final):
            totals.append(cost + final)
        for label, _, w, dst in arcs:
            if not label or (pos < len(labels) and label == labels[pos]):
                queue.append((dst, pos + int(label != 0), cost+w))
    return totals


class TrainGraphTest(unittest.TestCase):
    def test_tids_nonzero_scales_duplicate_pronunciation_and_oov(self):
        topo = """<Topology> <TopologyEntry> <ForPhones> 1 3 </ForPhones>
        <State> 0 <PdfClass> 0 <Transition> 0 0.6 <Transition> 1 0.4 </State>
        <State> 1 </State> </TopologyEntry> </Topology>"""
        model, tree = _native.initialize_mono(topo, 1)
        lex = fst_bytes([(0., [(1, 10, -math.log(.25), 0), (1, 10, -math.log(.75), 0),
                               (3, 20, 0., 0)])])
        compiler = _native._TrainingGraphCompiler(tree, model, lex, [], (.7, .3), False)
        graph = compiler.compile([10, 20])
        check_transcript(self, graph, [10, 20])
        labels = [2, 1, 1, 4, 3]
        (cost,) = input_cost(graph, labels)
        self.assertAlmostEqual(cost, -.3*(math.log(.4)*2 + math.log(.6)*3), places=3)
        self.assertFalse(input_cost(graph, labels[::-1]))
        unreordered = compiler.compile([10, 20], False)
        (reverse_cost,) = input_cost(unreordered, [1, 1, 2, 3, 4])
        self.assertEqual(cost, reverse_cost)
        self.assertIsNone(compiler.compile([11]))
        check_transcript(self, compiler.compile([]), [])
        with self.assertRaises(ValueError):
            _native._TrainingGraphCompiler(tree, model, lex, [1], (0., 0.), False)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires the original Mini LibriSpeech trained recipe")
    def test_native_mono_and_triphone_recipe_graphs(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        data = s5 / "data/train_500short"
        lang = s5 / "data/lang_nosp"
        vocab = dict(line.split() for line in (lang / "words.txt").read_text().splitlines())
        oov = (lang / "oov.int").read_text().strip()
        all_words = {}
        for line in (data / "text").read_text().splitlines():
            key, *symbols = line.split()
            all_words[key] = [int(vocab.get(w, oov)) for w in symbols]
        self.assertEqual(len(all_words), 500)
        samples = list(all_words)[:10]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            def run(command, *args):
                return subprocess.run([native / command, *args], cwd=root, capture_output=True,
                                      check=True)
            scp = data / "feats.scp"
            (root / "ten.scp").write_text("".join(line + "\n" for line in scp.read_text().splitlines()
                                                 if line.split()[0] in samples))
            run("apply-cmvn", f"--utt2spk=ark:{data}/utt2spk", f"scp:{data}/cmvn.scp",
                f"scp:{root}/ten.scp", "ark:cmvn")
            run("add-deltas", "ark:cmvn", "ark:feats")
            for model_name in ("mono", "tri1"):
                exp = s5 / "exp" / model_name
                keys = all_words if model_name == "mono" else samples
                words = root / "words"
                words.write_text("".join(k + " " + " ".join(map(str, all_words[k])) + "\n" for k in keys))
                inputs = [f"--read-disambig-syms={lang}/phones/disambig.int", str(exp / "tree"),
                          str(exp / "final.mdl"), str(lang / "L.fst"), f"ark:{words}"]
                self.assertEqual(_compile([*inputs, f"ark:{root}/rust.ark"]), 0)
                run("compile-train-graphs", *inputs, "ark:reference.ark")
                pairs = zip(_graphs(f"ark:{root}/reference.ark"), _graphs(f"ark:{root}/rust.ark"), strict=True)
                checked = 0
                subset = {name: (root / f"{name}.sample").open("wb") for name in ("rust", "reference")}
                try:
                    for (ref_key, ref_graph), (key, graph) in pairs:
                        self.assertEqual(key, ref_key)
                        check_transcript(self, graph, all_words[key])
                        (root / "reference.fst").write_bytes(ref_graph)
                        (root / "rust.fst").write_bytes(graph)
                        run("fstisomorphic", "reference.fst", "rust.fst")
                        if key in samples:
                            for name, item in (("rust", graph), ("reference", ref_graph)):
                                subset[name].write(key.encode() + b" " + item)
                        checked += 1
                finally:
                    for stream in subset.values():
                        stream.close()
                self.assertEqual(checked, len(keys))
                for name in ("rust", "reference"):
                    run("gmm-align-compiled", "--acoustic-scale=0.1", "--self-loop-scale=0.1",
                        "--beam=10", "--retry-beam=40", exp / "final.mdl", f"ark:{name}.sample",
                        "ark:feats", f"ark:{name}.ali", f"ark,t:{name}.scores")
                    if model_name == "mono":
                        run("align-equal-compiled", f"ark:{name}.sample", "ark:feats", f"ark:{name}.equal")
                for ext in (("ali", "scores", "equal") if model_name == "mono" else ("ali", "scores")):
                    self.assertEqual((root / f"rust.{ext}").read_bytes(),
                                     (root / f"reference.{ext}").read_bytes(), (model_name, ext))
