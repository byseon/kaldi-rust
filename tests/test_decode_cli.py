import math
import os
from pathlib import Path
import struct
import tempfile
import unittest

from test_align_cli import fm, integer, model


def decoding_graph(states, fst_type):
    arcs = [arc for _, outgoing in states for arc in outgoing]
    name = fst_type.encode()
    header = (bytes.fromhex("d6fdb27e") + struct.pack("<i", len(name)) + name
              + struct.pack("<i", 8) + b"standard" +
              struct.pack("<iiQqqq", 2, 0, 0, 0, len(states), len(arcs)))
    def encode(arcs):
        return b"".join(struct.pack("<iifi", *arc) for arc in arcs)
    if fst_type == "vector":
        return header + b"".join(struct.pack("<fq", cost, len(out)) + encode(out)
                                  for cost, out in states)
    offset = 0
    body = bytearray()
    for cost, out in states:
        body.extend(struct.pack("<fiiii", cost, offset, len(out),
                                sum(a[0] == 0 for a in out), sum(a[1] == 0 for a in out)))
        offset += len(out)
    return header + body + encode(arcs)


class DecodeCliTest(unittest.TestCase):
    def test_equal_cost_paths_follow_kaldi_hash_list_order(self):
        from kaldi_rust.decode_cli import _decode
        # State 1001 shares the first of Kaldi's initial 1000 hash buckets
        # with state 1. Both 1001 and 2 can finish with the same acoustic cost.
        states = [(math.inf, []) for _ in range(1003)]
        states[0] = (math.inf, [(1, 10, 0., 1), (1, 20, 0., 2), (1, 30, 0., 1001)])
        states[2] = states[1001] = (math.inf, [(1, 0, 0., 1002)])
        states[1002] = (0., [])
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "model").write_bytes(model())
            (d / "graph").write_bytes(decoding_graph(states, "vector"))
            (d / "features").write_bytes(b"u \0B" + fm([[0.], [0.]]))
            args = [str(d / "model"), str(d / "graph"), f"ark:{d}/features", f"ark,t:{d}/words"]
            _decode(args)
            self.assertEqual((d / "words").read_text().split(), ["u", "30"])
            # Moving 1001 to its own bucket gives state 2 the first equal path.
            states[0] = (math.inf, [(1, 10, 0., 1), (1, 20, 0., 2), (1, 30, 0., 3)])
            states[3] = states[1001]
            (d / "graph").write_bytes(decoding_graph(states, "vector"))
            _decode(args)
            self.assertEqual((d / "words").read_text().split(), ["u", "20"])

    def test_final_weights_and_output_labels_on_epsilon_arcs(self):
        from kaldi_rust.decode_cli import _decode
        # A one-frame path via label 11 is cheaper before final weights.
        states = [(math.inf, [(0, 7, 0, 1)]),
                  (math.inf, [(1, 11, 0, 2), (2, 12, 1, 3)]),
                  (3.0, []), (0.0, [])]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"m").write_bytes(model())
            (d/"f").write_bytes(b"u \0B" + fm([[0]]))
            for kind in ("vector", "const"):
                (d/"g").write_bytes(decoding_graph(states, kind))
                _decode([str(d/"m"), str(d/"g"), f"ark:{d}/f", f"ark,t:{d}/w", f"ark:{d}/a"])
                self.assertEqual((d/"w").read_text().split(), ["u","7","12"])
                self.assertEqual((d/"a").read_bytes(), b"u \0B"+integer(1)+integer(2))

    def test_partial_trace_requires_live_token_and_respects_flag(self):
        from kaldi_rust.decode_cli import _decode
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"m").write_bytes(model())
            (d/"g").write_bytes(decoding_graph([(math.inf, [(1, 9, 0, 0)])], "vector"))
            (d/"f").write_bytes(b"u \0B" + fm([[0], [0]]))
            args = [str(d/"m"), str(d/"g"), f"ark:{d}/f", f"ark,t:{d}/w"]
            _decode(args)
            self.assertEqual((d/"w").read_text().split(), ["u","9","9"])
            with self.assertRaisesRegex(ValueError, "no utterances"):
                _decode(["--allow-partial=false", *args])

    @unittest.skipUnless(os.environ.get("KALDI_RUST_MINI_LIBRISPEECH") and
                         os.environ.get("KALDI_RUST_NATIVE_BIN"),
                         "requires trained Mini LibriSpeech SAT model and native decoder")
    def test_real_hclg_words_and_transitions_match_native(self):
        import subprocess
        from kaldi_rust.decode_cli import _decode
        recipe = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        data = recipe / "data/dev_clean_2"
        tri = recipe / "exp/tri3b"
        graph = tri / "graph_tgsmall/HCLG.fst"
        if not graph.exists():
            self.skipTest("requires stage 8 HCLG")

        def run(name, *args):
            subprocess.run([native/name, *args], cwd=recipe, check=True, capture_output=True)

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            lines = (data/"feats.scp").read_text().splitlines()[:3]
            self.assertEqual(len(lines), 3)
            (work/"feats.scp").write_text("\n".join(lines)+"\n")
            run("apply-cmvn", f"--utt2spk=ark:{data}/utt2spk", f"scp:{data}/cmvn.scp",
                f"scp:{work}/feats.scp", f"ark:{work}/norm")
            run("splice-feats", "--left-context=3", "--right-context=3", f"ark:{work}/norm",
                f"ark:{work}/splice")
            run("transform-feats", tri/"final.mat", f"ark:{work}/splice", f"ark:{work}/features")
            args = ["--acoustic-scale=0.083333", "--max-active=2000", "--beam=10",
                    str(tri/"final.alimdl"), str(graph), f"ark:{work}/features"]
            run("gmm-decode-faster", *args, f"ark:{work}/native.words", f"ark:{work}/native.ali")
            _decode([*args, f"ark:{work}/rust.words", f"ark:{work}/rust.ali"])
            for kind in ("words", "ali"):
                reference = (work/f"native.{kind}").read_bytes()
                self.assertTrue(reference)
                self.assertEqual((work/f"rust.{kind}").read_bytes(), reference)
