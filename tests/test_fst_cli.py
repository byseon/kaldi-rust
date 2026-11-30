import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import _native


def vector(states):
    header = (struct.pack("<ii", 2125659606, 6) + b"vector" + struct.pack("<i", 8) + b"standard"
              + struct.pack("<iiQqqq", 2, 0, 3, 0 if states else -1, len(states), 0))
    body = bytearray()
    for final, arcs in states:
        body.extend(struct.pack("<fq", final, len(arcs)))
        for arc in arcs:
            body.extend(struct.pack("<iifi", *arc))
    return header + body


def states(data):
    offset = 66
    result = []
    while offset < len(data):
        final, count = struct.unpack_from("<fq", data, offset)
        offset += 12
        arcs = [struct.unpack_from("<iifi", data, i)
                for i in range(offset, offset + 16 * count, 16)]
        result.append((final, arcs))
        offset += 16 * count
    return result


def cli(name, *args, stdin=None):
    return subprocess.run(
        [sys.executable, "-c", f"from kaldi_rust.fst_cli import {name}; raise SystemExit({name}())",
         *map(str, args)], input=stdin, capture_output=True, timeout=60,
    )


class FstToolsTest(unittest.TestCase):
    def test_loop_states_and_arc_order_via_files_and_stdin(self):
        # Non-epsilon output, an epsilon-output nonfinal state, and a weighted final.
        original = [(math.inf, [(0, 8, 1.5, 1), (12, 0, 0., 2)]),
                    (math.inf, [(9, 0, 0., 2)]), (2.25, [])]
        data = vector(original)
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            inputs, outputs = base / "i", base / "o"
            inputs.write_text("99\n77\n")
            outputs.write_text("50 32\n")
            via_stream = cli("fstaddselfloops", inputs, outputs, stdin=data)
            self.assertEqual(via_stream.returncode, 0, via_stream.stderr)
            expected = [
                (final, arcs + ([(99, 50, 0., i), (77, 32, 0., i)] if i in (0, 2) else []))
                for i, (final, arcs) in enumerate(original)
            ]
            self.assertEqual(states(via_stream.stdout), expected)
            source, dest = base / "src", base / "dest"
            source.write_bytes(data)
            via_file = cli("fstaddselfloops", inputs, outputs, source, dest)
            self.assertEqual(via_file.returncode, 0, via_file.stderr)
            self.assertEqual(via_stream.stdout, dest.read_bytes())

    def test_empty_lists_and_validation(self):
        data = vector([(0, [(7, 2, 0, 0)])])
        self.assertEqual(_native.fst_add_self_loops(data, [], []), data)
        for inputs, outputs in (([1, 2], [3]), ([0], [1]), ([1], [-1]), ([3, 3], [5, 6]),
                                ([8, 9], [5, 5]), ([7], [4]), ([4], [2])):
            with self.subTest(inputs=inputs, outputs=outputs), self.assertRaises(ValueError):
                _native.fst_add_self_loops(data, inputs, outputs)
        for malformed in (b"", data[2:], data[:-1]):
            with self.assertRaises(ValueError):
                _native.fst_add_self_loops(malformed, [1], [3])

    def test_log_and_tropical_stochasticity(self):
        graph = vector([(math.log(2), [(1, 1, math.log(2), 1)]), (0., [])])
        status = cli("fstisstochastic", stdin=graph)
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertTrue(all(abs(float(x)) < 1e-6 for x in status.stdout.split()))
        tropical = cli("fstisstochastic", "--test-in-log=false", stdin=graph)
        self.assertEqual(tropical.returncode, 1)
        self.assertEqual(tropical.stdout, b"0 0.693147\n")
        self.assertEqual(cli("fstisstochastic", "--test-in-log=false", "--delta=0.7",
                             stdin=graph).returncode, 0)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires native OpenFst and Kaldi tools")
    def test_native_sparse_symbol_tables_and_const_stochasticity(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "syms").write_text("<eps> 0\na 8\nb 23\n#i 31\n#o 32\n")
            (base / "i").write_text("31")
            (base / "o").write_text("32")
            compile_run = subprocess.run(
                [native / "fstcompile", "--isymbols=syms", "--osymbols=syms",
                 "--keep_isymbols=true", "--keep_osymbols=true"], input=b"0 1 a b\n1\n",
                capture_output=True, cwd=base, check=True)
            data = compile_run.stdout
            ours = _native.fst_add_self_loops(data, [31], [32])
            ref = subprocess.run([native / "fstaddselfloops", "i", "o"], cwd=base,
                                 input=data, capture_output=True, check=True).stdout
            (base / "ours").write_bytes(ours)
            (base / "ref").write_bytes(ref)
            subprocess.run([native / "fstequal", "ours", "ref"], cwd=base, check=True)
            subprocess.run([native / "fstprint", "--save_isymbols=saved",
                            "ours", "out.txt"], cwd=base, check=True)
            self.assertEqual((base / "saved").read_text().split(), (base / "syms").read_text().split())

            # Compile both vector and constant graphs with numeric labels.
            for kind in ("vector", "const"):
                data = subprocess.run([native / "fstcompile", f"--fst_type={kind}"],
                                      input=b"0 1 5 6 1.5\n0 2 3 4 2.0\n1\n2\n",
                                      capture_output=True, check=True).stdout
                for opt in ("true", "false"):
                    ref = subprocess.run([native / "fstisstochastic", f"--test-in-log={opt}"],
                                         input=data, capture_output=True)
                    ours = cli("fstisstochastic", f"--test-in-log={opt}", stdin=data)
                    self.assertEqual((ours.stdout, ours.returncode), (ref.stdout, ref.returncode),
                                     (ours.stderr, ref.stderr))

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires native tools and the prepared mini-LibriSpeech recipe")
    def test_full_recipe_lexicon(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        recipe = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        lang = recipe / "data/lang_nosp"
        silence = (recipe / "data/local/dict_nosp/optional_silence.txt").read_text().strip()
        sil_disambig = (lang / "phones/disambig.txt").read_text().split()[-1]
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            with (base / "lex.txt").open("wb") as text:
                subprocess.run([sys.executable, recipe / "utils/lang/make_lexicon_fst.py",
                                "--sil-prob=0.5", f"--sil-phone={silence}",
                                f"--sil-disambig={sil_disambig}",
                                recipe / "data/local/lang_tmp_nosp/lexiconp_disambig.txt"],
                               stdout=text, check=True)
            subprocess.run([native / "fstcompile", f"--isymbols={lang}/phones.txt",
                            f"--osymbols={lang}/words.txt", "lex.txt", "lex.fst"], cwd=base, check=True)
            result = cli("fstaddselfloops", lang / "phones/wdisambig_phones.int",
                         lang / "phones/wdisambig_words.int", base / "lex.fst", base / "rust.fst")
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([native / "fstarcsort", "--sort_type=olabel", "rust.fst", "sorted.fst"],
                           cwd=base, check=True)
            subprocess.run([native / "fstequal", "sorted.fst", lang / "L_disambig.fst"],
                           cwd=base, check=True)
