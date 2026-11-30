import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


# Adapted from Kaldi src/lm/test_data/input.arpa and arpa-lm-compiler-test.cc.
MODEL = rb"""
\data\
ngram 1=4
ngram 2=2
ngram 3=2

\1-grams:
-5.234679 a -3.3
-3.456783 b
0 <s> -2.5
-4.333333 </s>

\2-grams:
-1.45678 a b -3.23
-1.30490 <s> a -4.2

\3-grams:
-0.34958 <s> a b
-0.23940 a b </s>

\end\
"""
SYMBOLS = "<eps> 0\na 3\nb 4\n<s> 10\n</s> 11\n#0 42\n"


def invoke(*args, data=MODEL):
    return subprocess.run(
        [sys.executable, "-c", "from kaldi_rust.arpa_cli import arpa2fst; arpa2fst()",
         *map(str, args)], input=data, capture_output=True, timeout=30)


def load_graph(data):
    flags, _, start, count, _ = struct.unpack_from("<iQqqq", data, 30)
    assert not flags & 3, "read graphs with external symbol tables"
    offset = 66
    rows = []
    for _ in range(count):
        final, n = struct.unpack_from("<fq", data, offset)
        offset += 12
        arcs = list(struct.iter_unpack("<iifi", data[offset:offset + 16*n]))
        offset += 16*n
        rows.append((final, arcs))
    return start, rows


def score(graph, sentence, backoff=42):
    start, rows = graph
    costs = {start: 0.0}

    def closure(initial):
        costs = initial.copy()
        pending = list(initial)
        while pending:
            st = pending.pop()
            for label, output, weight, dest in rows[st][1]:
                if output == 0 and label in (backoff, 0):
                    price = costs[st] + weight
                    if price < costs.get(dest, math.inf):
                        costs[dest] = price
                        pending.append(dest)
        return costs

    for word in sentence:
        updated = {}
        for st, base in closure(costs).items():
            for label, output, weight, dest in rows[st][1]:
                if label == output == word:
                    updated[dest] = min(updated.get(dest, math.inf), base + weight)
        costs = updated
    return min((cost + rows[st][0] for st, cost in closure(costs).items()), default=math.inf)


class ArpaTest(unittest.TestCase):
    def test_pipeline_input_checks_exit_status(self):
        import shlex
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "input words.arpa"
            model.write_bytes(MODEL)
            args = ["--disambig-symbol=#0", "--write-symbol-table=" + str(Path(tmp) / "words")]
            direct = invoke(*args, model)
            piped = invoke(*args, f"cat {shlex.quote(str(model))} |")
            self.assertEqual(direct.returncode, 0, direct.stderr)
            self.assertEqual(piped.returncode, 0, piped.stderr)
            self.assertEqual(direct.stdout, piped.stdout)
            failed = invoke(*args, f"cat {shlex.quote(str(model))}; exit 3 |")
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(failed.stdout)

    def test_word_costs_and_explicit_sentence_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            symbols = Path(folder) / "words"
            symbols.write_text(SYMBOLS)
            for keep_boundaries in (True, False):
                options = [] if keep_boundaries else ["--disambig-symbol=#0"]
                run = invoke(f"--read-symbol-table={symbols}", *options, "-")
                self.assertEqual(run.returncode, 0, run.stderr)
                graph = load_graph(run.stdout)
                for words, native_expected in (([3, 4], 4.36082), ([4, 4, 4, 3], 59.2649)):
                    sentence = [10, *words, 11] if keep_boundaries else words
                    self.assertAlmostEqual(score(graph, sentence), native_expected, delta=0.0002)
                unknown = [10, 99, 11] if keep_boundaries else [99]
                self.assertEqual(score(graph, unknown), math.inf)

    def test_generated_symbols_oov_pruning_and_invalid_arpa(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            result = invoke("--disambig-symbol=#0", f"--write-symbol-table={path/'words'}", "-")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((path / "words").read_text().split(), "<eps> 0 #0 1 <s> 2 </s> 3 a 4 b 5".split())
            (path / "limited").write_text(SYMBOLS.replace("b 4\n", ""))
            result = invoke("--disambig-symbol=#0", f"--read-symbol-table={path/'limited'}", "-")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"absent from symbol table", result.stderr)
            self.assertEqual(score(load_graph(result.stdout), [4]), math.inf)
            for broken in (MODEL.replace(b"0 <s>", b"0 x"), MODEL.replace(b"-5.234679 a", b"x a"),
                           MODEL.replace(b"-3.456783 b", b"-3.456783 <eps>"), MODEL[:-8]):
                with self.subTest(broken=broken):
                    self.assertNotEqual(invoke("-", data=broken).returncode, 0)
            embedded = invoke("-")
            self.assertEqual(embedded.returncode, 0, embedded.stderr)
            self.assertEqual(struct.unpack_from("<i", embedded.stdout, 30)[0] & 3, 3)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires reference arpa2fst")
    def test_native_probabilities_for_pruned_and_invalid_histories(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]) / "arpa2fst"
        source = MODEL.replace(b"ngram 2=2", b"ngram 2=4").replace(b"ngram 3=2", b"ngram 3=3")
        source = source.replace(b"\\2-grams:\n", b"\\2-grams:\n-0.3 a <s>\n-0.2 missing b\n")
        source = source.replace(b"\\3-grams:\n", b"\\3-grams:\n-0.2 b a b\n")
        with tempfile.TemporaryDirectory() as folder:
            words = Path(folder) / "words"
            words.write_text(SYMBOLS)
            opts = [f"--read-symbol-table={words}", "--disambig-symbol=#0", "-"]
            other = subprocess.run([native, *opts], input=source, capture_output=True, check=True)
            run = invoke(*opts, data=source)
            self.assertEqual(run.returncode, 0, run.stderr)
            ours, theirs = load_graph(run.stdout), load_graph(other.stdout)
            for s in ([], [3], [4], [3, 4], [4, 3, 3], [4, 4, 4, 3], [99]):
                self.assertAlmostEqual(score(ours, s), score(theirs, s), delta=1e-5)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires the prepared mini-LibriSpeech recipe and native fstequal")
    def test_complete_recipe_language_models(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "grammar.fst"
            for size in ("tgsmall", "tgmed"):
                lm = s5 / f"data/local/lm/lm_{size}.arpa.gz"
                reference = s5 / f"data/lang_nosp_test_{size}"
                command = [sys.executable, "-c", "from kaldi_rust.arpa_cli import arpa2fst; arpa2fst()",
                           "--disambig-symbol=#0", f"--read-symbol-table={reference}/words.txt",
                           "-", output]
                with subprocess.Popen(["gzip", "-dc", lm], stdout=subprocess.PIPE) as src:
                    subprocess.run(command, stdin=src.stdout, check=True, timeout=180)
                    self.assertEqual(src.wait(timeout=10), 0)
                native_model = reference / "G.fst"
                subprocess.run([native / "fstequal", output, native_model], check=True)
                # The fixed-size symbol-free OpenFst header includes cached property
                # bits and an optional arc count. Compare all state and arc bytes.
                def payload_hash(file):
                    digest = hashlib.sha256()
                    with file.open("rb") as stream:
                        stream.seek(66)
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(chunk)
                    return digest.digest()

                self.assertEqual(payload_hash(output), payload_hash(native_model))
