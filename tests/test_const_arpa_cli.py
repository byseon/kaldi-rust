import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


# Deliberately unsorted within each order. Word 6 has no unigram and word 7
# serves as UNK. 2-grams include both inline leaves and allocated histories.
MODEL = rb"""
\data\
ngram 1=5
ngram 2=5
ngram 3=3

\1-grams:
-0.8 7 -1.0
-2.3 2
-0.0 1 -0.2
-0.7 5 -0.03
-0.9 4 -0.15

\2-grams:
-1.2 5 4
-0.04 1 4 -0.09
-0.3 4 5 -0.07
-0.5 4 2
-0.9 7 5 -0.3

\3-grams:
-0.6 4 5 2
-0.01 1 4 5
-0.7 1 4 7

\end\
"""
OPTIONS = ("--bos-symbol=1", "--eos-symbol=2", "--unk-symbol=7")


def compile_arpa(source="-", dest="-", data=MODEL):
    return subprocess.run([sys.executable, "-c",
                           "from kaldi_rust.const_arpa_cli import arpa_to_const_arpa; arpa_to_const_arpa()",
                           *OPTIONS, str(source), str(dest)], input=data, capture_output=True, timeout=15)


class ConstArpaTest(unittest.TestCase):
    def test_unigram_layout(self):
        arpa = b"\\data\\\nngram 1=2\n\\1-grams:\n-1 2\n0 1\n\\end\\\n"
        run = compile_arpa(data=arpa)
        self.assertEqual(run.returncode, 0, run.stderr)
        expected = (
            b"\0B<ConstArpaLm> <LmInfo> " + b"".join(struct.pack("<Bi", 4, x) for x in (1, 2, 7, 1))
            + b"</LmInfo> <LmStates> " + struct.pack("<Bq", 8, 6)
            + struct.pack("<ffiffi", 0.0, 0.0, 0, -math.log(10), 0.0, 0)
            + b"</LmStates> <LmUnigram> " + struct.pack("<Bi3q", 4, 3, 0, 1, 4)
            + b"</LmUnigram> <LmOverflow> " + struct.pack("<Bi", 4, 0)
            + b"</LmOverflow> </ConstArpaLm> "
        )
        self.assertEqual(run.stdout, expected)

    def test_shell_rxfilename_and_invalid_histories(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source, dest = base / "words.arpa", base / "G.carpa"
            source.write_bytes(MODEL)
            ref = compile_arpa(source)
            self.assertEqual(ref.returncode, 0, ref.stderr)
            import shlex
            via_pipe = compile_arpa(f"cat {shlex.quote(str(source))} |", dest)
            self.assertEqual(via_pipe.returncode, 0, via_pipe.stderr)
            self.assertEqual(dest.read_bytes(), ref.stdout)
            for broken in (MODEL.replace(b"-0.01 1 4 5", b"-0.01 1 7 5"),
                           MODEL.replace(b"-0.8 7 -1.0", b"-0.8 1 -1.0"),
                           MODEL.replace(b"-0.8 7 -1.0", b"-0.8 no-word-id -1.0")):
                self.assertNotEqual(compile_arpa(dest=dest, data=broken).returncode, 0)
                self.assertEqual(dest.read_bytes(), ref.stdout)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires Kaldi const-ARPA tools")
    def test_native_binary_identity_and_lattice_rescoring(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            expected = subprocess.run([native / "arpa-to-const-arpa", *OPTIONS, "-", "native.carpa"],
                                      cwd=work, input=MODEL, capture_output=True, check=True)
            self.assertFalse(expected.stdout)
            run = compile_arpa(dest=work / "rust.carpa")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual((work / "native.carpa").read_bytes(), (work / "rust.carpa").read_bytes())
            # First utterance uses two explicit trigrams, the second backs off,
            # including an OOV that the native reader maps to configured UNK.
            (work / "lats").write_text("seen \n0 1 4\n1 2 5\n2\n\n"
                                       "unseen \n0 1 6\n1 2 4\n2 3 7\n3\n\n")
            out = []
            for filename in ("native.carpa", "rust.carpa"):
                run = subprocess.run([native / "lattice-lmrescore-const-arpa", "ark:lats",
                                      filename, "ark,t:-"], cwd=work, capture_output=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(b"unseen", run.stdout)
                self.assertIn(b"seen", run.stdout)
                out.append(run.stdout)
            self.assertEqual(*out)

    @unittest.skipUnless(all(os.environ.get(name) for name in (
        "KALDI_RUST_NATIVE_BIN", "KALDI_RUST_MINI_LIBRISPEECH", "KALDI_RUST_FULL_CONST_ARPA",
        "KALDI_RUST_LATTICE_ARCHIVE",
    )), "requires the two full recipe models and a decoded LibriSpeech lattice archive")
    def test_full_recipe_const_arpa_and_real_lattices(self):
        import gzip
        import hashlib
        import shutil

        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        recipe = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        models = (recipe / "data/lang_nosp_test_tglarge/G.carpa",
                  Path(os.environ["KALDI_RUST_FULL_CONST_ARPA"]).resolve())

        def digest(file):
            h = hashlib.sha256()
            with file.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
            return h.hexdigest()

        self.assertEqual(digest(models[0]), digest(models[1]))
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            with gzip.open(os.environ["KALDI_RUST_LATTICE_ARCHIVE"], "rb") as archive:
                with (work / "input.ark").open("wb") as dest:
                    shutil.copyfileobj(archive, dest)

            def run(command, *args, bins=native):
                proc = subprocess.run([bins / command, *args], cwd=work, capture_output=True, timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stderr)

            run("lattice-copy", "ark:input.ark", "ark,scp:indexed.ark,indexed.scp")
            keys = (work / "indexed.scp").read_text().splitlines()[:5]
            self.assertEqual(len(keys), 5)
            (work / "five.scp").write_text("\n".join(keys) + "\n")
            for i, model in enumerate(models):
                run("lattice-lmrescore-const-arpa", "scp:five.scp", model, f"ark:rescored{i}.ark")
                run("lattice-best-path", f"ark:rescored{i}.ark", f"ark,t:best{i}.txt")
            self.assertEqual(digest(work / "rescored0.ark"), digest(work / "rescored1.ark"))
            self.assertEqual((work / "best0.txt").read_text(), (work / "best1.txt").read_text())
            # Score with the installed Rust implementation; FST state numbering
            # can differ, so compare decoded word and transition sequences.
            wheel = Path(sys.executable).absolute().parent
            run("lattice-lmrescore-const-arpa", "scp:five.scp", models[1], "ark:rust.ark", bins=wheel)
            for scale in (0.05, 0.1, 1.0):
                for source, binary in (("rescored0", native), ("rust", wheel)):
                    run("lattice-best-path", f"--acoustic-scale={scale}", f"ark:{source}.ark",
                        f"ark,t:{source}.words", f"ark,t:{source}.transitions", bins=binary)
                for suffix in ("words", "transitions"):
                    def rows(source):
                        return [line.split() for line in (work/f"{source}.{suffix}").read_text().splitlines()]
                    self.assertEqual(rows("rescored0"), rows("rust"))
