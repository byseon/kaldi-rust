"""Exercise the pipeline used to verify random dictionary pronunciations."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class LanguageValidation(unittest.TestCase):
    def test_compose_sample_remove_epsilons_and_sort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bins = Path(sys.executable).absolute().parent
            def run(command, *args, data=None, binary_dir=bins):
                return subprocess.check_output([binary_dir/command, *args], input=data, cwd=root)

            source = b"0 1 0 0 0.5\n1 2 12 8 0.25\n2 3 13 9\n3\n"
            words = b"0 1 8 8\n1 2 9 9\n2\n"
            run("fstcompile", "-", "lex.fst", data=source)
            run("fstcompile", "-", "words.fst", data=words)
            graph = run("fstcompose", "lex.fst", "words.fst")
            graph = run("fstproject", data=graph)
            epsilon_free = run("fstrmepsilon", data=graph)
            self.assertIn(b"0.75", run("fstprint", data=epsilon_free))
            sample = run("fstrandgen", "--seed=7", data=graph)
            path = run("fstprint", data=run("fsttopsort", data=run("fstrmepsilon", data=sample)))
            self.assertEqual([int(row.split()[2]) for row in path.splitlines() if len(row.split()) >= 4],
                             [12, 13])

            def info(text):
                return dict(line.rsplit(None, 1) for line in text.decode().splitlines())
            rust = info(run("fstinfo", data=graph))
            self.assertEqual(rust["# of arcs"], "3")
            self.assertEqual(rust["cyclic"], "n")
            self.assertEqual(rust["input label sorted"], "y")
            if os.environ.get("KALDI_RUST_NATIVE_BIN"):
                native = info(run("fstinfo", data=graph, binary_dir=Path(os.environ["KALDI_RUST_NATIVE_BIN"])))
                for key, value in rust.items():
                    self.assertEqual(value, native[key], key)
