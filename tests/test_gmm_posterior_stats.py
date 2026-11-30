import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import _native
from test_align_cli import fm, model


class GmmPosteriorStatsTests(unittest.TestCase):
    def test_native_readable_weighted_and_signed_accumulators(self):
        rust = Path(sys.executable).parent
        native = os.environ.get("KALDI_RUST_NATIVE_BIN")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"model").write_bytes(model())
            (root/"feat").write_bytes(b"utt \0B" + fm([[2], [4]]))
            (root/"post").write_text("utt [ 1 0.25 2 0.75 ] [ 1 0.5 ]\n")
            (root/"signed").write_text("utt [ 1 0.25 2 -0.75 ] [ 1 -0.5 ]\n")

            def run(folder, command, *args):
                proc = subprocess.run([Path(folder)/command, *args], cwd=root, capture_output=True)
                self.assertEqual(proc.returncode, 0, proc.stderr.decode())
            run(rust, "gmm-acc-stats", "model", "ark:feat", "ark:post", "all")
            all_stats = _native.GmmAccumulators.read((root/"all").read_bytes())
            self.assertEqual(all_stats.transition_counts, [0., .75, .75])
            self.assertEqual(all_stats.pdf_stats[0].first_moments, [[4.]])
            run(rust, "gmm-acc-stats2", "model", "ark:feat", "ark:signed", "num", "den")
            for file, expected in [("num", [0., .25, 0.]), ("den", [0., .5, .75])]:
                stats = _native.GmmAccumulators.read((root/file).read_bytes())
                self.assertEqual(stats.transition_counts, expected)
            if native:
                for flags in ("mvwt", "w", "mt", "v"):
                    for mode in ("true", "false"):
                        args = [f"--binary={mode}", "--update-flags=" + flags, "model", "ark:feat", "ark:post"]
                        run(rust, "gmm-acc-stats", *args, "out")
                        run(native, "gmm-acc-stats", *args, "reference")
                        for name in ("out", "reference"):
                            run(native, "gmm-sum-accs", "--binary=false", name + ".text", name)
                        def tokens(path):
                            for word in path.read_text().split():
                                try:
                                    yield round(float(word), 4)
                                except ValueError:
                                    yield word
                        self.assertEqual(list(tokens(root/"out.text")), list(tokens(root/"reference.text")))
