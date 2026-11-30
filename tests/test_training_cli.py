import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import read_gmm_pdfs
from kaldi_rust import _native
from test_align_cli import fm, graph, integer, model


class TrainingCommands(unittest.TestCase):
    def test_two_feature_spaces_and_fractional_transitions(self):
        from kaldi_rust.posterior_cli import encode
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model").write_bytes(model())
            (root / "score").write_bytes(b"u \0B" + fm([[0], [1], [3]]))
            (root / "stats").write_bytes(b"u \0B" + fm([[8, 2], [0, 4], [-2, 1]]))
            (root / "post").write_bytes(b"u " + encode([[(1, 0.25), (2, 0.5)], [], [(2, 1)]]))
            args = ["model", "ark:score", "ark,s,cs:stats", "ark,s,o,cs:post"]
            bins = [Path(sys.executable).parent]
            if os.environ.get("KALDI_RUST_NATIVE_BIN"):
                bins.append(Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve())
            for folder in bins:
                with self.subTest(binary=str(folder)):
                    subprocess.run([folder / "gmm-acc-stats-twofeats", *args, "out"], cwd=root,
                                   check=True, capture_output=True)
                    stats = _native.GmmAccumulators.read((root / "out").read_bytes())
                    self.assertEqual(stats.transition_counts, [0, 0.25, 1.5])
                    pdf, = stats.pdf_stats
                    self.assertEqual(pdf.occupancy, [1.75])
                    self.assertEqual(pdf.first_moments, [[4, 2.5]])
                    self.assertEqual(pdf.second_moments, [[52, 4]])

    def test_initial_alignment_stats_and_update(self):
        def call(tool, *args):
            return subprocess.run([Path(sys.executable).parent/tool, *args], cwd=work,
                                  capture_output=True, text=True, check=True)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work/"model").write_bytes(model())
            (work/"graph").write_bytes(b"u " + graph())
            (work/"feats").write_bytes(b"u \0B" + fm([[0],[1],[2],[3]]))
            call("align-equal-compiled", "ark:graph", "ark:feats", "ark:ali")
            self.assertEqual((work/"ali").read_bytes(), b"u \0B" + integer(4)
                             + integer(1)*3 + integer(2))
            call("gmm-acc-stats-ali", "model", "ark:feats", "ark:ali", "acc")
            call("gmm-sum-accs", "sum", "acc", "acc")
            stats = _native.GmmAccumulators.read((work/"sum").read_bytes())
            self.assertEqual(stats.transition_counts, [0,6,2])
            self.assertEqual(stats.pdf_stats[0].first_moments, [[12]])
            self.assertEqual(stats.pdf_stats[0].second_moments, [[28]])
            call("gmm-est","--min-gaussian-occupancy=0","--write-occs=occs","model","sum","out")
            pdf, = read_gmm_pdfs(work/"out")
            self.assertAlmostEqual(pdf.means[0][0], 1.5, places=6)
            self.assertAlmostEqual(pdf.variances[0][0], 1.25, places=6)
            self.assertEqual((work/"occs").read_text().split(), ["[","8","]"])
            call("gmm-est","--min-gaussian-occupancy=0","--mix-up=2","--min-count=0",
                 "--perturb-factor=0","model","sum","out")
            self.assertEqual(read_gmm_pdfs(work/"out")[0].weights, [0.5,0.5])
            info = call("gmm-info","--print-args=false","out")
            self.assertIn("number of gaussians 2",info.stdout)
            if os.environ.get("KALDI_RUST_NATIVE_BIN"):
                native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
                subprocess.run([native/"gmm-est","--min-gaussian-occupancy=0","model","sum","native.mdl"],
                               cwd=work, check=True, capture_output=True)
                self.assertEqual(read_gmm_pdfs(work/"native.mdl")[0].means, pdf.means)
                subprocess.run([native/"gmm-acc-stats-ali","model","ark:feats","ark:ali","native.acc"],
                               cwd=work, check=True, capture_output=True)
                ref = _native.GmmAccumulators.read((work/"native.acc").read_bytes())
                self.assertEqual(ref.transition_counts, [0,3,1])
