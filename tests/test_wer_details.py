"""Native Kaldi fixtures for the two detailed-scoring commands used by YesNo."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class DetailedScoringTests(unittest.TestCase):
    def test_alignment_and_paired_bootstrap_match_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("ref", "hyp", "hyp2")]
            for path, text in zip(paths, (
                "a aa bb cc\nb x y\nc a a b a\n",
                "a aa bb x x\nb y x\nc a b b a\n",
                "a aa bb cc\nb y\nc a b a a\n",
            )):
                path.write_text(text)
            ref, hyp, hyp2 = ["ark:" + str(p) for p in paths]
            binary = Path(sys.executable).parent
            result = subprocess.run([binary / "align-text", ref, hyp, "ark,t:-"],
                                    check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout,
                             "a aa aa ; bb bb ; <eps> x ; cc x \nb x y ; y x \nc a a ; a b ; b b ; a a \n")
            result = subprocess.run([binary / "compute-wer-bootci", ref, hyp, hyp2],
                                    check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout,
                             "Set1: %WER 58.41 95% Conf Interval [ 23.27, 93.55 ]\n"
                             "Set2: %WER 33.17 95% Conf Interval [ 5.66, 60.67 ]\n"
                             "Probability of Set2 improving Set1: 74.20\n")
