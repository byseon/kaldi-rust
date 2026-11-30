import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from kaldi_rust import read_matrix


class RecipeCliTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_tool(self, name, *args, stdin=None):
        exe = Path(sys.executable).parent / name
        return subprocess.run([shutil.which(str(exe)) or name, *args], input=stdin,
                              capture_output=True, cwd=self.root)

    def test_score_recipe_pipe_and_missing_keys(self):
        (self.root / "text").write_text("a ONE TWO THREE\nb AB\nc\n")
        args = ("--text", "--mode=present", "ark:text", "ark,p:-")
        result = self.run_tool("compute-wer", *args, stdin=b"a TWO THREE ONE\nc\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.decode().splitlines(), [
            "%WER 66.67 [ 2 / 3, 1 ins, 1 del, 0 sub ] [PARTIAL]",
            "%SER 50.00 [ 1 / 2 ]", "Scored 2 sentences, 1 not present in hyp.",
        ])
        strict = self.run_tool("compute-wer", "ark:text", "ark:-", stdin=b"c\n")
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn(b"no hypothesis", strict.stderr)

    def test_mfcc_recipe_config_and_file_pipe(self):
        with wave.open(str(self.root / "sample.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(struct.pack("<640h", *range(640)))
        (self.root / "wav.scp").write_text("utt sample.wav\n")
        (self.root / "mfcc.conf").write_text("--use-energy=false # recipe option\n")
        result = self.run_tool("compute-mfcc-feats", "--config=mfcc.conf", "--dither=0",
                               "--verbose=2", "scp,p:wav.scp", "ark:-")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith(b"utt \0BFM "))
        filename = self.root / "out.mat"
        filename.write_bytes(result.stdout[4:])
        rows = read_matrix(filename)
        self.assertEqual((len(rows), len(rows[0])), (2, 13))
