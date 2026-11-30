import gzip
import struct
from pathlib import Path
import tempfile
import unittest

from tools.run_mini_librispeech import best_score, verify_alignment


class RecipeResults(unittest.TestCase):
    def test_scoring_requires_complete_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "wer_details").mkdir()
            good = "%WER 25.00 [ 1 / 4, 0 ins, 0 del, 1 sub ]\nScored 2 sentences, 0 not present in hyp.\n"
            for i, bad in enumerate((good.replace("2 sentences","1 sentences"), good.replace(" / 4"," / 3"),
                                     good + "[PARTIAL]\n")):
                (root/f"wer_{i}").write_text(bad)
            with self.assertRaises(ValueError):
                best_score(root,4,2)
            (root/"wer_3").write_text(good)
            self.assertEqual(best_score(root,4,2)["word_errors"],1)

    def test_checks_alignment_frame_counts_keys_and_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "ali.1.gz"
            counts = {"a":"2", "b":"1"}
            for bad in ("a 1 2\n","a 2 3\na 9\n","a 1\nb 3\n","a 0 1\nb 1\n"):
                archive.write_bytes(gzip.compress(bad.encode()))
                with self.assertRaises(ValueError):
                    verify_alignment(root,counts)
            archive.write_bytes(gzip.compress(b"b 1\na 2 3\n"))
            self.assertEqual(verify_alignment(root,counts), {"utterances":2,"frames":3})
            pack = struct.Struct("<Bi")
            archive.write_bytes(gzip.compress(b"a \0B" + pack.pack(4,2) + pack.pack(4,9)*2
                                              + b"b \0B" + pack.pack(4,1)*2))
            self.assertEqual(verify_alignment(root,counts)["frames"],3)
