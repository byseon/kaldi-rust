import struct
import tempfile
import unittest
from pathlib import Path

from kaldi_rust._native import TransitionModel
from kaldi_rust.phone_cli import _convert, iter_alignments
from test_align_cli import model


class PhoneAlignmentTest(unittest.TestCase):
    def test_repeated_phones_and_reordered_self_loops(self):
        tm = TransitionModel(model())
        self.assertEqual(tm.phone_lengths([1, 1, 2, 1, 2]), [(1, 3), (1, 2)])
        self.assertEqual(tm.phone_lengths([2, 1, 1, 2, 1]), [(1, 3), (1, 2)])
        self.assertEqual(tm.phone_lengths([]), [])
        self.assertEqual(tm.pdf_ids([2, 1]), [0, 0])
        with self.assertRaises(ValueError):
            tm.phone_lengths([0])

    def test_binary_text_ctm_and_scp(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            acoustic = root / "acoustic"
            acoustic.write_bytes(model())
            ali = root / "ali"
            ali.write_text("speech 1 1 2 1 2\nempty \n")
            scp, out = root / "index", root / "phones"
            _convert(True, [str(acoustic), f"ark:{ali}", f"ark,scp:{out},{scp}"])
            self.assertEqual(list(iter_alignments(f"scp:{scp}")), [("speech", [1, 1]), ("empty", [])])
            _convert(True, ["--write-lengths=true", str(acoustic), f"ark:{ali}", f"ark,t:{out}"])
            self.assertEqual(out.read_text().splitlines()[0].split(), ["speech", "1", "3", ";", "1", "2"])
            _convert(True, ["--ctm-output", str(acoustic), f"ark:{ali}", str(out)])
            self.assertEqual(out.read_text().splitlines(), ["speech 1 0.000 0.030 1", "speech 1 0.030 0.020 1"])
            _convert(False, [str(acoustic), f"ark:{ali}", f"ark:{out}"])
            self.assertEqual(list(iter_alignments(f"ark:{out}")), [("speech", [0]*5), ("empty", [])])
            ali.write_bytes(b"speech \0B" + struct.pack("<Bi", 4, 1))
            with self.assertRaises(ValueError):
                list(iter_alignments(f"ark:{ali}"))
