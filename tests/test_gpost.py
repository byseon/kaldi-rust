from io import BytesIO
import unittest

from kaldi_rust import _native
from kaldi_rust.gpost_cli import decode_gpost, encode_gpost
from test_align_cli import fm, model


class GpostTest(unittest.TestCase):
    def test_pdf_merging_pruning_and_io(self):
        acoustic = _native._AlignmentModel(model(), 0, 0)
        calc = _native.GpostComputer(0.0)
        feats = b"\0B" + fm([[0], [1], [2]])
        gpost = calc.compute(acoustic, feats, [[(1, 0.5), (2, 0.25)], [], [(2, 1)]])
        expected = [[(0, [0.75])], [], [(0, [1.0])]]
        self.assertEqual(gpost, expected)
        for text in (False, True):
            self.assertEqual(decode_gpost(BytesIO(encode_gpost(gpost, text))), expected)
        self.assertIsNone(calc.compute(acoustic, feats, [[]]))
