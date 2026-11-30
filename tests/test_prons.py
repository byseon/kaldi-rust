from io import BytesIO
import unittest

from kaldi_rust import _native
from kaldi_rust.pronunciation_cli import decode_path, encode_path
from test_init_mono import TOPO


class PronunciationTest(unittest.TestCase):
    def test_binary_lattice_and_word_boundaries(self):
        data = encode_path([(13, [2]), (17, [4, 3])], (1.0, 2.0))
        self.assertEqual(decode_path(BytesIO(data)), ([(13, [2]), (17, [4, 3])], (1.0, 2.0), []))
        mdl, _ = _native.initialize_mono(TOPO, 1)
        model = _native.TransitionModel(mdl)
        self.assertEqual(model.word_lengths([2, 1, 4, 3], [13], {1: "nonword", 3: "singleton"}, 0),
                         [(0, 2), (13, 2)])
