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

    def test_word_intervals_and_silence_ctm(self):
        import os
        from pathlib import Path
        import subprocess
        import sys
        data = encode_path([(0, [7, 8]), (13, [1, 2, 3]), (17, [])], (0., 0.))
        self.assertEqual(_native.KaldiLattice.read(bytes(data)).word_intervals(),
                         [(0, 0, 2), (13, 2, 3), (17, 5, 0)])
        bins = [Path(sys.executable).absolute().parent]
        if os.environ.get("KALDI_RUST_NATIVE_BIN"):
            bins.append(Path(os.environ["KALDI_RUST_NATIVE_BIN"]))
        for folder in bins:
            for shift, expected in [(".01", "u 1 0.000 0.020 0\nu 1 0.020 0.030 13\nu 1 0.050 0.000 17\n"),
                                    (".025", "u 1 0.00 0.05 0\nu 1 0.05 0.08 13\nu 1 0.12 0.00 17\n")]:
                out = subprocess.check_output([folder/"nbest-to-ctm", "--print-silence=true",
                                               f"--frame-shift={shift}", "ark:-", "-"], input=b"u "+data)
                self.assertEqual(out.decode(), expected)
