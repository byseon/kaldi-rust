import io
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from kaldi_rust.posterior_cli import _convert, _read, _weight, encode, iter_posteriors
from test_align_cli import model


class PosteriorTest(unittest.TestCase):
    def test_round_trip_sparse_frames_and_reject_truncation(self):
        post = [[(1, 0.25), (3, 0.75)], [], [(0, -0.5)]]
        for text in (True, False):
            with self.subTest(text=text):
                self.assertEqual(_read(io.BytesIO(encode(post, text))), post)
        for bad in [b"\0B" + struct.pack("<Bi", 4, -1), encode(post)[:-1], b"[ 1 2", b"1 2\n"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _read(io.BytesIO(bad))

    def test_table_pipeline_empty_frames_and_index(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ali, ark, scp, mdl, out = [root / x for x in ("ali", "ark", "scp", "mdl", "out")]
            ali.write_text("u 1 2\nv \n")
            mdl.write_bytes(model())
            self.assertEqual(_convert([f"ark:{ali}", f"ark,scp:{ark},{scp}"]), 0)
            self.assertEqual(list(iter_posteriors(f"scp:{scp}")),
                             [("u", [[(1, 1)], [(2, 1)]]), ("v", [])])
            for distribute in ("true", "false"):
                for scale, expected in (("0", [[], []]), ("0.5", [[(1, 0.5)], [(2, 0.5)]])):
                    self.assertEqual(_weight([f"--distribute={distribute}", scale, "1", str(mdl),
                                              f"ark,s,o,cs:cat {ark} |", f"ark,t:{out}"]), 0)
                    self.assertEqual(list(iter_posteriors(f"ark:{out}")), [("u", expected), ("v", [])])
            ali.write_bytes(b"")
            self.assertEqual(_convert([f"ark:{ali}", f"ark:{ark}"]), 1)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and
                         os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"), "requires native recipe")
    def test_mixed_silence_and_speech_match_native(self):
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"])
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"])
        mdl = s5 / "exp/mono/final.mdl"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ali, raw, expected, source, actual = [root/x for x in ("ali", "raw", "ref", "in", "out")]
            ali.write_text("a 1 2 110\nb \n")
            args = [f"ark:{ali}", f"ark:{raw}"]
            _convert(args)
            subprocess.run([native/"ali-to-post", args[0], f"ark:{expected}"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self.assertEqual(raw.read_bytes(), expected.read_bytes())
            # On this model transitions 1 and 110 belong to different phones.
            post = [[(1, 0.25), (110, 0.75)], [], [(1, 0.0)]]
            source.write_bytes(b"utt " + encode(post))
            for flag in ("true", "false"):
                for factor in ("0", "0.37"):
                    args = [f"--distribute={flag}", factor, "1", str(mdl), f"ark:{source}"]
                    _weight([*args, f"ark:{actual}"])
                    subprocess.run([native/"weight-silence-post", *args, f"ark:{expected}"], check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                    self.assertEqual(actual.read_bytes(), expected.read_bytes())
                    frame = next(iter_posteriors(f"ark:{actual}"))[1][0]
                    if factor == "0":
                        self.assertEqual(frame, [(1, 0.1875), (110, 0.5625)] if flag == "true"
                                         else [(110, 0.75)])
