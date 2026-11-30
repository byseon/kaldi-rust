from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import _native
from kaldi_rust.phone_cli import _iter_table
from kaldi_rust.pronunciation_cli import _HEADER, _TAG, decode_path, encode_path
from test_init_mono import TOPO


def _binary_directories():
    folders = [Path(sys.executable).absolute().parent]
    if os.environ.get("KALDI_RUST_NATIVE_BIN"):
        folders.append(Path(os.environ["KALDI_RUST_NATIVE_BIN"]))
    return folders


class PronunciationTest(unittest.TestCase):
    def test_binary_lattice_and_word_boundaries(self):
        data = encode_path([(13, [2]), (17, [4, 3])], (1.0, 2.0))
        self.assertEqual(decode_path(BytesIO(data)), ([(13, [2]), (17, [4, 3])], (1.0, 2.0), []))
        mdl, _ = _native.initialize_mono(TOPO, 1)
        model = _native.TransitionModel(mdl)
        self.assertEqual(model.word_lengths([2, 1, 4, 3], [13], {1: "nonword", 3: "singleton"}, 0),
                         [(0, 2), (13, 2)])

    def test_word_intervals_and_silence_ctm(self):
        data = encode_path([(0, [7, 8]), (13, [1, 2, 3]), (17, [])], (0., 0.))
        self.assertEqual(_native.KaldiLattice.read(bytes(data)).word_intervals(),
                         [(0, 0, 2), (13, 2, 3), (17, 5, 0)])
        for folder in _binary_directories():
            for shift, expected in [(".01", "u 1 0.000 0.020 0\nu 1 0.020 0.030 13\nu 1 0.050 0.000 17\n"),
                                    (".025", "u 1 0.00 0.05 0\nu 1 0.05 0.08 13\nu 1 0.12 0.00 17\n")]:
                out = subprocess.check_output([folder/"nbest-to-ctm", "--print-silence=true",
                                               f"--frame-shift={shift}", "ark:-", "-"], input=b"u "+data)
                self.assertEqual(out.decode(), expected)

    def test_forced_word_alignment_preserves_the_prefix_and_trailing_frames(self):

        topology = """<Topology> <TopologyEntry> <ForPhones> 1 2 3 4 5 </ForPhones>
        <State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State>
        <State> 1 <PdfClass> 1 <Transition> 1 0.5 <Transition> 2 0.5 </State>
        <State> 2 </State> </TopologyEntry> </Topology>"""
        # Two emitting states per phone, with forward transition then self-loop.
        silence, single, begin, internal, end = [
            [b + i for i in (2, 1, 4, 3)] for b in range(0, 20, 4)
        ]
        word = (41, single)
        fixtures = {
            # input arcs, expected aligned arcs, alignment success
            "whole": ([(41, single + begin + internal + end), (42, [])],
                      [word, (42, begin + internal + end)], True),
            "labelled": ([word, (42, begin[:1])], [word, (42, begin[:1])], False),
            "unlabelled": ([(41, single + begin)], [word, (92, begin)], False),
            "unfinished-silence": ([(41, single + silence[:1])], [word, (91, silence[:1])], False),
            "surplus-labels": ([word, (42, []), (43, [])], [word], False),
            "no-frames": ([(43, [])], [], False),
            "silence": ([(0, silence)], [(91, silence)], True),
            "empty-path": ([], [], True),
            "unexpected-internal": ([(42, begin + single + end + silence)],
                                    [(42, begin + single + end), (91, silence)], False),
        }
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "model").write_bytes(_native.initialize_mono(topology, 1)[0])
            (d / "bounds").write_text("1 nonword\n2 singleton\n3 begin\n4 internal\n5 end\n")
            (d / "input").write_bytes(b"".join(
                k.encode() + b" " + encode_path(arcs, (1.25, 2.5)) for k, (arcs, _, _) in fixtures.items()
            ))
            for folder in _binary_directories():
                command = folder / "lattice-align-words"
                for write_errors in (True, False):
                    with self.subTest(command=str(command), output_error_lats=write_errors):
                        run = subprocess.run([
                            command, "--silence-label=91", "--partial-word-label=92",
                            "--output-error-lats=" + str(write_errors).lower(),
                            d / "bounds", d / "model", "ark:" + str(d / "input"), "ark:" + str(d / "output"),
                        ], capture_output=True)
                        # Kaldi returns 1 when errors >= successfully aligned inputs,
                        # including when it wrote all of the partial alignments.
                        self.assertEqual(run.returncode, 1, run.stderr)
                        self.assertEqual(dict(_iter_table("ark:" + str(d / "output"), decode_path)), {
                            key: (aligned, (1.25, 2.5), []) for key, (_, aligned, valid) in fixtures.items()
                            if write_errors or valid
                        })

    def test_unreordered_transitions_and_empty_lattice(self):

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "model").write_bytes(_native.initialize_mono(TOPO, 1)[0])
            (d / "bounds").write_text("1 nonword\n3 singleton\n")
            expected = [(8, [3, 3, 4]), (0, [1, 2]), (9, [3, 4])]
            empty = _TAG + _HEADER.pack(2, 0, 3, -1, 0, 0)
            (d / "input").write_bytes(
                b"empty " + empty
                + b"full " + encode_path([(8, [3, 3, 4, 1]), (9, [2, 3, 4])], (1., 2.))
                + b"valid " + encode_path([], (0., 0.))
            )
            for folder in _binary_directories():
                result = subprocess.run([
                    folder / "lattice-align-words", "--reorder=false", d / "bounds", d / "model",
                    "ark:" + str(d / "input"), "ark:" + str(d / "output"),
                ], capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(dict(_iter_table("ark:" + str(d / "output"), decode_path)),
                                 {"full": (expected, (1., 2.), []), "valid": ([], (0., 0.), [])})
