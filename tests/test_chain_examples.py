import contextlib
import io
import math
from pathlib import Path
import struct
import tempfile
import unittest

from kaldi_rust import ChainTdnn, _native
from kaldi_rust.chain_examples import iter_chain_batches, iter_chain_examples
from kaldi_rust.chain_train_cli import train_main


def basic(n):
    return struct.pack("<Bi", 4, n)


def example_bytes(*, merged=False):
    # Two competing epsilon entrances have the same label and destination
    # after the first emission. Tropical RmEpsilon keeps the lower cost.
    entries = [(0, 0.1, 1), (0, 0.2, 2), (1, 0.2, 3), (1, 0.6, 3),
               (1, 0.0, 4), (2, 1.2, 4), (-1, 0.5, -1)]
    fst = (struct.pack("<I", 2125659606) + struct.pack("<i16si8s", 16, b"compact_acceptor", 8, b"standard")
           + struct.pack("<iiQqqq", 2, 0, 0, 0, 5, 6) + struct.pack("<6I", 0, 2, 3, 4, 6, 7)
           + b"".join(struct.pack("<ifi", *arc) for arc in entries))
    return (b"example \0B<Nnet3ChainEg> <NumInputs> " + basic(1) + b"<NnetIo> input <I1V> "
            + basic(5) + bytes([255, 1, 1, 1, 1]) + b"FM " + basic(5) + basic(1)
            + struct.pack("<5f", 1, 2, 3, 4, 5) + b"</NnetIo> <NumOutputs> " + basic(1)
            + b"<NnetChainSup> output <I1V> " + basic(2) + bytes([0, 2]) + b"<Supervision> <Weight> "
            + struct.pack("<Bf", 4, 0.5) + b"<NumSequences> " + basic(2 if merged else 1)
            + b"<FramesPerSeq> " + basic(2) + b"<LabelDim> " + basic(2) + b"<End2End> F" + fst
            + b"</Supervision> <DW2> FV " + basic(2) + struct.pack("<2f", 1, 0.25)
            + b"</NnetChainSup> </Nnet3ChainEg> ")


class TestChainExamples(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            ark = Path(tmp) / "egs"
            ark.write_bytes(data)
            return list(iter_chain_examples(ark))

    def test_unmerged_subsampled_example(self):
        first, second = self.read(example_bytes() * 2)
        self.assertEqual(first.key, "example")
        self.assertEqual(second.features, [[1], [2], [3], [4], [5]])
        self.assertEqual(first.output_rows, [1, 3])
        self.assertEqual(first.weight, 0.5)
        self.assertEqual(first.deriv_weights, [1, 0.25])
        self.assertEqual(first.num_arcs, 6)
        self.assertEqual(first.num_pdfs, 2)
        z, occ = first.numerator.forward_backward([0, 0, 0, 0], 2)
        self.assertAlmostEqual(z, -0.8 + math.log1p(math.exp(-1.2)), places=6)
        self.assertEqual(occ[:2], [1, 0])
        self.assertAlmostEqual(occ[3], 1 / (1 + math.exp(1.2)), places=6)

    def test_rejects_inconsistent_sequence_counts_and_truncation(self):
        with self.assertRaisesRegex(ValueError, "supervision dimensions"):
            self.read(example_bytes(merged=True))
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.read(example_bytes()[:-15])

    def test_merged_sequences_and_binary_trainer(self):
        # Two two-frame sequences. Feature rows are grouped by sequence,
        # output indexes and derivative weights are grouped by frame.
        def absolute(n, t):
            return bytes([127]) + basic(n) + basic(t) + basic(0)

        features = b"FM " + basic(8) + basic(1) + struct.pack("<8f", 1, 2, 3, 4, 5, 6, 7, 8)
        inputs = bytes([255, 1, 1, 1]) + absolute(1, -1) + bytes([1, 1, 1])
        outputs = bytes([0]) + absolute(1, 0) + absolute(0, 1) + absolute(1, 1)
        arcs = [(1, 0.0, 1), (2, 0.0, 2), (2, 0.0, 3), (1, 0.0, 4), (-1, 0.0, -1)]
        fst = (struct.pack("<Ii16si8s", 2125659606, 16, b"compact_acceptor", 8, b"standard")
               + struct.pack("<iiQqqq6I", 2, 0, 0, 0, 5, 4, 0, 1, 2, 3, 4, 5)
               + b"".join(struct.pack("<ifi", *arc) for arc in arcs))
        data = (b"merged \0B<Nnet3ChainEg> <NumInputs> " + basic(1) + b"<NnetIo> input <I1V> "
                + basic(8) + inputs + features + b"</NnetIo> <NumOutputs> " + basic(1)
                + b"<NnetChainSup> output <I1V> " + basic(4) + outputs + b"<Supervision> <Weight> "
                + struct.pack("<Bf", 4, 1) + b"<NumSequences> " + basic(2) + b"<FramesPerSeq> "
                + basic(2) + b"<LabelDim> " + basic(2) + b"<End2End> F" + fst
                + b"</Supervision> <DW2> FV " + basic(4) + struct.pack("<4f", 1, 0.25, 0.5, 1)
                + b"</NnetChainSup> </Nnet3ChainEg> ")
        batch, = iter_chain_batches(io.BytesIO(data))
        self.assertEqual(batch.features, [[[1], [2], [3], [4]], [[5], [6], [7], [8]]])
        self.assertEqual(batch.output_rows, [[1, 2], [1, 2]])
        self.assertEqual(batch.deriv_weights, [[1, 0.5], [0.25, 1]])
        self.assertEqual(batch.numerator.forward_backward([0.0]*8, 4)[1], [1, 0, 0, 1, 0, 1, 1, 0])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model, egs, den, trained = (directory / f for f in ("before.raw", "egs", "den.fst", "after.raw"))
            net = ChainTdnn(1, 2, 2, [0], 123)
            net.save(model, binary=True)
            egs.write_bytes(data)
            den.write_bytes(_native.fst_compile("0 0 1\n0 0 2\n0\n", "", "", "", True, True, False, False))
            log = io.StringIO()
            with contextlib.redirect_stderr(log):
                train_main(["--use-gpu=no", str(model), str(den), f"ark:{egs}", str(trained)])
            self.assertIn("over 4 frames", log.getvalue())
            self.assertTrue(trained.read_bytes().startswith(b"\0B"))
            self.assertNotEqual(ChainTdnn.load(model).scores([[3]]), ChainTdnn.load(trained).scores([[3]]))
            with self.assertRaisesRegex(ValueError, "unmerged"):
                list(iter_chain_examples(egs))
