import struct
import tempfile
import unittest
from pathlib import Path

from kaldi_rust import _native
from test_init_mono import TOPO


def tree_stats():
    def integer(value):
        return struct.pack("<Bi", 4, value)

    def size(value):
        return struct.pack("<BI", 252, value)

    return (b"\0BBTS " + size(1) + b"EV " + size(2) + integer(-1) + integer(0)
            + integer(0) + integer(1) + b"TGCL " + struct.pack("<BdBd", 8, 2, 8, 0.01)
            + b"DM " + integer(2) + integer(1) + struct.pack("<dd", 6, 20))


class InitTreeTest(unittest.TestCase):
    def test_subsampled_chain_preserves_phones_and_repeated_frames(self):
        old, _ = _native.initialize_mono(TOPO, 1)
        chain_topology = TOPO.replace("<PdfClass> 0", "<ForwardPdfClass> 0 <SelfLoopPdfClass> 1")
        model, tree = _native.initialize_mono(chain_topology, 1)
        converter = _native.AlignmentConverter(old, model, tree)
        # The second phone lasts one frame. Subsampling must borrow time from its neighbor.
        old_ids = [1, 1, 1, 1, 1, 2, 4]
        self.assertEqual(converter.convert(old_ids, True, 3, False), [2, 1, 4])
        self.assertEqual(len(converter.convert(old_ids, True, 3, True)), len(old_ids))
        self.assertIsNone(converter.convert([2, 4], True, 3, False))

    def test_empty_leaf_global_moments_and_conversion(self):
        mono, tree = _native.initialize_mono(TOPO, 1)
        model, occs = _native.initialize_tree_model(tree, tree_stats(), TOPO, 0.01, True)
        self.assertEqual(occs, b"\0BFV " + struct.pack("<Biff", 4, 2, 2, 0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            path.write_bytes(model)
            for pdf in _native.read_gmm_pdfs(path):
                self.assertEqual(pdf.means, [[3.0]])
                self.assertEqual(pdf.variances, [[1.0]])
        converter = _native.AlignmentConverter(mono, model, tree)
        self.assertEqual(converter.convert([1, 1, 2, 3, 4], False), [1, 1, 2, 3, 4])
        self.assertEqual(converter.convert([1, 1, 2, 3, 4], True), [2, 1, 1, 4, 3])
        self.assertIsNone(converter.convert([1], True))

    def test_mixture_split_uses_continuous_kaldi_draws(self):
        pdf = _native.DiagGmm([1.0], [[0.0]], [[1.0]])
        first, second = _native.split_gmm_pdfs([pdf, pdf], [2, 2], 0.01)
        self.assertEqual(first.weights, [0.5, 0.5])
        self.assertAlmostEqual(first.means[1][0], 0.0328528, places=6)
        self.assertAlmostEqual(second.means[1][0], -0.0072352, places=6)
