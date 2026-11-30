"""Kaldi transition prefix copying and alignment of frame-by-pdf scores."""
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from kaldi_rust import _native
from kaldi_rust.align_cli import _align
from test_align_cli import fm, graph, model


class MappedAlignmentTests(unittest.TestCase):
    def test_transition_prefix_roundtrip_and_mapped_alignment(self):
        trans = _native.copy_transition_model(model(), True)
        self.assertTrue(model().startswith(trans))
        self.assertNotIn(b"<DIMENSION>", trans)
        self.assertEqual(_native.copy_transition_model(_native.copy_transition_model(trans, False), True), trans)
        decoder = _native._MappedAligner(trans, 0., 0.)
        mat = b"\0B" + fm([[1], [-1], [2]])
        self.assertEqual(decoder.align_with_words(graph(), mat, .5, 10., 40.), ([1, 1, 2], [1], 1.))
        with self.assertRaisesRegex(ValueError, "pdf columns"):
            decoder.align(graph(), b"\0B" + fm([[0, 1]]), 1., 10., 0.)

    def test_old_and_current_text_trees_round_trip_through_native_format(self):
        tree = b"ContextDependency 1 0 ToPdf TE 0 3 ( NULL CE 1 SE -1 [ 1 7 ] { CE 2 CE 3 } ) EndContextDependency"
        old = tree.replace(b"ToPdf", b"ToLength CE 9 ToPdf")
        binary = _native.copy_tree(tree, True)
        self.assertEqual(binary, _native.copy_tree(old, True))
        self.assertEqual(binary, _native.copy_tree(_native.copy_tree(binary, False), True))
        self.assertEqual(_native.tree_info(tree), (4, 1, 0))
        native = os.environ.get("KALDI_RUST_NATIVE_BIN")
        if native:
            result = subprocess.run([Path(native)/"copy-tree", "--binary=true", "-", "-"],
                                    input=_native.copy_tree(binary, False), check=True, capture_output=True)
            self.assertEqual(result.stdout, binary)

    def test_initial_and_trailing_epsilon_word_labels(self):
        def state(final, *arcs):
            return struct.pack("<fq", final, len(arcs)) + b"".join(struct.pack("<iifi", *arc) for arc in arcs)
        fst = (graph()[:26] + struct.pack("<iiQqqq", 2, 0, 0, 0, 4, 0)
               + state(math.inf, (0, 8, 0., 1)) + state(math.inf, (2, 9, 0., 2))
               + state(math.inf, (0, 10, 0., 3)) + state(0.))
        decoder = _native._MappedAligner(model(), 0, 0)
        for careful in (False, True):
            self.assertEqual(decoder.align_with_words(fst, b"\0B" + fm([[3]]), 1, 20, 0, careful),
                             ([2], [8, 9, 10], 3.))

    def test_mapped_archive_uses_feature_order_and_scp_offsets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "model").write_bytes(model())
            (root / "g").write_bytes(b"first " + graph() + b"second " + graph())
            (root / "g.scp").write_text(f"first {root}/g:6\nsecond {root}/g:{13 + len(graph())}\n")
            (root / "m").write_bytes(b"second \0B" + fm([[2]]) + b"missing \0B" + fm([[4]])
                                    + b"first \0B" + fm([[1], [2]]))
            options = ["--careful", "--acoustic-scale=0.3", "--transition-scale=0", "--self-loop-scale=0"]
            args = [*options, str(root/"model"), f"scp:{root}/g.scp", f"ark:{root}/m", f"ark:{root}/a",
                    f"ark,t:{root}/s"]
            _align(args, mapped=True)
            self.assertEqual((root/"s").read_text().split(), ["second", "0.6", "first", "0.9"])
            native = os.environ.get("KALDI_RUST_NATIVE_BIN")
            if native:
                args[-2:] = [f"ark:{root}/native", f"ark,t:{root}/ns"]
                subprocess.run([Path(native)/"align-compiled-mapped", *args], check=True, capture_output=True)
                self.assertEqual((root/"native").read_bytes(), (root/"a").read_bytes())
                self.assertEqual((root/"ns").read_text().split(), (root/"s").read_text().split())
