import contextlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from kaldi_rust import _native
from kaldi_rust.lattice_cli import gmm_latgen_faster
from kaldi_rust.nnet_model_cli import average_main, copy_main, info_main
from kaldi_rust.nnet_stacked_tools import combine_main, progress_main
from test_align_cli import fm, graph, integer, model
from test_chain_examples import example_bytes
from test_nnet_decode_cli import branched_model


class StackedModelToolsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "net"
        b = branched_model().replace(
            b"\n\n<NumComponents>", b"\noutput-node name=output-default input=c objective=linear\n\n<NumComponents>")
        b = b.replace(b"<AffineComponent> ", b"<AffineComponent> <LearningRateFactor> " + struct.pack("<Bf", 4, 2.))
        self.source.write_bytes(b)

    def test_scale_rate_average_rename_and_info(self):
        scaled, mean, renamed = (self.root / n for n in ("scale", "mean", "rename"))
        copy_main(["--scale=.5", "--learning-rate=.03", str(self.source), str(scaled)])
        average_main(["--weights=1:3", str(self.source), str(scaled), str(mean)])
        copy_main(["--edits=rename-node old-name=c new-name=score;rename-node old-name=output new-name=unused;"
                   "rename-node old-name=output-default new-name=output", str(mean), str(renamed)])
        original, average, scaled_net = (p.read_bytes() for p in (self.source, renamed, scaled))
        for x, y, z in zip(*(_native._FeedForwardNnet(data).parameter_ranges() for data in (original, average, scaled_net))):
            self.assertEqual(x[:3], y[:3])
            self.assertEqual(x[7], y[7])
            self.assertAlmostEqual(.06, z[7], places=6)
            n = x[1] * x[2]
            for a, b in zip(struct.unpack_from(f"<{n}f", original, x[3]), struct.unpack_from(f"<{n}f", average, y[3])):
                self.assertAlmostEqual(a * .625, b)
        self.assertIn(b"component-node name=score component=c ", average)
        self.assertIn(b"output-node name=output input=score ", average)
        info, changes = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(info), contextlib.redirect_stderr(changes):
            info_main([str(renamed)])
            progress_main([str(self.source), str(scaled)])
        self.assertIn("left-context: 1\nright-context: 0\nnum-parameters: 20", info.getvalue())
        self.assertIn("Relative parameter differences per layer are [ h:0.5 c:0.5 a:0.5 ]", changes.getvalue())

    def test_combine_selects_better_average_from_heldout_supervision(self):
        egs, den, out = (self.root / n for n in ("egs", "default.den.fst", "final"))
        egs.write_bytes(example_bytes().replace(b"<NumInputs> " + integer(1), b"<NumInputs> " + integer(2))
                        .replace(b"<NumOutputs>", b"<NnetIo> ivector <I1V> " + integer(1) + b"\0"
                                 + fm([[.4]]) + b"</NnetIo> <NumOutputs>"))
        den.write_bytes(_native.fst_compile("0 0 1\n0 0 2\n0\n", "", "", "", True, True, False, False))
        candidates = []
        for i, bias in enumerate(([-2., 2.], [2., -2.])):
            data = bytearray(self.source.read_bytes())
            c = next(c for c in _native._FeedForwardNnet(bytes(data)).parameter_ranges() if c[0] == "c")
            struct.pack_into("<4f", data, c[3], 0., 0., 0., 0.)
            struct.pack_into("<2f", data, c[5], *bias)
            path = self.root / f"net{i}"
            path.write_bytes(data)
            candidates.append(str(path))
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            combine_main(["--use-gpu=no", str(self.root), *candidates, f"ark:{egs}", str(out)])
        self.assertIn("Combining 2 nnets", log.getvalue())
        mean = self.root / "mean"
        average_main([*candidates, str(mean)])
        self.assertEqual(out.read_bytes(), mean.read_bytes())

    def test_latgen_reads_graph_per_key_and_keeps_features_matched(self):
        graphs, feats, mdl, words, ali, lat = (self.root / n for n in ("g", "f", "m", "w", "a", "l"))
        mdl.write_bytes(model())
        # Both graphs have the same topology but emit different word IDs.
        second = graph()[:-12] + struct.pack("<ifi", 19, 0, 0)
        graphs.write_bytes(b"missing " + graph() + b"u " + graph() + b"v " + second)
        feats.write_bytes(b"v \0B" + fm([[0.]]) + b"u \0B" + fm([[1.], [0.], [2.]]))
        argv = ["gmm-latgen-faster", "--determinize-lattice=false", str(mdl), f"ark:{graphs}",
                f"ark:{feats}", f"ark:{lat}", f"ark,t:{words}", f"ark,t:{ali}"]
        with patch.object(sys, "argv", argv):
            self.assertEqual(gmm_latgen_faster(), 0)
        self.assertEqual(words.read_text().split(), ["u", "1", "v", "19"])
        self.assertEqual(ali.read_text().split(), ["u", "1", "1", "2", "v", "2"])
