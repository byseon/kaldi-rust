import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

from kaldi_rust import AmDiagGmm, DiagGmm, _native, write_gmm_pdfs
from kaldi_rust.feature_cli import iter_matrices


NATIVE_BIN = os.environ.get("KALDI_RUST_NATIVE_BIN")
DEV_MODEL = os.environ.get("KALDI_RUST_SCORE_MODEL")
DEV_FEATURES = os.environ.get("KALDI_RUST_SCORE_DEV_FEATS")


class DecoderGmmScoring(unittest.TestCase):
    def compare_native(self, directory, model_path):
        native_output = directory / "reference"
        source = "ark:" + str(directory / "features")
        subprocess.run(
            [Path(NATIVE_BIN) / "gmm-compute-likes", model_path, source, "ark:" + str(native_output)],
            check=True, capture_output=True,
        )
        model = AmDiagGmm(model_path)
        checked = 0
        for (key, features), (reference_key, expected) in zip(
            iter_matrices(source), iter_matrices("ark:" + str(native_output)), strict=True
        ):
            self.assertEqual(key, reference_key)
            for row, ref in zip(model.decoder_log_likelihoods(features), expected, strict=True):
                self.assertEqual(len(row), model.num_pdfs)
                self.assertEqual(len(row), len(ref))
                if os.environ.get("KALDI_RUST_PINNED_OPENBLAS") == "1":
                    # The pinned native runtime uses OpenBLAS 0.3.34's ARM64 VORTEX kernel.
                    self.assertEqual(struct.pack(f"<{len(row)}f", *row), struct.pack(f"<{len(ref)}f", *ref))
                else:
                    # BLAS libraries on other platforms may sum products in a different order.
                    for a, b in zip(row, ref):
                        self.assertAlmostEqual(a, b, delta=1e-6 * max(1., abs(b)))
                checked += len(row)
        self.assertGreater(checked, 0)

    def test_decoder_pruning_and_intermediate_precision(self):
        # Identical densities leave only their mixture weights inside the log sum.
        model = DiagGmm([0.75, 0.25], [[0.], [0.]], [[1.], [1.]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pdfs"
            path.write_text("<DIMENSION> 1 <NUMPDFS> 1\n" + model.to_text())
            am = AmDiagGmm(path)
            unpruned = am.decoder_log_likelihoods([[0.]], -1.)[0][0]
            pruned = am.decoder_log_likelihoods([[0.]], 1.)[0][0]
            self.assertAlmostEqual(unpruned, -0.9189385332, places=6)
            self.assertAlmostEqual(pruned, -1.2066206057, places=6)
            with self.assertRaises(ValueError):
                am.decoder_log_likelihoods([[1., 2.]])
            with self.assertRaises(ValueError):
                am.decoder_log_likelihoods([[float("nan")]])

            # At this magnitude, Kaldi's float gconst loses the normalization
            # term before the two matrix-vector products cancel. Native
            # gmm-compute-likes returns exactly zero for this frame.
            pdf = DiagGmm([1.], [[8192.]], [[1.]])
            path.write_text("<DIMENSION> 1 <NUMPDFS> 1\n" + pdf.to_text())
            self.assertEqual(AmDiagGmm(path).decoder_log_likelihoods([[8192.]]), [[0.]])

    @unittest.skipUnless(NATIVE_BIN, "requires native gmm-compute-likes")
    def test_native_float_scores_at_vector_block_boundaries(self):
        random_values = random.Random(808)
        topology = """<Topology> <TopologyEntry> <ForPhones> 1 </ForPhones>
        <State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State>
        <State> 1 </State> </TopologyEntry> </Topology>"""
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for dim in (1, 7, 8, 9, 31, 32, 39, 40, 65):
                with self.subTest(dimension=dim):
                    means = [[random_values.uniform(-12, 12) for _ in range(dim)] for _ in range(3)]
                    variances = [[random_values.uniform(.3, 6) for _ in range(dim)] for _ in range(3)]
                    pdf = DiagGmm([.625, .25, .125], means, variances)
                    template, _ = _native.initialize_mono(topology, dim)
                    (directory / "template").write_bytes(template)
                    write_gmm_pdfs(directory / "template", directory / "model", [pdf])
                    frames = [[random_values.uniform(-12, 12) for _ in range(dim)] for _ in range(32)]
                    matrix = _native._encode_feature_matrix(frames, False, False, 1)
                    (directory / "features").write_bytes(b"fixture " + matrix)
                    self.compare_native(directory, directory / "model")

    @unittest.skipUnless(NATIVE_BIN and DEV_MODEL and DEV_FEATURES, "requires native Kaldi and dev features")
    def test_all_native_pdf_scores_on_dev_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with (directory / "features").open("wb") as stream:
                for key, rows in iter_matrices("ark:" + DEV_FEATURES):
                    frames = _native._encode_feature_matrix(rows[::11], False, False, 1)
                    stream.write(key.encode() + b" " + frames)
            self.compare_native(directory, Path(DEV_MODEL))
