import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from kaldi_rust import DiagGmm, read_gmm_pdfs, write_gmm_pdfs


class GmmTest(unittest.TestCase):
    def assert_close(self, actual, expected, tol=1e-10):
        if isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.assert_close(a, b, tol)
        else:
            self.assertAlmostEqual(actual, expected, delta=tol)

    def test_log_likelihoods_and_posteriors(self):
        model = DiagGmm([0.25, 0.75], [[0, 2], [2, 2]], [[1, 4], [1, 4]])
        log_base = -math.log(4 * math.pi) - 1.0  # x=[1,4], standardized x-mean = (+/-1,1)
        self.assert_close(model.log_likelihoods([[1, 4]]), [log_base])
        likelihood, posterior = model.component_posteriors([1, 4])
        self.assert_close((likelihood, posterior), (log_base, [0.25, 0.75]))
        self.assertEqual(model.log_likelihoods([]), [])
        # Direct exponentiation of the component scores would underflow.
        far_likelihood, far_posterior = model.component_posteriors([0, 1000])
        self.assertTrue(math.isfinite(far_likelihood))
        self.assert_close(sum(far_posterior), 1.0)
        self.assert_close(far_posterior[0], 0.25 / (0.25 + 0.75 * math.exp(-2)))

    def test_weighted_sufficient_statistics_and_update(self):
        model = DiagGmm([1.0], [[0, 0]], [[1, 1]])
        frames = [[0, 2], [2, 2], [40, 50]]
        stats = model.accumulate(frames, [1, 3, 0])
        self.assert_close(stats.occupancy, [4])
        self.assert_close(stats.first_moments, [[6, 8]])
        self.assert_close(stats.second_moments, [[12, 16]])
        self.assert_close(stats.total_log_likelihood, -4 * math.log(2 * math.pi) - 14)
        trained = model.estimate(stats, min_variance=0.02, min_gaussian_occupancy=0)
        self.assert_close(trained.weights, [1])
        self.assert_close(trained.means, [[1.5, 2]])
        self.assert_close(trained.variances, [[0.75, 0.02]])
        self.assert_close(model.means, [[0, 0]])
        parts = model.accumulate(frames[:1]).merge(model.accumulate(frames[1:], [3, 0]))
        self.assert_close(parts.first_moments, stats.first_moments)
        self.assert_close(parts.second_moments, stats.second_moments)
        self.assert_close(parts.occupancy, stats.occupancy)
        self.assert_close(parts.total_log_likelihood, stats.total_log_likelihood)

    def test_two_component_em_improves_likelihood(self):
        model = DiagGmm([0.5, 0.5], [[-1], [1]], [[3], [3]])
        frames = [[-3.5], [-2.5], [1.5], [2.5]] * 12
        for _ in range(6):
            stats = model.accumulate(frames)
            model = model.estimate(stats)
            self.assertGreaterEqual(sum(model.log_likelihoods(frames)) + 1e-9,
                                    stats.total_log_likelihood)
        self.assert_close(model.means, [[-3], [2]], 1e-7)
        self.assert_close(model.variances, [[0.25], [0.25]], 1e-7)

    def test_low_occupancy_removal_and_strict_threshold(self):
        model = DiagGmm([0, 1], [[90], [0]], [[4], [1]])
        stats = model.accumulate([[2], [4]])
        kept = model.estimate(stats, min_gaussian_occupancy=2)
        self.assert_close(kept.weights, [1])
        self.assert_close(kept.means, [[0]])  # count is exactly the threshold
        updated = model.estimate(stats, min_gaussian_occupancy=1)
        self.assert_close(updated.means, [[3]])
        floored = model.estimate(stats, min_gaussian_occupancy=1,
                                 min_gaussian_weight=0.1, remove_low_count_gaussians=False)
        self.assert_close(floored.means, [[90], [3]])
        self.assert_close(floored.variances, [[4], [1]])
        self.assert_close(floored.weights, [0.1, 1])

    def test_rejects_invalid_inputs(self):
        for args in (([], [], []), ([1], [[]], [[]]), ([1], [[1, 2]], [[1]]),
                     ([0], [[1]], [[1]]), ([-1], [[1]], [[1]]), ([1], [[1]], [[0]]),
                     ([1], [[math.nan]], [[1]]), ([1], [[0]], [[math.inf]])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                DiagGmm(*args)
        model = DiagGmm([1], [[1]], [[1]])
        for frames, weights in (([[1, 2]], None), ([[math.inf]], None), ([[1]], []),
                                ([[1]], [math.nan]), ([[1]], [-1])):
            with self.subTest(frames=frames, weights=weights), self.assertRaises(ValueError):
                model.accumulate(frames, weights)
        different_shape = DiagGmm([1], [[0, 0]], [[1, 1]]).accumulate([[0, 1]])
        stats = model.accumulate([[1]])
        for call in (lambda: model.estimate(different_shape), lambda: stats.merge(different_shape),
                     lambda: model.estimate(stats, min_variance=0),
                     lambda: model.estimate(stats, min_gaussian_weight=math.nan)):
            with self.assertRaises(ValueError):
                call()

    def test_kaldi_model_text_interchange(self):
        model = DiagGmm([0.25, 0.75], [[-1, 2], [3, 4]], [[1.5, 5], [2, 0.25]])
        text = model.to_text()
        parsed = DiagGmm.from_text(text)
        self.assert_close(parsed.weights, model.weights)
        self.assert_close(parsed.means, model.means)
        self.assert_close(parsed.variances, model.variances)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            prefix = "<TransitionModel>\n<Topology> ... </Topology>\n</TransitionModel>\n"
            acoustic = "<DIMENSION> 2 <NUMPDFS> 2\n" + text + text
            for preamble in ("", prefix):
                path.write_text(preamble + acoustic)
                pdfs = read_gmm_pdfs(path)
                self.assertEqual(len(pdfs), 2)
                self.assert_close(pdfs[1].log_likelihoods([[0, 0]]),
                                  model.log_likelihoods([[0, 0]]))
            for data in (
                acoustic.replace("<DIMENSION> 2", "<DIMENSION> 3"),
                acoustic.replace("<NUMPDFS> 2", "<NUMPDFS> 3"),
                acoustic + "trailing", "<TransitionModel> ", "invalid",
            ):
                path.write_text(data)
                with self.assertRaises(ValueError):
                    read_gmm_pdfs(path)
        for malformed in (text[:-12], text + "extra", text.replace("<WEIGHTS>", "<X>"),
                          text.replace("<INV_VARS>", "<VAR>"), text.replace("2.5e-1", "NaN"),
                          text.replace("<WEIGHTS>", "<GCONSTS> [ 0 ] <WEIGHTS>")):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                DiagGmm.from_text(malformed)

    def test_binary_acoustic_pdf_sequence(self):
        integer = lambda n: struct.pack("<Bi", 4, n)
        head = b"\0B<DIMENSION> " + integer(2) + b"<NUMPDFS> " + integer(1)
        mixture = (
            b"<DiagGMM> <WEIGHTS> FV " + integer(1) + struct.pack("<f", 1)
            + b"<MEANS_INVVARS> DM " + integer(1) + integer(2) + struct.pack("<dd", 1, 1)
            + b"<INV_VARS> FM " + integer(1) + integer(2) + struct.pack("<ff", 0.25, 2)
            + b"</DiagGMM> "
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pdfs.mdl"
            path.write_bytes(head + mixture)
            pdf, = read_gmm_pdfs(path)
            self.assert_close(pdf.means, [[4, 0.5]])
            self.assert_close(pdf.variances, [[4, 0.5]])
            output = Path(folder) / "updated.mdl"
            replacement = DiagGmm([1], [[-3, 8]], [[0.5, 2]])
            write_gmm_pdfs(path, output, [replacement])
            self.assert_close(read_gmm_pdfs(output)[0].means, replacement.means)
            good = output.read_bytes()
            for pdfs in ([], [DiagGmm([1], [[1]], [[1]])], [pdf, pdf]):
                with self.assertRaises(ValueError):
                    write_gmm_pdfs(path, output, pdfs)
                self.assertEqual(output.read_bytes(), good)
            for data in (head, head + mixture[:-1], head + mixture + b"x",
                         head + mixture.replace(b"FV ", b"FM "),
                         head + mixture.replace(integer(2), integer(2**31 - 1)),
                         b"\0B<TransitionModel> <Topology> " + integer(-1)):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    read_gmm_pdfs(path)

    @unittest.skipUnless(all(shutil.which(cmd) for cmd in (
        "gmm-global-get-frame-likes", "gmm-global-acc-stats", "gmm-global-est"
    )), "requires the upstream Kaldi global GMM executables on PATH")
    def test_upstream_scoring_statistics_and_ml_update(self):
        # Text I/O allows independent inspection of each stage of the C++ run.
        frames = [[-2, 3], [-1, 3], [1, 3], [2, 3], [5.5, 3]]
        frame_weights = [2, 1.5, 0.5, 3, 0]
        model = DiagGmm([0.25, 0.75], [[-1, 1], [2, 1]], [[1, 2], [2, 1]])
        stats = model.accumulate(frames, frame_weights)
        trained = model.estimate(stats, min_variance=0.125, min_gaussian_occupancy=0)

        def values(text, tag):
            match = re.search(re.escape(tag) + r"\s*\[([^\]]*)\]", text)
            self.assertIsNotNone(match, text)
            return [float(x) for x in match.group(1).split()]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "init.gmm").write_text(model.to_text())
            (path / "feats").write_text(
                "utt [\n" + "\n".join(" ".join(map(str, row)) for row in frames) + " ]\n"
            )
            (path / "weights").write_text("utt [ " + " ".join(map(str, frame_weights)) + " ]\n")
            for args in (
                ["gmm-global-get-frame-likes", "init.gmm", "ark:feats", "ark,t:likes"],
                ["gmm-global-acc-stats", "--binary=false", "--weights=ark:weights",
                 "init.gmm", "ark:feats", "acc"],
                ["gmm-global-est", "--binary=false", "--min-gaussian-occupancy=0",
                 "--min-variance=0.125", "init.gmm", "acc", "trained.gmm"],
            ):
                run = subprocess.run(args, cwd=path, capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, 0, run.stderr)
            native_likes = values((path / "likes").read_text(), "utt")
            self.assert_close(model.log_likelihoods(frames), native_likes, 1e-5)
            self.assert_close(stats.total_log_likelihood, sum(
                like * weight for like, weight in zip(native_likes, frame_weights)
            ), 5e-5)
            acc = (path / "acc").read_text()
            self.assert_close(stats.occupancy, values(acc, "<OCCUPANCY>"), 1e-5)
            for tag, rows in (("<MEANACCS>", stats.first_moments),
                              ("<DIAGVARACCS>", stats.second_moments)):
                self.assert_close([x for row in rows for x in row], values(acc, tag), 5e-5)
            native = (path / "trained.gmm").read_text()
            imported = DiagGmm.from_text(native)
            self.assert_close(imported.log_likelihoods(frames), trained.log_likelihoods(frames), 5e-5)
            self.assert_close(trained.weights, values(native, "<WEIGHTS>"), 1e-5)
            inv_vars = values(native, "<INV_VARS>")
            natural_means = values(native, "<MEANS_INVVARS>")
            self.assert_close([x for row in trained.means for x in row],
                              [m / v for m, v in zip(natural_means, inv_vars)], 1e-5)
            self.assert_close([x for row in trained.variances for x in row],
                              [1 / v for v in inv_vars], 1e-5)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires a trained mini_librispeech/s5 recipe directory")
    def test_trained_mono_on_held_out_librispeech_audio(self):
        recipe = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        data = recipe / "data/dev_clean_2"
        mono = recipe / "exp/mono/final.mdl"
        record = (data / "feats.scp").read_text().splitlines()[0]

        def archive_rows(file):
            text = file.read_text()
            key, body = text.split("[", 1)
            self.assertEqual(key.strip(), record.split()[0])
            return [[float(x) for x in row.split()] for row in body.strip().removesuffix("]")
                    .strip().splitlines()]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "one.scp").write_text(record + "\n")
            commands = (
                ["gmm-copy", "--binary=false", mono, "mono.txt"],
                ["apply-cmvn", f"--utt2spk=ark:{data}/utt2spk", f"scp:{data}/cmvn.scp",
                 "scp:one.scp", "ark:norm.ark"],
                ["add-deltas", "ark:norm.ark", "ark,t:feats.txt"],
                ["gmm-compute-likes", mono, "ark:feats.txt", "ark,t:likes.txt"],
            )
            for args in commands:
                run = subprocess.run(args, cwd=path, capture_output=True, text=True, timeout=60)
                self.assertEqual(run.returncode, 0, run.stderr)
            pdfs = read_gmm_pdfs(mono)
            from_text = read_gmm_pdfs(path / "mono.txt")
            self.assertEqual(len(pdfs), len(from_text))
            frames = archive_rows(path / "feats.txt")
            for binary, text in zip(pdfs, from_text, strict=True):
                self.assert_close(binary.log_likelihoods(frames[:1]),
                                  text.log_likelihoods(frames[:1]), 0.0001)
            reference = archive_rows(path / "likes.txt")
            self.assertEqual(len(reference), len(frames))
            self.assertTrue(all(len(scores) == len(pdfs) for scores in reference))
            errors = [
                abs(rust - scores[pdf_id])
                for pdf_id, model in enumerate(pdfs)
                for rust, scores in zip(model.log_likelihoods(frames), reference, strict=True)
            ]
            self.assertLess(max(errors), 0.002)
            self.assertLess(sum(errors) / len(errors), 0.0001)
