"""Run the MFA 3.4.4 corpus alignment workflow with Rust GMM or chain acoustic scores."""
import argparse
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import hashlib
import logging
import struct
import sys
import shutil
import tempfile


def _rust_aligner_type(chain_path):
    import numpy as np
    from _kalpy.matrix import FloatMatrix, FloatVector
    from kalpy.gmm.align import GmmAligner
    from kalpy.gmm.data import Alignment
    from kalpy.gmm.utils import write_gmm_model

    from . import _native

    class RustGmmAligner(GmmAligner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._model_bytes = Path(self.acoustic_model_path).read_bytes()
            self._decoder = lru_cache(maxsize=2)(self._new_decoder)

        def _new_decoder(self, transition_scale, self_loop_scale):
            return _native._AlignmentModel(self._model_bytes, transition_scale, self_loop_scale)

        def boost_silence(self, silence_weight, only_silence=True):
            if silence_weight == 1:
                return
            super().boost_silence(silence_weight, only_silence)
            # Kalpy may boost shared PDFs. Serialize its updated parameters once per change.
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp, "boosted.mdl")
                write_gmm_model(path, self.transition_model, self.acoustic_model)
                self._model_bytes = path.read_bytes()
            self._decoder.cache_clear()

        backend_name = "GMM"

        def _frame_likes(self, decoder, data, mat, ids):
            return decoder.frame_log_likelihoods(data, ids)

        def align_utterance(self, training_graph, features, utterance_id=None, reference_phones=None,
                            beam=None, retry_beam=None, boost_silence=None, acoustic_scale=None,
                            transition_scale=None, self_loop_scale=None):
            if reference_phones is not None:
                raise ValueError("the Rust MFA backend requires an ordinary transcript graph without frame-level phone constraints")
            beam, retry_beam = beam or self.beam, retry_beam or self.retry_beam
            if retry_beam <= beam:
                retry_beam = beam * 4
            scale = acoustic_scale or self.acoustic_scale
            if boost_silence is not None:
                self.boost_silence(boost_silence)
            try:
                decoder = self._decoder(self.transition_scale if transition_scale is None else transition_scale,
                                        self.self_loop_scale if self_loop_scale is None else self_loop_scale)
                mat = np.asarray(features.numpy(), dtype="<f4", order="C")
                header = b"\0BFM " + struct.pack("<BiBi", 4, mat.shape[0], 4, mat.shape[1])
                data = header + mat.tobytes()
                result = decoder.align_with_words(training_graph.write_to_string(), data, scale,
                                                  beam, retry_beam, self.careful)
                if result is None:
                    return None
                ids, words, score = result
                per_frame = FloatVector()
                per_frame.from_numpy(np.asarray(self._frame_likes(decoder, data, mat, ids), dtype=np.float32))
                logging.getLogger("kalpy.align").debug("Rust %s aligned %s (%d frames)", self.backend_name, utterance_id, len(ids))
                return Alignment(utterance_id, ids, words, score / scale, per_frame)
            finally:
                if boost_silence is not None:
                    self.boost_silence(1 / boost_silence)

    if chain_path is None:
        return RustGmmAligner

    from montreal_forced_aligner.db import Utterance
    from sqlalchemy.orm import object_session
    from .cli import _records

    network = _native.ChainTdnn.load(chain_path)
    if network.input_dim != 13:
        raise ValueError("the mini LibriSpeech chain recipe expects 13 MFCC coefficients")

    class RustChainAligner(RustGmmAligner):
        backend_name = "chain"

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._transitions = _native.TransitionModel(self._model_bytes)
            if self._transitions.info()[1] != network.num_pdfs:
                raise ValueError("chain output dimension disagrees with the transition model")

        def _new_decoder(self, transition_scale, self_loop_scale):
            return _native._MappedAligner(self._model_bytes, transition_scale, self_loop_scale)

        def _frame_likes(self, decoder, data, mat, ids):
            return mat[np.arange(len(ids)), self._transitions.pdf_ids(ids)]

        def boost_silence(self, silence_weight, only_silence=True):
            if silence_weight != 1:
                raise ValueError("chain scoring requires boost_silence=1")

        def align_utterances(self, training_graph_archive, feature_archive, *args, **kwargs):
            # MFA's acoustic features may already contain GMM-specific transforms.
            # Use the original utterance boundaries and channel to reproduce the chain frontend.
            job = feature_archive._rust_mfa_job
            session = object_session(job)
            with open(feature_archive.file_name, "rb") as index:
                keys = [key for key, _ in _records(index)]

            def mfcc(utterance):
                return _native.compute_mfcc(utterance.segment.kaldi_wave.tolist(), 16000)

            # Speakers can own several recordings. Include every usable utterance for that
            # speaker, even when the currently selected archive is a subset.
            stats = {}
            for speaker_id in sorted({int(key.split("-", 1)[0]) for key in keys}):
                acc = _native._CmvnAccumulator()
                utterances = session.query(Utterance).filter_by(speaker_id=speaker_id, ignored=False)
                for utt in utterances.order_by(Utterance.id).yield_per(128):
                    frames = mfcc(utt)
                    if frames:
                        acc.accumulate(_native._encode_feature_matrix(frames, False, False, 1))
                stats[speaker_id] = acc.stats()

            def scored_features():
                for key in keys:
                    utt = session.get(Utterance, int(key.split("-", 1)[1]))
                    if utt is None or utt.kaldi_id != key:
                        raise ValueError(f"MFA utterance {key} is missing from the corpus database")
                    frames = mfcc(utt)
                    if not frames:
                        continue
                    normalized = _native.apply_cmvn(frames, stats[utt.speaker_id], norm_vars=True)
                    scores = FloatMatrix()
                    scores.from_numpy(np.asarray(network.scores(normalized), dtype=np.float32))
                    yield key, scores

            yield from super().align_utterances(training_graph_archive, scored_features(), *args, **kwargs)

    return RustChainAligner


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--chain-model", type=Path)
    parser.add_argument("-t", "--temporary_directory", type=Path)
    options, args = parser.parse_known_args(argv)
    if options.chain_model:
        options_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        options_parser.add_argument("--frame_shift", "--frame-shift", type=float, default=10.)
        chain_opts, args = options_parser.parse_known_args(args)
        if chain_opts.frame_shift != 10.:
            parser.error("the mini LibriSpeech chain frontend uses a 10 ms frame shift")
        args.extend(["--frame_shift", "10"])
    if "--help" in args:
        print("--chain-model PATH    Score MFA transcript graphs with a matching mini LibriSpeech raw TDNN.")
    try:
        from .mfa_runtime import use_cli_runtime
        use_cli_runtime("kaldi_rust.mfa_corpus_cli", argv)
        installed = version("montreal-forced-aligner")
        if installed != "3.4.4":
            sys.exit(f"This alignment backend requires montreal-forced-aligner==3.4.4, found {installed}")
        from montreal_forced_aligner import config
        from montreal_forced_aligner.alignment import base, multiprocessing as workers
        from montreal_forced_aligner.command_line.mfa import mfa_cli
        from .mfa_graph import RustTrainingGraphCompiler
        backend = _rust_aligner_type(options.chain_model)
    except (ImportError, PackageNotFoundError) as exc:
        sys.exit(f"MFA 3.4.4 and its Kalpy/Pynini runtime are required: {exc}")
    if "--no_use_threading" in args:
        sys.exit("The Rust MFA backend runs MFA workers in threads. Use --num_jobs to set parallelism.")
    # Scope the replacement to this CLI invocation. Spawned Python processes would import
    # the unmodified worker, so request MFA's thread-based worker implementation explicitly.
    # MFA can otherwise reuse a completed GMM workflow after a change of backend or raw network.
    engine = "rust-graphs-gmm"
    if options.chain_model:
        digest = hashlib.sha256()
        with options.chain_model.open("rb") as model:
            for block in iter(lambda: model.read(1024 * 1024), b""):
                digest.update(block)
        engine = "rust-graphs-chain-" + digest.hexdigest()
    root = options.temporary_directory or config.TEMPORARY_DIRECTORY
    args = ["--temporary_directory", str(root / "kaldi-rust" / engine), *args]
    original = workers.GmmAligner
    original_graph_compiler = workers.TrainingGraphCompiler
    original_features = workers.Job.construct_feature_archive
    def features_with_job(job, *a, **kw):
        archive = original_features(job, *a, **kw)
        archive._rust_mfa_job = job
        return archive

    # Only the Rust worker substitutes the two staging-table imports on slim Linux.
    original_subprocess = base.subprocess
    if not shutil.which("sqlite3"):
        from . import mfa_sqlite
        base.subprocess = mfa_sqlite
    workers.GmmAligner = backend
    workers.TrainingGraphCompiler = RustTrainingGraphCompiler
    if options.chain_model:
        workers.Job.construct_feature_archive = features_with_job
    try:
        return mfa_cli.main(args=["align", "--use_threading", *args], prog_name="rust-mfa")
    finally:
        base.subprocess = original_subprocess
        workers.GmmAligner = original
        workers.TrainingGraphCompiler = original_graph_compiler
        if options.chain_model:
            workers.Job.construct_feature_archive = original_features


if __name__ == "__main__":
    main()
