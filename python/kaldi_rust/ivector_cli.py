"""Fixed-weight i-vector extractor training and causal speaker adaptation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
from pathlib import Path
import shlex
import sys

from . import _native
from .align_cli import _features, _lookup_table
from .cli import _input, _transcripts
from .feature_cli import _Locations, _objects, _object_table_writer, matrix_writer
from .feature_tools_cli import _args, _binary, _command, _parser
from .global_gmm_cli import _get, _model, _read, _write
from .online_cmvn_cli import _bool
from .posterior_cli import _read as _posterior, encode, iter_posteriors
from .vector_tools_cli import _float_vector


@_command
def gmm_global_get_post():
    p = _parser("gmm-global-get-post")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--min-post", type=float, default=0.)
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("output")
    a = _args(p)
    model = _model(a.model)
    if a.n <= 0 or not 0 <= a.min_post < 1:
        p.error("invalid posterior pruning options")
    done = 0
    with _object_table_writer(a.output, encode) as emit:
        for key, obj in _objects(a.features):
            rows, cols = _native._feature_shape(obj)
            if not rows or cols != model.dim:
                print(f"Skipping empty or incompatible features for {key}", file=sys.stderr)
                continue
            emit(key, _native._ubm_posteriors(model, obj, a.n, a.min_post))
            done += 1
    return 0 if done else 1


@_command
def gmm_global_to_fgmm():
    p = _parser("gmm-global-to-fgmm")
    _binary(p)
    p.add_argument("model")
    p.add_argument("output")
    a = _args(p, "binary")
    _write(a.output, _native._full_gmm_bytes(_model(a.model), a.binary == "true"))
    return 0


@_command
def ivector_extractor_init():
    p = _parser("ivector-extractor-init")
    _binary(p)
    _bool(p, "use-weights", True)
    p.add_argument("--ivector-dim", type=int, default=400)
    p.add_argument("--num-iters", type=int, default=2)
    p.add_argument("gmm")
    p.add_argument("output")
    a = _args(p, "binary", "use-weights")
    if a.use_weights == "true":
        p.error("the online extractor implements fixed weights (--use-weights=false)")
    with _input(a.gmm) as stream:
        model = _native._IvectorExtractor.initialize(stream.read(), a.ivector_dim)
    _write(a.output, model.bytes(a.binary == "true"))
    return 0


def _extractor(path):
    return _read(path, _native._IvectorExtractor.read)


@_command
def ivector_extractor_acc_stats():
    p = _parser("ivector-extractor-acc-stats")
    _binary(p)
    _bool(p, "compute-auxf", True)
    _bool(p, "update-variances", True)
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--num-threads-total", type=int)
    p.add_argument("--num-samples-for-weights", type=int, default=10)
    p.add_argument("--cache-size", type=int, default=100)
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("posteriors")
    p.add_argument("output")
    a = _args(p, "binary", "compute-auxf", "update-variances")
    model = _extractor(a.model)
    if a.num_threads <= 0 or a.cache_size <= 0 or a.num_samples_for_weights <= 1:
        p.error("invalid accumulation options")
    stats = [_native._IvectorStats(model, a.update_variances == "true") for _ in range(a.num_threads)]
    done = 0
    with _lookup_table(a.posteriors, iter_posteriors, _posterior) as get, ThreadPoolExecutor(a.num_threads) as pool:
        batch = []
        for key, obj in _objects(a.features):
            post = get(key)
            if post is None:
                print(f"No posteriors for {key}", file=sys.stderr)
                continue
            batch.append(pool.submit(stats[len(batch)].accumulate, model, obj, post, a.compute_auxf == "true"))
            if len(batch) == len(stats):
                done += sum(task.result() for task in batch)
                batch.clear()
        done += sum(task.result() for task in batch)
    for other in stats[1:]:
        stats[0].merge(other)
    _write(a.output, stats[0].bytes(a.binary == "true"))
    return 0 if done else 1


@_command
def ivector_extractor_sum_accs():
    p = _parser("ivector-extractor-sum-accs")
    _binary(p)
    _bool(p, "parallel")
    p.add_argument("inputs", nargs="+")
    p.add_argument("output")
    a = _args(p, "binary", "parallel")
    result = None
    with ExitStack() as stack:
        if a.parallel == "true":
            # Start every producer before reading the first result, as required by run.pl.
            inputs = [stack.enter_context(_input(name)) for name in a.inputs]
            parts = (_native._IvectorStats.read(stream.read()) for stream in inputs)
        else:
            parts = (_read(name, _native._IvectorStats.read) for name in a.inputs)
        for stats in parts:
            if result is None:
                result = stats
            else:
                result.merge(stats)
    _write(a.output, result.bytes(a.binary == "true"))
    return 0


@_command
def ivector_extractor_est():
    p = _parser("ivector-extractor-est")
    _binary(p)
    _bool(p, "diagonalize", True)
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--gaussian-min-count", type=float, default=100.)
    p.add_argument("--variance-floor-factor", type=float, default=.1)
    p.add_argument("model")
    p.add_argument("stats")
    p.add_argument("output")
    a = _args(p, "binary", "diagonalize")
    if a.num_threads <= 0:
        p.error("num-threads must be positive")
    stats = _read(a.stats, _native._IvectorStats.read)
    model = stats.estimate(_extractor(a.model), a.gaussian_min_count,
                           a.variance_floor_factor, a.diagonalize == "true")
    _write(a.output, model.bytes(a.binary == "true"))
    return 0


def _parse_file(p, name):
    return p.parse_args(shlex.split(Path(name).read_text(), comments=True) if name else [])


def _online_cmvn(name, global_stats):
    p = argparse.ArgumentParser(prog="online CMVN settings")
    p.add_argument("--cmn-window", type=int, default=600)
    p.add_argument("--speaker-frames", type=int, default=600)
    p.add_argument("--global-frames", type=int, default=200)
    _bool(p, "norm-means", True)
    _bool(p, "norm-vars")
    p.add_argument("--skip-dims", default="")
    a = _parse_file(p, name)
    return _native._OnlineCmvn(global_stats, a.cmn_window, a.speaker_frames, a.global_frames,
                               a.norm_means == "true", a.norm_vars == "true",
                               [int(i) for i in a.skip_dims.split(":")] if a.skip_dims else [])


@_command
def ivector_extract_online2():
    p = _parser("ivector-extract-online2")
    for name in ("lda-matrix", "global-cmvn-stats", "diag-ubm", "ivector-extractor",
                 "cmvn-config", "splice-config"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--frame-weights-rspecifier")
    for name, default in [("num-threads", 8), ("length-tolerance", 0), ("ivector-period", 10),
                          ("num-gselect", 5), ("max-remembered-frames", 1000)]:
        p.add_argument("--" + name, type=int, default=default)
    for name, default in [("min-post", .025), ("posterior-scale", .1), ("max-count", 0.)]:
        p.add_argument("--" + name, type=float, default=default)
    flags = ("online-cmvn-iextractor", "repeat", "greedy-ivector-extractor", "use-most-recent-ivector")
    for name in flags:
        _bool(p, name, name == "use-most-recent-ivector")
    p.add_argument("spk2utt")
    p.add_argument("features")
    p.add_argument("output")
    a = _args(p, *flags)
    splice = argparse.ArgumentParser(prog="online splice settings")
    splice.add_argument("--left-context", type=int, default=4)
    splice.add_argument("--right-context", type=int, default=4)
    sp = _parse_file(splice, a.splice_config)
    model = _extractor(a.ivector_extractor)
    ubm = _model(a.diag_ubm)
    with closing(_Locations()) as loc:
        transform = _native._decode_feature_matrix(loc.get(a.lda_matrix))
        global_stats = loc.get(a.global_cmvn_stats)
    dim = _native._feature_shape(global_stats)[1] - 1
    cmvn = _online_cmvn(a.cmvn_config, global_stats)
    def project(obj):
        rows = _native._decode_feature_matrix(obj)
        spliced = _native.splice_frames(rows, sp.left_context, sp.right_context)
        return _native._encode_feature_matrix(_native.transform_frames(spliced, transform), False, False, 1)
    done = 0
    with ExitStack() as stack:
        get = stack.enter_context(_features(a.features))
        get_weights = _get(stack, a.frame_weights_rspecifier, _float_vector) if a.frame_weights_rspecifier else None
        emit = stack.enter_context(matrix_writer(a.output))
        for _, utterances in _transcripts(a.spk2utt):
            cmvn.reset_speaker()
            state = _native._OnlineIvectorStats(model)
            for key in utterances:
                obj = get(key)
                if obj is None:
                    print(f"No features for {key}", file=sys.stderr)
                    continue
                n, cols = _native._feature_shape(obj)
                if not n:
                    continue
                weights = None
                if get_weights:
                    vector = get_weights(key)
                    if vector is None or abs(len(vector.values()) - n) > a.length_tolerance:
                        print(f"Missing or incompatible frame weights for {key}", file=sys.stderr)
                        continue
                    weights = vector.values()[:n]
                    weights.extend([0.] * (n-len(weights)))
                if cols == dim + 3:
                    obj = _native._select_feats(obj, list(range(dim)))
                normalized = project(cmvn.apply(obj, True))
                cmvn.limit_speaker(a.max_remembered_frames)
                feats = normalized if a.online_cmvn_iextractor == "true" else project(obj)
                rows = state.extract(model, ubm, normalized, feats, a.ivector_period, a.num_gselect,
                                     a.min_post, a.posterior_scale, a.max_count, a.max_remembered_frames,
                                     a.repeat == "true", a.greedy_ivector_extractor == "true", weights)
                emit(key, rows)
                done += 1
    return 0 if done else 1
