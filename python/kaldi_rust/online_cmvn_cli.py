"""Online CMVN and PCA tools used by Kaldi's online i-vector recipes."""
import sys
from contextlib import closing, ExitStack

from . import _native
from .align_cli import _features
from .cli import _transcripts
from .feature_cli import _Locations, _matrix_archive_writer, _objects
from .feature_tools_cli import _args, _binary, _command, _is_table, _parser, _write_file
from .vector_tools_cli import _float_vector


def _bool(parser, name, default=False):
    parser.add_argument("--" + name, choices=("true", "false"), default=str(default).lower())


@_command
def apply_cmvn_online():
    p = _parser("apply-cmvn-online")
    p.add_argument("--spk2utt")
    p.add_argument("--cmn-window", type=int, default=600)
    p.add_argument("--speaker-frames", type=int, default=600)
    p.add_argument("--global-frames", type=int, default=200)
    p.add_argument("--skip-dims", default="")
    _bool(p, "norm-means", True)
    _bool(p, "norm-vars")
    p.add_argument("statistics")
    p.add_argument("features")
    p.add_argument("output")
    args = _args(p, "norm-means", "norm-vars")
    with closing(_Locations()) as locations:
        cmvn = _native._OnlineCmvn(locations.get(args.statistics), args.cmn_window,
                                   args.speaker_frames, args.global_frames,
                                   args.norm_means == "true", args.norm_vars == "true",
                                   [int(v) for v in args.skip_dims.split(":")] if args.skip_dims else [])
    done = 0
    with _matrix_archive_writer(args.output) as write:
        if args.spk2utt:
            with _features(args.features) as get:
                for _, utterances in _transcripts(args.spk2utt):
                    cmvn.reset_speaker()
                    for key in utterances:
                        obj = get(key)
                        if obj is None:
                            print(f"No features for {key}", file=sys.stderr)
                            continue
                        write(key, cmvn.apply(obj, True))
                        done += 1
        else:
            for key, obj in _objects(args.features):
                write(key, cmvn.apply(obj, False))
                done += 1
    return 0 if done else 1


def _sum_archives(args):
    done = missing = 0
    average = args.average == "true"
    scale1 = 1. / len(args.inputs) if average else args.scale1
    with ExitStack() as stack:
        write = stack.enter_context(_matrix_archive_writer(args.output))
        lookups = [stack.enter_context(_features(spec)) for spec in args.inputs[1:]]
        for key, first in _objects(args.inputs[0]):
            acc = _native._MatrixSum(False)
            acc.add(first, scale1, False)
            shape = _native._feature_shape(first)
            for index, get in enumerate(lookups):
                obj = get(key)
                if obj is None:
                    missing += 1
                    print(f"Missing matrix for {key}", file=sys.stderr)
                elif _native._feature_shape(obj) != shape:
                    print(f"Dimension mismatch for {key}", file=sys.stderr)
                else:
                    scale = scale1 if average else args.scale2 if index == 0 else 1.
                    acc.add(obj, scale, False)
            write(key, acc.result(1.))
            done += 1
    return 0 if done and missing * 2 < done else 1


@_command
def matrix_sum():
    p = _parser("matrix-sum")
    _binary(p)
    _bool(p, "average")
    p.add_argument("--scale1", type=float, default=1.)
    p.add_argument("--scale2", type=float, default=1.)
    p.add_argument("inputs", nargs="+")
    p.add_argument("output")
    args = _args(p, "average", "binary")
    if _is_table(args.output):
        if not all(_is_table(s) for s in args.inputs):
            p.error("table output requires table inputs")
        return _sum_archives(args)
    if args.scale1 != 1 or args.scale2 != 1:
        p.error("input scaling requires table output")
    if any(_is_table(s) for s in args.inputs):
        if len(args.inputs) != 1 or args.average == "true":
            p.error("table reduction requires one input and does not support --average")
        acc = _native._MatrixSum(True)
        done = errors = 0
        for key, obj in _objects(args.inputs[0]):
            if _native._feature_shape(obj)[0] and acc.add(obj, 1., False):
                done += 1
            else:
                print(f"Skipping empty or incompatible matrix for {key}", file=sys.stderr)
                errors += 1
        _write_file(args.output, acc.result(1.), args.binary)
        return 0 if done > errors else 1
    acc = _native._MatrixSum(False)
    with closing(_Locations()) as locations:
        for name in args.inputs:
            if not acc.add(locations.get(name), 1., True):
                raise ValueError(f"incompatible dimensions for {name}")
    _write_file(args.output, acc.result(1./len(args.inputs) if args.average == "true" else 1.), args.binary)
    return 0


@_command
def est_pca():
    p = _parser("est-pca")
    _binary(p)
    for name in ("read-vectors", "normalize-mean", "normalize-variance"):
        _bool(p, name)
    p.add_argument("--dim", type=int, default=-1)
    p.add_argument("--write-full-matrix")
    p.add_argument("features")
    p.add_argument("output")
    args = _args(p, "binary", "read-vectors", "normalize-mean", "normalize-variance")
    stats = _native._PcaStats()
    if args.read_vectors == "true":
        def vector_matrices():
            for key, vector in _objects(args.features, _float_vector):
                values = vector.values()
                yield key, _native._encode_feature_matrix([values] if values else [], False, False, 1)
        items = vector_matrices()
    else:
        items = _objects(args.features)
    for key, obj in items:
        if not stats.add(obj):
            print(f"Skipping empty or incompatible features for {key}", file=sys.stderr)
    reduced, full = stats.estimate(args.dim, args.normalize_mean == "true", args.normalize_variance == "true")
    if args.write_full_matrix:
        _write_file(args.write_full_matrix, full, args.binary)
    _write_file(args.output, reduced, args.binary)
    return 0
