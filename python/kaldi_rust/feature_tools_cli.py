"""Kaldi frame selection, frame concatenation, and matrix commands."""
import argparse
from contextlib import closing, ExitStack
from functools import wraps
from itertools import chain
import shlex
import sys

from . import _native
from .align_cli import _features
from .cli import _config_args
from .feature_cli import _Locations, _matrix_archive_writer, _objects, _output, _text_matrix


def _command(function):
    @wraps(function)
    def run():
        try:
            return function()
        except (ValueError, OSError, OverflowError) as exc:
            print(f"{function.__name__.replace('_', '-')}: {exc}", file=sys.stderr)
            return 1
    return run


def _parser(name):
    parser = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--print-args", choices=("true", "false"), default="true")
    return parser


def _args(parser, *booleans):
    options = {"--" + flag for flag in (*booleans, "print-args")}
    argv = _config_args(sys.argv[1:])
    args = parser.parse_args([arg + "=true" if arg in options else arg for arg in argv])
    if args.print_args == "true":
        print(shlex.join([parser.prog, *sys.argv[1:]]), file=sys.stderr)
    return args


def _binary(parser):
    parser.add_argument("--binary", choices=("true", "false"), default="true")


def _source_output(parser):
    parser.add_argument("source")
    parser.add_argument("output")


def _is_table(name):
    kind, colon, _ = name.partition(":")
    return bool(colon and kind.split(",")[0] in {"ark", "scp"})


def _write_file(filename, obj, binary):
    with _output(filename) as stream:
        stream.write(obj if binary == "true" else _text_matrix(obj))


def _map(args, transform, *, single=False):
    if single and not _is_table(args.source):
        if _is_table(args.output):
            raise ValueError("cannot mix a standalone matrix and a table")
        with closing(_Locations()) as locations:
            result = transform(locations.get(args.source))
        if result is None:
            raise ValueError("empty input matrix")
        _write_file(args.output, result, args.binary)
        return 0
    done = 0
    with _matrix_archive_writer(args.output) as write:
        for key, obj in _objects(args.source):
            result = transform(obj)
            if result is None:
                print(f"Skipping {key}: no output frames", file=sys.stderr)
                continue
            write(key, result)
            done += 1
    return 0 if done else 1


@_command
def copy_matrix():
    p = _parser("copy-matrix")
    _binary(p)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--apply-power", type=float, default=1.0)
    transforms = ("log", "exp", "softmax-per-row")
    for name in transforms:
        p.add_argument("--apply-" + name, choices=("true", "false"), default="false")
    _source_output(p)
    args = _args(p, "binary", *("apply-" + name for name in transforms))
    enabled = [name for name in transforms if getattr(args, "apply_" + name.replace("-", "_")) == "true"]
    if len(enabled) > 1:
        p.error("only one of log, exp and softmax can be enabled")
    mode = enabled[0].split("-")[0] if enabled else "copy"
    return _map(args, lambda obj: _native._copy_matrix(obj, args.scale, mode, args.apply_power),
                single=True)


@_command
def matrix_dim():
    p = _parser("matrix-dim")
    p.add_argument("source")
    args = _args(p)
    if _is_table(args.source):
        done = 0
        for key, obj in _objects(args.source):
            print(key, *_native._feature_shape(obj), sep="\t")
            done += 1
        return 0 if done else 1
    with closing(_Locations()) as locations:
        print(*_native._feature_shape(locations.get(args.source)), sep="\t")
    return 0


def _columns(selection, dimension):
    columns = []
    for token in selection.split(","):
        first, dash, last = token.partition("-")
        start = int(first)
        stop = int(last) if dash else start
        if dash and len(first) > len(last):
            # Kaldi's select-feats reads the range start from a substring
            # whose length is the width of the end field (e.g. 12-4 -> 1-4).
            start = int(first[:len(last)])
        if not (0 <= start < dimension and 0 <= stop < dimension):
            raise ValueError(f"selection {token} exceeds input dimension {dimension}")
        step = 1 if start <= stop else -1
        columns.extend(range(start, stop + step, step))
    return columns


@_command
def select_feats():
    p = _parser("select-feats")
    p.add_argument("selection")
    _source_output(p)
    args = _args(p)
    with closing(_objects(args.source)) as source:
        first = next(source, None)
        if first is None:
            return 0
        _, dim = _native._feature_shape(first[1])
        columns = _columns(args.selection, dim)
        with _matrix_archive_writer(args.output) as write:
            for key, obj in chain((first,), source):
                write(key, _native._select_feats(obj, columns))
    return 0


@_command
def shift_feats():
    p = _parser("shift-feats")
    _binary(p)
    p.add_argument("--shift", type=int, default=0)
    _source_output(p)
    args = _args(p, "binary")

    def shift(obj):
        if _native._feature_shape(obj)[0] > 0:
            return _native._shift_feats(obj, args.shift)
        return None

    return _map(args, shift, single=True)


@_command
def subsample_feats():
    p = _parser("subsample-feats")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--offset", type=int, default=0)
    _source_output(p)
    args = _args(p)
    if args.n == 0 or args.offset < 0:
        p.error("subsampling requires a nonzero factor and a nonnegative offset")
    return _map(args, lambda obj: _native._subsample_feats(obj, args.n, args.offset))


@_command
def add_deltas_sdc():
    p = _parser("add-deltas-sdc")
    p.add_argument("--truncate", type=int, default=0)
    p.add_argument("--delta-window", type=int, default=1)
    p.add_argument("--num-blocks", type=int, default=7)
    p.add_argument("--block-shift", type=int, default=3)
    _source_output(p)
    args = _args(p)

    def sdc(obj):
        if _native._feature_shape(obj)[0] > 0:
            return _native._shifted_deltas(obj, args.delta_window, args.num_blocks,
                                          args.block_shift, args.truncate)
        return None

    _map(args, sdc)
    return 0  # Kaldi accepts empty input for add-deltas-sdc.


def _multiple_inputs(p):
    _binary(p)
    p.add_argument("inputs", nargs="+")
    p.add_argument("output")
    args = _args(p, "binary")
    if len(args.inputs) < 2:
        p.error("at least two input matrices are required")
    return args


@_command
def paste_feats():
    p = _parser("paste-feats")
    p.add_argument("--length-tolerance", type=int, default=0)
    args = _multiple_inputs(p)
    done = 0
    with ExitStack() as stack:
        if not _is_table(args.inputs[0]):
            locations = stack.enter_context(closing(_Locations()))
            inputs = [locations.get(path) for path in args.inputs]
            result = _native._paste_feats(inputs, args.length_tolerance)
            if result is None:
                return 1
            _write_file(args.output, result, args.binary)
            return 0
        readers = [stack.enter_context(_features(spec)) for spec in args.inputs[1:]]
        write = stack.enter_context(_matrix_archive_writer(args.output))
        for key, obj in _objects(args.inputs[0]):
            parts = [get(key) for get in readers]
            if None in parts:
                print(f"Skipping {key}: missing input", file=sys.stderr)
                continue
            result = _native._paste_feats([obj, *parts], args.length_tolerance)
            if result is None:
                print(f"Skipping {key}: inconsistent or empty input lengths", file=sys.stderr)
                continue
            write(key, result)
            done += 1
    return 0 if done else -1


@_command
def concat_feats():
    args = _multiple_inputs(_parser("concat-feats"))
    with closing(_Locations()) as locations:
        parts = [locations.get(name) for name in args.inputs]
    _write_file(args.output, _native._concat_feats(parts), args.binary)
    return 0
