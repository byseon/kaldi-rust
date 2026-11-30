"""Copy, scale, and sum Kaldi speaker vectors, per-frame weights, and alignments."""
import struct
import sys
from contextlib import closing, ExitStack
from functools import partial

from . import _native
from .align_cli import _lookup_table
from .feature_cli import _Locations, _bracket_content, _object_table_writer, _objects, _output, _read_exact
from .feature_tools_cli import _args, _command, _is_table, _parser, _source_output
from .phone_cli import iter_alignments


def _start(stream):
    first = stream.read(1)
    while first and first.isspace():
        first = stream.read(1)
    return first


def _length(stream):
    marker, count = struct.unpack("<Bi", _read_exact(stream, 5))
    if marker != 4 or count < 0:
        raise ValueError("invalid vector dimension")
    return count


def _float_vector(stream):
    first = _start(stream)
    if first == b"[":
        content = _bracket_content(stream)
        if b"\n" in content or b"\r" in content:
            raise ValueError("newline inside a floating-point vector")
        return _native._FloatVector([float(v) for v in content.split()])
    tag = first + _read_exact(stream, 4)
    if tag not in (b"\0BFV ", b"\0BDV "):
        raise ValueError("expected a Kaldi FV or DV vector")
    width = 4 if tag == b"\0BFV " else 8
    return _native._FloatVector.from_payload(_read_exact(stream, width * _length(stream)), width)


def _encode_float(vector, text):
    if text:
        return (" [ " + "".join(f"{v:.7g} " for v in vector.values()) + "]\n").encode()
    return vector.binary()


def _integer_file(stream):
    first = _start(stream)
    if first == b"[":
        return [int(v) for v in _bracket_content(stream).split()]
    if first + _read_exact(stream, 1) != b"\0B":
        raise ValueError("invalid standalone integer vector")
    return [v for v, in struct.iter_unpack("<i", _read_exact(stream, 4 * _length(stream)))]


def _write(filename, obj):
    with _output(filename) as stream:
        stream.write(obj)


def _copy(name):
    p = _parser(name)
    p.add_argument("--binary", choices=("true", "false"),
                   default="false" if name == "vector-scale" else "true")
    if name != "copy-int-vector":
        p.add_argument("--scale", type=float, default=1.)
    if name == "copy-vector":
        p.add_argument("--change-dim", "--change_dim", type=int, default=-1)
    _source_output(p)
    args = _args(p, "binary")
    table = _is_table(args.source)
    if table != _is_table(args.output):
        p.error("cannot mix tables and single files")
    is_int = name == "copy-int-vector"
    read = _integer_file if is_int else _float_vector
    encode = partial(_native._integer_vector_bytes, table=table) if is_int else _encode_float
    if not table:
        with closing(_Locations(read)) as locations:
            vec = locations.get(args.source)
        if not is_int:
            # Native copy-vector only applies --scale in table mode.
            scale = args.scale if name == "vector-scale" else 1.0
            vec.resize_scale(getattr(args, "change_dim", -1), scale)
        _write(args.output, encode(vec, text=args.binary == "false"))
        return 0
    source = iter_alignments(args.source) if is_int else _objects(args.source, read)
    count = 0
    with _object_table_writer(args.output, lambda obj, text: encode(obj, text=text)) as write:
        for key, vec in source:
            if not is_int:
                vec.resize_scale(getattr(args, "change_dim", -1), args.scale)
            write(key, vec)
            count += 1
    return 0 if count > 0 or name == "vector-scale" else 1


@_command
def copy_vector():
    return _copy("copy-vector")


@_command
def copy_int_vector():
    return _copy("copy-int-vector")


@_command
def vector_scale():
    return _copy("vector-scale")


def _sum_tables(args):
    count = missing = 0
    with ExitStack() as stack:
        vectors = partial(_objects, read_object=_float_vector)
        lookups = [stack.enter_context(_lookup_table(src, vectors, _float_vector)) for src in args.inputs[1:]]
        write = stack.enter_context(_object_table_writer(args.output, _encode_float))
        for key, vec in vectors(args.inputs[0]):
            for get in lookups:
                other = get(key)
                if other is None:
                    print(f"Missing vector for {key}", file=sys.stderr)
                    missing += 1
                elif not vec.add(other, False):
                    print(f"Dimension mismatch for {key}", file=sys.stderr)
            write(key, vec)
            count += 1
    return 0 if count and missing * 2 < count else 1


@_command
def vector_sum():
    p = _parser("vector-sum")
    p.add_argument("--average", choices=("true", "false"), default="false")
    p.add_argument("--binary", choices=("true", "false"), default="false")
    p.add_argument("inputs", nargs="+")
    p.add_argument("output")
    args = _args(p, "average", "binary")
    if _is_table(args.output):
        if not all(_is_table(src) for src in args.inputs):
            p.error("table output requires table inputs")
        return _sum_tables(args)
    if len(args.inputs) == 1 and _is_table(args.inputs[0]):
        acc = _native._VectorAccumulator()
        count = errors = 0
        for key, vec in _objects(args.inputs[0], _float_vector):
            if acc.accumulate(vec):
                count += 1
            else:
                print(f"Skipping zero-length or inconsistent vector for {key}", file=sys.stderr)
                errors += 1
        result = acc.result(args.average == "true")
        status = 0 if count > errors else 1
    else:
        if any(_is_table(src) for src in args.inputs):
            p.error("standalone sums require standalone inputs or one input table")
        result = _native._FloatVector([])
        with closing(_Locations(_float_vector)) as locations:
            for src in args.inputs:
                if not result.add(locations.get(src), True):
                    raise ValueError(f"input vector {src} is shorter than the accumulated sum")
        status = 0
    _write(args.output, _encode_float(result, args.binary == "false"))
    return status
