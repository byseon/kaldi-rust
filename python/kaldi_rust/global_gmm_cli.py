"""Reference-format training and Gaussian-selection tables for diagonal UBMs."""
from contextlib import ExitStack
from functools import partial
import struct
import sys

from . import _native
from .align_cli import _lookup_table
from .cli import _input
from .feature_cli import _objects, _object_table_writer, _output, _read_exact
from .feature_tools_cli import _args, _binary, _command, _parser
from .posterior_cli import _INT, _size
from .vector_tools_cli import _float_vector


def _mle_options(p):
    p.add_argument("--min-variance", type=float, default=.001)
    p.add_argument("--min-gaussian-weight", type=float, default=.00001)
    p.add_argument("--min-gaussian-occupancy", type=float, default=10.)
    p.add_argument("--remove-low-count-gaussians", choices=("true", "false"), default="true")


def _mle(args):
    return (args.min_variance, args.min_gaussian_weight, args.min_gaussian_occupancy,
            args.remove_low_count_gaussians == "true")


def _read(name, read):
    with _input(name) as src:
        return read(src.read())


def _write(name, data):
    with _output(name) as dest:
        dest.write(data)


def _model(name):
    return _read(name, _native._read_global_gmm)


@_command
def gmm_global_init_from_feats():
    p = _parser("gmm-global-init-from-feats")
    _binary(p)
    _mle_options(p)
    for name, default in [("num-gauss", 100), ("num-gauss-init", 0), ("num-iters", 50),
                          ("num-frames", 200000), ("srand", 0), ("num-threads", 4)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("features")
    p.add_argument("output")
    args = _args(p, "binary", "remove-low-count-gaussians")
    sample = _native._UbmFrameSample(args.num_frames, args.srand & 0xffffffff)
    for _, obj in _objects(args.features):
        sample.add(obj)
    model = sample.train(args.num_gauss, max(args.num_gauss_init, 0), args.num_iters,
                         args.num_threads, *_mle(args))
    _write(args.output, _native._write_global_gmm(model, args.binary == "true"))
    return 0


def _gselect_object(stream):
    first = stream.read(1)
    if first == b"\0":
        if _read_exact(stream, 1) != b"B":
            raise ValueError("invalid Gaussian-selection header")
        rows = []
        for _ in range(_size(stream)):
            buf = _read_exact(stream, _INT.size * _size(stream))
            row = []
            for marker, index in _INT.iter_unpack(buf):
                if marker != 4 or index < 0:
                    raise ValueError("invalid Gaussian index")
                row.append(index)
            rows.append(row)
        return rows
    if first == b"\n":
        return []
    if not first:
        raise ValueError("missing Gaussian-selection table entry")
    fields = (first + stream.readline()).strip().split(b";")
    if fields.pop().strip():
        raise ValueError("missing Gaussian-selection frame terminator")
    return [[int(v) for v in row.split()] for row in fields]


def _encode_selection(rows, text):
    if text:
        return ("".join("".join(f"{i} " for i in row) + "; " for row in rows) + "\n").encode()
    data = bytearray(b"\0B" + _INT.pack(4, len(rows)))
    for row in rows:
        data.extend(_INT.pack(4, len(row)))
        for i in row:
            data.extend(_INT.pack(4, i))
    return data


def _get(stack, spec, read):
    return stack.enter_context(_lookup_table(spec, partial(_objects, read_object=read), read))


@_command
def gmm_gselect():
    p = _parser("gmm-gselect")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--gselect")
    p.add_argument("--write-likes")
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("output")
    args = _args(p)
    model = _model(args.model)
    if args.n <= 0:
        p.error("--n must be positive")
    done = 0
    with ExitStack() as stack:
        preselect = _get(stack, args.gselect, _gselect_object) if args.gselect else None
        emit = stack.enter_context(_object_table_writer(args.output, _encode_selection))
        if args.write_likes:
            emit_like = stack.enter_context(_object_table_writer(args.write_likes, lambda v, text:
                f"{v:.7g}\n".encode() if text else b"\0B" + struct.pack("<Bf", 4, v)))
        for key, obj in _objects(args.features):
            prior = preselect(key) if preselect else None
            if preselect and (prior is None or len(prior) != _native._feature_shape(obj)[0]):
                print(f"Missing or incompatible selection for {key}", file=sys.stderr)
                continue
            result, like = _native._gaussian_selection(model, obj, args.n, prior)
            emit(key, result)
            if args.write_likes:
                emit_like(key, like)
            done += 1
    return 0 if done else 1


def _full_update_flags(p, args):
    if set(args.update_flags) != set("mvw"):
        p.error("this command currently supports complete mean, variance and weight updates (--update-flags=mvw)")


@_command
def gmm_global_acc_stats():
    p = _parser("gmm-global-acc-stats")
    _binary(p)
    p.add_argument("--update-flags", default="mvw")
    p.add_argument("--gselect")
    p.add_argument("--weights")
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("output")
    args = _args(p, "binary")
    _full_update_flags(p, args)
    model = _model(args.model)
    stats = _native._GlobalGmmStats(model)
    done = 0
    with ExitStack() as stack:
        get_ids = _get(stack, args.gselect, _gselect_object) if args.gselect else None
        get_weights = _get(stack, args.weights, _float_vector) if args.weights else None
        for key, obj in _objects(args.features):
            ids = get_ids(key) if get_ids else None
            weights = get_weights(key) if get_weights else None
            if (get_ids and ids is None) or (get_weights and weights is None):
                print(f"Missing selection or weights for {key}", file=sys.stderr)
                continue
            if stats.accumulate(model, obj, ids, weights.values() if weights is not None else None):
                done += 1
            else:
                print(f"Selection or weights length differs for {key}", file=sys.stderr)
    _write(args.output, stats.bytes(args.binary == "true"))
    return 0 if done else 1


@_command
def gmm_global_sum_accs():
    p = _parser("gmm-global-sum-accs")
    _binary(p)
    p.add_argument("output")
    p.add_argument("inputs", nargs="+")
    args = _args(p, "binary")
    stats = _read(args.inputs[0], _native._GlobalGmmStats.read)
    for name in args.inputs[1:]:
        stats.merge(_read(name, _native._GlobalGmmStats.read))
    _write(args.output, stats.bytes(args.binary == "true"))
    return 0


@_command
def gmm_global_est():
    p = _parser("gmm-global-est")
    _binary(p)
    _mle_options(p)
    p.add_argument("--update-flags", default="mvw")
    p.add_argument("--mix-up", type=int, default=0)
    p.add_argument("--perturb-factor", type=float, default=.01)
    p.add_argument("model")
    p.add_argument("stats")
    p.add_argument("output")
    args = _args(p, "binary", "remove-low-count-gaussians")
    _full_update_flags(p, args)
    stats = _read(args.stats, _native._GlobalGmmStats.read)
    model = stats.estimate(_model(args.model), *_mle(args), args.mix_up, args.perturb_factor)
    _write(args.output, _native._write_global_gmm(model, args.binary == "true"))
    return 0
