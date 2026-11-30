"""Transform, combine, and re-index Kaldi per-frame sparse posteriors."""
from contextlib import closing
from functools import partial
import sys

from . import _native
from .align_cli import _lookup_table
from .cli import _input
from .feature_cli import _Locations, _object_table_writer, _objects
from .feature_tools_cli import _args, _command, _is_table, _parser, _source_output
from .posterior_cli import _read, encode, iter_posteriors
from .pronunciation_cli import _cost
from .vector_tools_cli import _encode_float, _float_vector


def _transform(args, process, encoder=encode):
    count = 0
    with _object_table_writer(args.output, encoder) as write:
        for key, post in iter_posteriors(args.source):
            result = process(key, post)
            if result is None:
                print(f"Skipping {key}: missing or mismatched inputs", file=sys.stderr)
                continue
            write(key, result)
            count += 1
    return 0 if count else 1


@_command
def copy_post():
    p = _parser("copy-post")
    p.add_argument("--scale", type=float, default=1.0)
    _source_output(p)
    args = _args(p)
    return _transform(args, lambda key, post: _native._scale_post(post, args.scale))


@_command
def scale_post():
    p = _parser("scale-post")
    p.add_argument("source")
    p.add_argument("scale")
    p.add_argument("output")
    args = _args(p)
    if not _is_table(args.scale):
        scale = float(args.scale)
        return _transform(args, lambda key, post: _native._scale_post(post, scale))
    with _lookup_table(args.scale, partial(_objects, read_object=_cost), _cost) as get:
        def scale_for_key(key, post):
            scale = get(key)
            return None if scale is None else _native._scale_post(post, scale)

        return _transform(args, scale_for_key)


@_command
def post_to_weights():
    p = _parser("post-to-weights")
    _source_output(p)
    args = _args(p)
    def weights(key, post):
        return _native._FloatVector(_native._post_weights(post))
    return _transform(args, weights, _encode_float)


def _convert(phones):
    p = _parser("post-to-phone-post" if phones else "post-to-pdf-post")
    if phones:
        p.add_argument("--transition-id-counts")
    p.add_argument("model")
    _source_output(p)
    args = _args(p)
    with _input(args.model) as stream:
        model = stream.read()
    if not model.startswith(b"\0B"):
        model = _native.copy_transition_model(model, True)
    model = _native.TransitionModel(model)
    if phones and args.transition_id_counts:
        with closing(_Locations(_float_vector)) as locations:
            counts = locations.get(args.transition_id_counts).values()
        _, pdfs, tids, _ = model.info()
        if len(counts) != tids + 1:
            raise ValueError(f"expected {tids + 1} transition counts, got {len(counts)}")
        mapper = _native._PdfPhoneMapper(model, pdfs, counts)
        convert = mapper.convert
    else:
        convert = partial(_native._map_transition_post, model, phones=phones)
    status = _transform(args, lambda key, post: convert(post))
    return status if phones else 0


@_command
def post_to_pdf_post():
    return _convert(False)


@_command
def post_to_phone_post():
    return _convert(True)


@_command
def weight_post():
    p = _parser("weight-post")
    p.add_argument("--length-tolerance", type=int, default=2)
    p.add_argument("source")
    p.add_argument("weights")
    p.add_argument("output")
    args = _args(p)
    with _lookup_table(args.weights, partial(_objects, read_object=_float_vector), _float_vector) as get:
        def weight(key, post):
            weights = get(key)
            return (None if weights is None else
                    _native._weight_post(post, weights.values(), args.length_tolerance))
        return _transform(args, weight)


@_command
def sum_post():
    p = _parser("sum-post")
    p.add_argument("--scale1", type=float, default=1.)
    p.add_argument("--scale2", type=float, default=1.)
    p.add_argument("--merge", choices=("true", "false"), default="true")
    p.add_argument("--drop-frames", "--zero-if-disjoint", choices=("true", "false"), default="false")
    p.add_argument("source")
    p.add_argument("other")
    p.add_argument("output")
    args = _args(p, "merge", "drop-frames", "zero-if-disjoint")
    with _lookup_table(args.other, iter_posteriors, _read) as get:
        def combine(key, post):
            other = get(key)
            return None if other is None else _native._sum_post(
                post, other, args.scale1, args.scale2, args.merge == "true", args.drop_frames == "true")
        return _transform(args, combine)
