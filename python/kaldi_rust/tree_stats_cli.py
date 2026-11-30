"""Accumulate context-dependent Gaussian tree-building statistics."""
import sys

from . import _native
from .cli import _input, _records
from .feature_cli import _objects
from .phone_cli import iter_alignments
from .training_cli import _parser, _read, _write


def acc_tree_stats():
    p = _parser("acc-tree-stats")
    p.add_argument("--context-width", type=int, default=3)
    p.add_argument("--central-position", type=int, default=1)
    p.add_argument("--ci-phones", default="")
    p.add_argument("--var-floor", type=float, default=0.01)
    p.add_argument("--phone-map")
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("alignments")
    p.add_argument("output")
    args = p.parse_args()
    model = _native.TransitionModel(_read(args.model))
    mapping = {}
    if args.phone_map:
        with _input(args.phone_map) as stream:
            mapping = {int(k): int(v) for k, v in _records(stream)}
    independent = {int(x) for x in args.ci_phones.split(":")} if args.ci_phones else set()
    opts = _native.TreeStatsOptions(args.context_width, args.central_position, args.var_floor,
                                    independent, mapping)
    alignments = dict(iter_alignments(args.alignments))
    result = _native.TreeStats()
    done = 0
    for key, data in _objects(args.features):
        if key in alignments and opts.accumulate(result, model, data, alignments[key]):
            done += 1
        else:
            print(f"skipping missing or invalid alignment for {key}", file=sys.stderr)
    _write(args.output, result.bytes())
    return 0 if done else 1


def sum_tree_stats():
    p = _parser("sum-tree-stats")
    p.add_argument("output")
    p.add_argument("inputs", nargs="+")
    args = p.parse_args()
    result = _native.TreeStats()
    for name in args.inputs:
        result.merge_bytes(_read(name))
    _write(args.output, result.bytes())
