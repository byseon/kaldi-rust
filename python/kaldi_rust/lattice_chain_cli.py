"""Compact lattice preparation for chain supervision."""
import argparse
import math
import sys

from . import _native
from .cli import _input
from .align_cli import _writer
from .lattice_cli import encode_lattice, iter_lattices


def _tables(parser):
    parser.add_argument("input")
    parser.add_argument("output")
    return parser.parse_args()


def prune():
    parser = argparse.ArgumentParser(prog="lattice-prune")
    parser.add_argument("--beam", type=float, default=10.)
    parser.add_argument("--acoustic-scale", type=float, default=1.)
    parser.add_argument("--inv-acoustic-scale", type=float, default=1.)
    args = _tables(parser)
    if args.acoustic_scale != 1 and args.inv_acoustic_scale != 1:
        parser.error("choose one acoustic scale")
    if not all(math.isfinite(x) and x != 0 for x in (args.acoustic_scale, args.inv_acoustic_scale)):
        parser.error("expected finite nonzero scales")
    scale = args.acoustic_scale / args.inv_acoustic_scale
    count = 0
    with _writer(args.output) as (emit, text):
        for key, lattice in iter_lattices(args.input):
            emit(key, encode_lattice(lattice.compacted().pruned(args.beam, scale), text))
            count += 1
    return 0 if count else 1


def one_best():
    parser = argparse.ArgumentParser(prog="lattice-1best")
    parser.add_argument("--lm-scale", type=float, default=1.)
    parser.add_argument("--acoustic-scale", type=float, default=1.)
    parser.add_argument("--word-ins-penalty", type=float, default=0.)
    args = _tables(parser)
    if not all(math.isfinite(x) and x != 0 for x in (args.lm_scale, args.acoustic_scale)):
        parser.error("expected finite nonzero scales")
    count = 0
    with _writer(args.output) as (emit, text):
        for key, lattice in iter_lattices(args.input):
            try:
                best = lattice.one_best_lattice(args.acoustic_scale, args.lm_scale, args.word_ins_penalty)
            except ValueError as exc:
                if str(exc) != "lattice has no accepting path":
                    raise
                print(f"{key}: {exc}", file=sys.stderr)
                continue
            emit(key, encode_lattice(best, text))
            count += 1
    return 0 if count else 1


def align_phones():
    parser = argparse.ArgumentParser(prog="lattice-align-phones")
    for option, default in (("reorder", "true"), ("replace-output-symbols", "false"),
                            ("remove-epsilon", "true"), ("output-error-lats", "true")):
        parser.add_argument("--" + option, choices=("true", "false"), default=default)
    parser.add_argument("model")
    args = _tables(parser)
    with _input(args.model) as source:
        model = _native.TransitionModel(source.read())
    done = errors = 0
    with _writer(args.output) as (emit, text):
        for key, lattice in iter_lattices(args.input):
            aligned, valid = lattice.align_phones(model, args.reorder == "true",
                                                  args.replace_output_symbols == "true",
                                                  args.remove_epsilon == "true")
            if valid:
                done += 1
            else:
                errors += 1
                print(f"{key}: incomplete phone alignment", file=sys.stderr)
            if valid or args.output_error_lats == "true":
                emit(key, encode_lattice(aligned, text))
    return 0 if done > errors else 1
