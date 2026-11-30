"""CPU nnet3-chain-train and nnet3-chain-train2 for affine–ReLU–affine TDNNs."""
import argparse
import contextlib
import math
from pathlib import Path
import sys

from . import ChainTdnn
from .chain_examples import iter_chain_batches, read_chain_batch
from .chain_training import load_denominator
from .cli import _input, _records, _specifier


def _batches(spec):
    kind = spec.partition(":")[0].split(",")[0]
    source, _ = _specifier(spec, kind, {"s", "cs", "o"})
    with _input(source) as stream:
        if kind == "ark":
            yield from iter_chain_batches(stream)
        elif kind == "scp":
            for key, location in _records(stream):
                filename, separator, offset = location.rpartition(":")
                if separator and offset.isascii() and offset.isdecimal():
                    with open(filename, "rb") as archive:
                        archive.seek(int(offset))
                        yield read_chain_batch(archive, key)
                else:
                    with _input(location) as archive:
                        yield read_chain_batch(archive, key)
        else:
            raise ValueError("expected an ark or scp rspecifier for chain examples")


def _language(key):
    _, _, query = key.partition("?")
    for item in query.split("&"):
        name, separator, value = item.partition("=")
        if separator and name == "lang":
            if not value or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in value):
                raise ValueError(f"invalid language in chain example {key}")
            return value
    return "default"


def _regularizer_trials(seed):
    # The Darwin CPU reference draws from rand() in trainer construction, forward
    # ReLU stats, denominator diagnostics, the range-penalty trial and backprop
    # stats. Only the penalty's Bernoulli outcome affects these trainable weights.
    def draw():
        nonlocal seed
        seed = ((seed or 123459876) * 16807) % 2147483647
        return seed

    draw()
    while True:
        draw()
        draw()
        trial = draw() % 2 == 0
        draw()
        yield trial


def _run(train2, argv):
    prog = "nnet3-chain-train2" if train2 else "nnet3-chain-train"
    parser = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    parser.add_argument("--binary", choices=("true", "false"), default="true")
    parser.add_argument("--use-gpu", choices=("no", "optional", "yes", "wait"), default="no")
    parser.add_argument("--srand", type=int, default=0)
    parser.add_argument("--print-interval", type=int, default=100)
    parser.add_argument("--max-param-change", type=float, default=2.0)
    parser.add_argument("--leaky-hmm-coefficient", type=float, default=1e-5)
    parser.add_argument("--out-of-range-regularize", type=float, default=0.01)
    parser.add_argument("--l2-regularize", type=float, default=0.0)
    parser.add_argument("--apply-deriv-weights", choices=("true", "false"), default="true")
    for flag in ("xent-regularize", "momentum", "backstitch-training-scale"):
        parser.add_argument(f"--{flag}", type=float, default=0.0)
    parser.add_argument("model_in", type=Path)
    parser.add_argument("denominator", type=Path, help="directory of language den.fst files" if train2 else "denominator FST")
    parser.add_argument("examples", help="Kaldi ark or scp rspecifier")
    parser.add_argument("model_out", type=Path)
    args = parser.parse_args(argv)
    if args.use_gpu not in ("no", "optional"):
        parser.error("the affine–ReLU–affine trainer requires --use-gpu=no or optional")
    if any((args.xent_regularize, args.momentum, args.backstitch_training_scale)):
        parser.error("this trainer supports zero xent regularization, momentum and backstitch scale")
    if (not 0 <= args.leaky_hmm_coefficient < 1 or args.print_interval < 1 or args.srand < 0
            or any(not math.isfinite(x) or x < 0 for x in (args.max_param_change, args.out_of_range_regularize, args.l2_regularize))):
        parser.error("invalid numeric chain training option")
    net = ChainTdnn.load(args.model_in)
    den = None
    trials = _regularizer_trials(args.srand)
    total = weight = phase_total = phase_weight = 0.0
    minibatches = 0
    with contextlib.closing(_batches(args.examples)) as batches:
        for batch in batches:
            lang = _language(batch.key) if train2 else None
            node = f"output-{lang}" if train2 else batch.output_name
            if node != net.output_name or (train2 and batch.output_name not in ("output", node)):
                raise ValueError(f"chain example {batch.key} requires network output {node}, model has {net.output_name}")
            if batch.num_pdfs != net.num_pdfs:
                raise ValueError(f"network and supervision pdf dimensions differ at {batch.key}")
            if den is None:
                source = args.denominator / f"{lang}.den.fst" if train2 else args.denominator
                den = load_denominator(source.read_bytes(), net.num_pdfs, args.leaky_hmm_coefficient)
            weights = batch.deriv_weights if args.apply_deriv_weights == "true" else []
            scale = 2 * args.out_of_range_regularize if next(trials) else 0.0
            mean = net.train_minibatch(batch.features, batch.numerator, den, batch.output_rows, weights,
                                       batch.weight, args.max_param_change, scale, args.l2_regularize)
            frames = sum(len(rows) for rows in batch.output_rows)
            total += mean * frames
            weight += batch.weight * frames
            phase_total += mean * frames
            phase_weight += batch.weight * frames
            minibatches += 1
            if minibatches % args.print_interval == 0:
                print(f"Average objective function for '{node}' for minibatches {minibatches - args.print_interval}-{minibatches - 1} "
                      f"is {phase_total / phase_weight:.6g} over {phase_weight:g} frames.", file=sys.stderr)
                phase_total = phase_weight = 0.0
    if weight == 0:
        raise ValueError("empty chain training archive")
    net.save(args.model_out, binary=args.binary == "true")
    print(f"Overall average objective function for '{net.output_name}' is {total / weight:.6g} over {weight:g} frames.", file=sys.stderr)
    print(f"log-prob-per-frame={total / weight:.6g}", file=sys.stderr)


def train_main(argv=None):
    _run(False, argv)


def train2_main(argv=None):
    _run(True, argv)
