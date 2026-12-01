"""nnet3-chain-train and nnet3-chain-train2 for supported TDNN models."""
import argparse
import contextlib
import math
import json
import os
import tempfile
from pathlib import Path
import sys

from . import ChainTdnn, _native
from .chain_examples import iter_chain_batches, read_chain_batch
from .chain_training import load_denominator
from .cli import _input, _records, _specifier
from .feature_cli import _output
from .training_device import add_device_arguments, configure_device, device_request


def _publish_output(name, data):
    if name == "-" or name.lstrip().startswith("|"):
        with _output(name) as stream:
            stream.write(data)
        return
    path = Path(name)
    if path.exists() and not path.is_file():
        with path.open("wb") as stream:
            stream.write(data)
        return
    # Keep previous checkpoints and concurrent readers intact on a failed write.
    staged = tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False)
    try:
        with staged:
            staged.write(data)
        os.replace(staged.name, path)
    finally:
        Path(staged.name).unlink(missing_ok=True)


def _scp_batches(records):
    for key, location in records:
        filename, separator, offset = location.rpartition(":")
        if separator and offset.isascii() and offset.isdecimal():
            with open(filename, "rb") as archive:
                archive.seek(int(offset))
                yield read_chain_batch(archive, key)
        else:
            with _input(location) as archive:
                yield read_chain_batch(archive, key)


def _batches(spec):
    kind = spec.partition(":")[0].split(",")[0]
    source, _ = _specifier(spec, kind, {"s", "cs", "o"})
    with _input(source) as stream:
        if kind == "ark":
            yield from iter_chain_batches(stream)
        elif kind == "scp":
            yield from _scp_batches(_records(stream))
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
    parser.add_argument("--optimizer", choices=("kaldi", "sgd", "natural-gradient"), default="kaldi",
                        help="stacked TDNN training supports online natural gradient and plain SGD")
    parser.add_argument("--learning-rate", type=float,
                        help="stacked-network base learning rate; defaults to each component's stored rate")
    parser.add_argument("--binary", choices=("true", "false"), default="true")
    add_device_arguments(parser)
    parser.add_argument("--srand", type=int, default=0)
    parser.add_argument("--print-interval", type=int, default=100)
    parser.add_argument("--max-param-change", type=float, default=2.0)
    parser.add_argument("--leaky-hmm-coefficient", type=float, default=1e-5)
    parser.add_argument("--out-of-range-regularize", type=float, default=0.01)
    parser.add_argument("--l2-regularize", type=float, default=0.0)
    parser.add_argument("--apply-deriv-weights", choices=("true", "false"), default="true")
    for flag in ("xent-regularize", "momentum", "backstitch-training-scale"):
        parser.add_argument(f"--{flag}", type=float, default=0.0)
    parser.add_argument("--read-cache", type=Path, help="warm the Rust SGD training schedule cache")
    parser.add_argument("--write-cache", type=Path, help="save training scheduling requests for subsequent stacked-network jobs")
    parser.add_argument("--l2-regularize-factor", type=float, default=1.)
    parser.add_argument("model_in")
    parser.add_argument("denominator", type=Path, help="directory of language den.fst files" if train2 else "denominator FST")
    parser.add_argument("examples", help="Kaldi ark or scp rspecifier")
    parser.add_argument("model_out")
    args = parser.parse_args(argv)
    if args.momentum or args.backstitch_training_scale:
        parser.error("nonzero momentum and backstitch training are unsupported")
    if (not 0 <= args.leaky_hmm_coefficient < 1 or args.print_interval < 1 or not 0 <= args.srand <= 0xffffffff
            or any(not math.isfinite(x) or x < 0 for x in (args.max_param_change, args.out_of_range_regularize, args.l2_regularize, args.xent_regularize, args.l2_regularize_factor))):
        parser.error("invalid numeric chain training option")
    request = device_request(parser, args, stacked=args.optimizer != "kaldi")
    with _input(args.model_in) as stream:
        data = stream.read()
    optimizer = args.optimizer
    if optimizer == "kaldi":
        try:
            net = ChainTdnn.from_bytes(data)
        except ValueError:
            if not data.startswith(b"\0B<Nnet3>"):
                raise
            optimizer = "natural-gradient"
    stacked = optimizer != "kaldi"
    if stacked:
        net = _native._FeedForwardNnet(data)
        if optimizer == "natural-gradient":
            net.enable_natural_gradient(args.srand)
        if args.binary == "false":
            parser.error("the stacked-network trainer writes binary raw models")
    if args.learning_rate is not None and (not stacked or not math.isfinite(args.learning_rate) or args.learning_rate < 0.):
        parser.error("--learning-rate requires a stacked optimizer and a finite nonnegative value")
    if not stacked and (args.xent_regularize or args.read_cache or args.write_cache):
        parser.error("xent regularization and request caching require a stacked model")
    if stacked and request.mode == "yes":
        parser.error("the stacked-network trainer is CPU-only")
    configure_device(net, request, stacked=stacked)
    if args.read_cache:
        with args.read_cache.open() as stream:
            cache = json.load(stream)
        if not isinstance(cache, dict) or cache.get("format") != "kaldi-rust-sgd-requests-v1":
            raise ValueError("expected a Rust SGD scheduling request cache")
        net.warm_requests([(outputs, centers) for outputs, centers in cache["requests"]])
    denominators = {}
    aux_total = 0.0
    trials = _regularizer_trials(args.srand)
    total = weight = phase_total = phase_weight = 0.0
    minibatches = 0
    with contextlib.closing(_batches(args.examples)) as batches:
        for batch in batches:
            lang = _language(batch.key) if train2 else None
            node = f"output-{lang}" if train2 else batch.output_name
            if (not stacked and node != net.output_name) or (train2 and batch.output_name not in ("output", node)):
                raise ValueError(f"chain example {batch.key} requires network output {node}")
            if batch.num_pdfs != net.num_pdfs:
                raise ValueError(f"network and supervision pdf dimensions differ at {batch.key}")
            if lang not in denominators:
                source = args.denominator / f"{lang}.den.fst" if train2 else args.denominator
                denominators[lang] = load_denominator(source.read_bytes(), net.num_pdfs, args.leaky_hmm_coefficient)
            den = denominators[lang]
            weights = batch.deriv_weights if args.apply_deriv_weights == "true" else []
            scale = 2 * args.out_of_range_regularize if next(trials) else 0.0
            if optimizer == "natural-gradient":
                scale = args.out_of_range_regularize
            frames = sum(len(rows) for rows in batch.output_rows)
            if stacked:
                mean, aux = net.train_minibatch_sgd(
                    batch.features, batch.ivectors, batch.output_rows, batch.numerator, den, node,
                    weights, batch.weight, args.xent_regularize, args.max_param_change,
                    args.l2_regularize, scale, args.learning_rate, args.l2_regularize_factor)
                aux_total += aux * frames
            else:
                if batch.ivectors:
                    raise ValueError("the basic trainer does not accept i-vectors; stacked models require --optimizer=sgd")
                mean = net.train_minibatch(batch.features, batch.numerator, den, batch.output_rows, weights,
                                           batch.weight, args.max_param_change, scale, args.l2_regularize)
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
    _publish_output(args.model_out, net.to_bytes() if stacked else net.to_bytes(args.binary == "true"))
    if stacked and args.xent_regularize:
        print(f"Auxiliary xent objective per frame = {aux_total / weight:.6g}", file=sys.stderr)
    if args.write_cache:
        cache = {"format": "kaldi-rust-sgd-requests-v1", "requests": net.cached_requests()}
        _publish_output(str(args.write_cache), json.dumps(cache).encode())
    print(f"Overall average objective function for '{node}' is {total / weight:.6g} over {weight:g} frames.", file=sys.stderr)
    print(f"log-prob-per-frame={total / weight:.6g}", file=sys.stderr)


def train_main(argv=None):
    _run(False, argv)


def train2_main(argv=None):
    _run(True, argv)
