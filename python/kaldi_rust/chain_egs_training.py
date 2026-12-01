"""Train the affine–ReLU TDNN on unmerged Kaldi chain example archives."""
import argparse
import hashlib
from itertools import chain, islice
import json
import math
from pathlib import Path

from . import ChainTdnn
from .chain_examples import iter_chain_examples
from .chain_training import load_denominator, publish
from .training_device import add_device_arguments, configure_device, device_request


def train(args, work):
    def examples():
        return islice(chain.from_iterable(iter_chain_examples(p) for p in args.examples), args.limit)

    first = next(examples(), None)
    if first is None:
        raise ValueError("empty chain example archive")
    den_bytes = args.den_fst.read_bytes()
    den = load_denominator(den_bytes, first.num_pdfs, args.leaky_hmm_coefficient)
    net = (ChainTdnn.load(args.initial_model) if args.initial_model else
           ChainTdnn(len(first.features[0]), args.hidden_dim, first.num_pdfs, [-1, 0, 1], args.seed))
    if net.num_pdfs != first.num_pdfs or net.input_dim != len(first.features[0]):
        raise ValueError("model and example dimensions differ")
    device = configure_device(net, getattr(args, "device_request", None))
    net.save(work / "initial.raw")

    def pass_over_archive(network, update):
        total = weighted_frames = 0.
        count = frames = arcs = 0
        for eg in examples():
            if eg.num_pdfs != net.num_pdfs:
                raise ValueError(f"pdf dimension changed at {eg.key}")
            common = (eg.features, eg.numerator, den, eg.output_rows)
            if update:
                mean = network.train_egs(*common, eg.deriv_weights, eg.weight, args.learning_rate)
            else:
                mean = network.objective_egs(*common, eg.weight)
            # The binding returns weight times LF-MMI divided by frame count.
            n = len(eg.output_rows)
            total += mean * n
            weighted_frames += eg.weight * n
            count += 1
            frames += n
            arcs += eg.num_arcs
        if not weighted_frames or not math.isfinite(total):
            raise ValueError("empty or nonfinite chain objective")
        return total / weighted_frames, count, frames, arcs

    initial, count, frames, arcs = pass_over_archive(net, False)
    history = []
    for epoch in range(1, args.epochs + 1):
        mean, *_ = pass_over_archive(net, True)
        history.append(mean)
        print(f"Epoch {epoch}  {frames} supervised frames  online LF-MMI/frame {mean:.7f}", flush=True)
    net.save(work / "final.raw")
    final, *_ = pass_over_archive(ChainTdnn.load(work / "final.raw"), False)
    report = {**device, "supervision": "Kaldi NnetChainExample",
              "examples": count, "frames_per_epoch": frames, "numerator_arcs": arcs,
              "epochs": args.epochs, "processed_training_frames": frames * args.epochs,
              "leaky_hmm_coefficient": args.leaky_hmm_coefficient, "learning_rate": args.learning_rate,
              "initial_lf_mmi_per_frame": initial, "reloaded_final_lf_mmi_per_frame": final,
              "epoch_online_lf_mmi_per_frame": history,
              "den_fst_sha256": hashlib.sha256(den_bytes).hexdigest(),
              "model_sha256": {name: hashlib.sha256((work / name).read_bytes()).hexdigest()
                               for name in ("initial.raw", "final.raw")}}
    (work / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_device_arguments(p)
    p.add_argument("output", type=Path, help="new experiment directory")
    p.add_argument("examples", type=Path, nargs="+", help="unmerged binary chain ark files")
    p.add_argument("--den-fst", required=True, type=Path)
    p.add_argument("--initial-model", type=Path, help="compatible affine-ReLU-affine text raw model")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--leaky-hmm-coefficient", type=float, default=0.1)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="first N examples across all archives")
    args = p.parse_args(argv)
    args.device_request = device_request(p, args)
    if min(args.epochs, args.hidden_dim) < 1 or (args.limit is not None and args.limit <= 0):
        p.error("epochs, hidden dimension and limit must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or args.seed < 0:
        p.error("expected a positive finite learning rate and a nonnegative seed")
    if not 0 <= args.leaky_hmm_coefficient < 1:
        p.error("leaky HMM coefficient must be in [0, 1)")
    publish(args, train)
