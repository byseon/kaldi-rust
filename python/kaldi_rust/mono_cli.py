"""Initialize Kaldi monophone transition, acoustic and context-dependency models."""
import argparse
import sys

from . import _native
from .cli import _input
from .feature_cli import _output, iter_matrices


def gmm_init_mono():
    parser = argparse.ArgumentParser(prog="gmm-init-mono")
    parser.add_argument("--binary", choices=("true", "false"), default="true")
    parser.add_argument("--train-feats", default="")
    parser.add_argument("--shared-phones", default="")
    parser.add_argument("--perturb-factor", type=float, default=0.0)
    parser.add_argument("topology")
    parser.add_argument("dimension", type=int)
    parser.add_argument("model")
    parser.add_argument("tree")
    args = parser.parse_args()
    if args.perturb_factor:
        parser.error("nonzero --perturb-factor is not supported")
    try:
        with _input(args.topology) as src:
            topology = src.read()
        if topology.startswith(b"\0B"):
            parser.error("expected a text HMM topology")
        shared = None
        if args.shared_phones:
            with _input(args.shared_phones) as src:
                shared = src.read().decode()
        features = (rows for _, rows in iter_matrices(args.train_feats)) if args.train_feats else None
        model, tree = _native.initialize_mono(topology.decode(), args.dimension, shared=shared,
                                              features=features, binary=args.binary == "true")
        with _output(args.model) as out:
            out.write(model)
        with _output(args.tree) as out:
            out.write(tree)
    except (ValueError, OSError, OverflowError) as exc:
        sys.exit(f"gmm-init-mono: {exc}")
