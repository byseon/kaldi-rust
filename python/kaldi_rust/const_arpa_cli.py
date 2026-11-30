"""Build a binary Kaldi ConstArpaLm from integer-mapped ARPA text."""
import argparse
import sys

from . import _native


def arpa_to_const_arpa():
    parser = argparse.ArgumentParser(prog="arpa-to-const-arpa")
    parser.add_argument("--bos-symbol", type=int, required=True)
    parser.add_argument("--eos-symbol", type=int, required=True)
    parser.add_argument("--unk-symbol", type=int, default=-1)
    parser.add_argument("--max-arpa-warnings", type=int, default=30)
    parser.add_argument("input_arpa")
    parser.add_argument("output_const_arpa")
    args = parser.parse_args()
    try:
        _native.arpa_to_const(args.input_arpa, args.output_const_arpa, args.bos_symbol,
                              args.eos_symbol, args.unk_symbol)
    except (ValueError, OSError, OverflowError) as exc:
        sys.exit(f"arpa-to-const-arpa: {exc}")
