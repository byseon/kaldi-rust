"""OpenFst commands used by the Kaldi language-directory validators."""
import argparse
from pathlib import Path
import sys

from . import _native
from .fst_cli import _io_args, _read, _write


def fstinfo():
    p = argparse.ArgumentParser(prog="fstinfo", allow_abbrev=False)
    _io_args(p)
    args = p.parse_args()
    _write(args.output, _native.fst_summary(_read(args.input)).encode())


def fstcompose():
    p = argparse.ArgumentParser(prog="fstcompose", allow_abbrev=False)
    p.add_argument("--compose_filter", choices=("auto", "sequence", "alt_sequence", "match"), default="auto")
    p.add_argument("--connect", choices=("true", "false"), default="true")
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument("output", nargs="?", default="-")
    args = p.parse_args()
    _write(args.output, _native.fst_table_compose(_read(args.left), _read(args.right),
                                                  args.connect == "true", args.compose_filter))


def fstrandgen():
    p = argparse.ArgumentParser(prog="fstrandgen", allow_abbrev=False)
    p.add_argument("--seed", type=int)
    p.add_argument("--select", choices=("uniform",), default="uniform")
    p.add_argument("--npath", type=int, default=1)
    p.add_argument("--max_length", type=int, default=2**31-1)
    p.add_argument("--weighted", choices=("true", "false"), default="false")
    p.add_argument("--remove_total_weight", choices=("true", "false"), default="false")
    _io_args(p)
    args = p.parse_args()
    _write(args.output, _native.fst_random_paths(_read(args.input), args.seed, args.npath, args.max_length,
                                                  args.weighted == "true", args.remove_total_weight == "true"))


def _transform(operation):
    p = argparse.ArgumentParser(prog=Path(sys.argv[0]).name, allow_abbrev=False)
    _io_args(p)
    args = p.parse_args()
    _write(args.output, operation(_read(args.input)))


def fstrmepsilon():
    _transform(_native.fst_rm_epsilon)


def fsttopsort():
    _transform(_native.fst_top_sort)
