"""Kaldi context and HMM transducers used by utils/mkgraph.sh."""
import argparse

from . import _native
from .fst_cli import _io_args, _read, _write


def _ids(path):
    return [int(x) for x in _read(path).split()] if path else []


def _write_ids(path, ids):
    if path:
        _write(path, "".join(f"{i}\n" for i in ids).encode())


def fstcomposecontext():
    p = argparse.ArgumentParser(prog="fstcomposecontext", allow_abbrev=False)
    p.add_argument("--context-size", type=int, default=3)
    p.add_argument("--central-position", type=int, default=1)
    p.add_argument("--read-disambig-syms")
    p.add_argument("--write-disambig-syms")
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("--nonterm-phones-offset", type=int, default=-1)
    p.add_argument("ilabels")
    _io_args(p)
    args = p.parse_args()
    if args.write_disambig_syms and not args.read_disambig_syms:
        p.error("--write-disambig-syms requires --read-disambig-syms")
    fst, info, disambig = _native.fst_compose_context(
        _read(args.input), _ids(args.read_disambig_syms), args.context_size,
        args.central_position, args.binary == "true", args.nonterm_phones_offset)
    _write(args.ilabels, info)
    _write_ids(args.write_disambig_syms, disambig)
    _write(args.output, fst)


def make_h_transducer():
    p = argparse.ArgumentParser(prog="make-h-transducer", allow_abbrev=False)
    p.add_argument("--transition-scale", type=float, default=1.)
    p.add_argument("--disambig-syms-out")
    p.add_argument("--nonterm-phones-offset", type=int, default=-1)
    p.add_argument("ilabels")
    p.add_argument("tree")
    p.add_argument("model")
    p.add_argument("output", nargs="?", default="-")
    args = p.parse_args()
    fst, disambig = _native.make_h_transducer(
        _read(args.ilabels), _read(args.tree), _read(args.model),
        args.transition_scale, args.nonterm_phones_offset)
    _write_ids(args.disambig_syms_out, disambig)
    _write(args.output, fst)


def add_self_loops():
    p = argparse.ArgumentParser(prog="add-self-loops", allow_abbrev=False)
    p.add_argument("--self-loop-scale", type=float, default=1.)
    p.add_argument("--reorder", choices=("true", "false"), default="true")
    p.add_argument("--disambig-syms")
    p.add_argument("model")
    _io_args(p)
    args = p.parse_args()
    _write(args.output, _native.add_hmm_self_loops(
        _read(args.input), _read(args.model), _ids(args.disambig_syms),
        args.self_loop_scale, args.reorder == "true"))
