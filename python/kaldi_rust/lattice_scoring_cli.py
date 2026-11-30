"""Kaldi lattice reweighting, one-best output and frame depth diagnostics."""
import argparse
from contextlib import ExitStack
import sys

from . import _native
from .align_cli import _writer
from .cli import _input
from .lattice_cli import encode_lattice, iter_lattices
from .phone_cli import _encode


def _rewrite(argv, penalty):
    name = "lattice-add-penalty" if penalty else "lattice-scale"
    parser = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    if penalty:
        parser.add_argument("--word-ins-penalty", type=float, default=0.)
    else:
        parser.add_argument("--acoustic-scale", type=float, default=1.)
        parser.add_argument("--inv-acoustic-scale", type=float, default=1.)
        parser.add_argument("--lm-scale", type=float, default=1.)
        parser.add_argument("--lm2acoustic-scale", type=float, default=0.)
        parser.add_argument("--acoustic2lm-scale", type=float, default=0.)
        parser.add_argument("--write-compact", choices=("true", "false"), default="true")
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args(argv)
    scales, cost, compact = [1., 0., 0., 1.], 0., True
    if penalty:
        cost = args.word_ins_penalty
    else:
        if args.inv_acoustic_scale == 0. or (args.inv_acoustic_scale != 1. and args.acoustic_scale != 1.):
            parser.error("expected a nonzero inverse scale and a single acoustic scale")
        acoustic = 1. / args.inv_acoustic_scale if args.inv_acoustic_scale != 1. else args.acoustic_scale
        scales = [args.lm_scale, args.acoustic2lm_scale, args.lm2acoustic_scale, acoustic]
        compact = args.write_compact == "true"
    done = 0
    with _writer(args.output) as (emit, text):
        for key, lat in iter_lattices(args.input):
            emit(key, encode_lattice(_native.lattice_rescale(lat, scales, cost, compact), text))
            done += 1
    return 0 if done else 1


def lattice_scale():
    return _rewrite(sys.argv[1:], False)


def lattice_add_penalty():
    return _rewrite(sys.argv[1:], True)


def _vector(output, key, ids):
    emit, text = output
    emit(key, _encode([(i,) for i in ids], text))


def lattice_best_path():
    p = argparse.ArgumentParser(prog="lattice-best-path", allow_abbrev=False)
    p.add_argument("--acoustic-scale", type=float, default=1.)
    p.add_argument("--lm-scale", type=float, default=1.)
    p.add_argument("--word-symbol-table")
    p.add_argument("input")
    p.add_argument("words", nargs="?")
    p.add_argument("alignments", nargs="?")
    args = p.parse_args()
    symbols = None
    if args.word_symbol_table:
        with _input(args.word_symbol_table) as source:
            symbols = {int(i): word for word, i in (line.decode().split() for line in source)}
    done = 0
    with ExitStack() as stack:
        words = stack.enter_context(_writer(args.words)) if args.words else None
        ali = stack.enter_context(_writer(args.alignments)) if args.alignments else None
        for key, lat in iter_lattices(args.input):
            try:
                ids, transitions = lat.best_path(args.acoustic_scale, args.lm_scale)
            except ValueError as exc:
                if str(exc) != "lattice has no accepting path":
                    raise
                print(f"No accepting path for {key}", file=sys.stderr)
                continue
            if words:
                _vector(words, key, ids)
            if ali:
                _vector(ali, key, transitions)
            if symbols is not None:
                print(key, *(symbols[i] for i in ids), file=sys.stderr)
            done += 1
    return 0 if done else 1


def lattice_depth_per_frame():
    p = argparse.ArgumentParser(prog="lattice-depth-per-frame", allow_abbrev=False)
    p.add_argument("lattices")
    p.add_argument("depth")
    p.add_argument("pass_through", nargs="?")
    args = p.parse_args()
    done = 0
    with ExitStack() as stack:
        depth = stack.enter_context(_writer(args.depth))
        copy = stack.enter_context(_writer(args.pass_through)) if args.pass_through else None
        for key, lat in iter_lattices(args.lattices):
            _vector(depth, key, _native.lattice_depth(lat))
            if copy:
                emit, text = copy
                emit(key, encode_lattice(_native.lattice_rescale(lat, [1., 0., 0., 1.], 0., True), text))
            done += 1
    return 0 if done else 1


def lattice_lmrescore_const_arpa():
    import shutil
    import tempfile
    p = argparse.ArgumentParser(prog="lattice-lmrescore-const-arpa", allow_abbrev=False)
    p.add_argument("--lm-scale", type=float, default=1.)
    p.add_argument("lattices")
    p.add_argument("lm")
    p.add_argument("output")
    args = p.parse_args()
    if args.lm == "-" or args.lm.rstrip().endswith("|"):
        with _input(args.lm) as src, tempfile.NamedTemporaryFile() as file:
            shutil.copyfileobj(src, file)
            file.flush()
            lm = _native.ConstArpaLm(file.name)
    else:
        lm = _native.ConstArpaLm(args.lm)
    done = 0
    with _writer(args.output) as (emit, text):
        for key, lat in iter_lattices(args.lattices):
            rescored = lm.rescore(lat,args.lm_scale)
            if rescored is not None:
                emit(key, encode_lattice(rescored, text))
                done += 1
    return 0 if done else 1
