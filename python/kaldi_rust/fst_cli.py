"""Command-line entry points for Kaldi FST utilities."""
import argparse
from pathlib import Path
import subprocess
import sys

from . import _native
from .cli import _input


def _read(name):
    with _input(name or "-") as stream:
        return stream.read()


def _write(name, data):
    if name in ("", "-"):
        sys.stdout.buffer.write(data)
    elif name.lstrip().startswith("|"):
        subprocess.run(name.lstrip()[1:], input=data, shell=True, check=True)
    else:
        Path(name).write_bytes(data)


def fstaddselfloops():
    parser = argparse.ArgumentParser(prog="fstaddselfloops", description=(
        "Add disambiguation self-loops on final states and states with non-epsilon outputs."))
    parser.add_argument("input_labels", metavar="in-disambig-list")
    parser.add_argument("output_labels", metavar="out-disambig-list")
    parser.add_argument("input", nargs="?", default="-", metavar="in.fst")
    parser.add_argument("output", nargs="?", default="-", metavar="out.fst")
    args = parser.parse_args()
    try:
        data = _read(args.input)
        input_labels = [int(label) for label in _read(args.input_labels).split()]
        output_labels = [int(label) for label in _read(args.output_labels).split()]
        _write(args.output, _native.fst_add_self_loops(data, input_labels, output_labels))
    except (ValueError, OSError, OverflowError, subprocess.CalledProcessError) as exc:
        sys.exit(f"fstaddselfloops: {exc}")


def fstisstochastic():
    parser = argparse.ArgumentParser(prog="fstisstochastic", description=(
        "Test per-state weight sums and print their extrema in log units."))
    parser.add_argument("--delta", default=0.01, type=float)
    parser.add_argument("--test-in-log", choices=("true", "false"), default="true")
    parser.add_argument("input", nargs="?", default="-", metavar="in.fst")
    args = parser.parse_args()
    try:
        ok, first, second = _native.fst_stochastic(
            _read(args.input), args.test_in_log == "true", args.delta)
        print(f"{first:.6g} {second:.6g}")
        return 0 if ok else 1
    except (ValueError, OSError) as exc:
        sys.exit(f"fstisstochastic: {exc}")


def tree_info():
    p = argparse.ArgumentParser(prog="tree-info", allow_abbrev=False)
    p.add_argument("tree")
    n, width, central = _native.tree_info(_read(p.parse_args().tree))
    print(f"num-pdfs {n}\ncontext-width {width}\ncentral-position {central}")


def _io_args(parser):
    parser.add_argument("input", nargs="?", default="-")
    parser.add_argument("output", nargs="?", default="-")


def fstrmsymbols():
    p = argparse.ArgumentParser(prog="fstrmsymbols", allow_abbrev=False)
    p.add_argument("--apply-to-output", "--remove-from-output", choices=("true", "false"), default="false")
    p.add_argument("--remove-arcs", choices=("true", "false"), default="false")
    p.add_argument("--penalty", type=float)
    p.add_argument("symbols")
    _io_args(p)
    args = p.parse_args()
    labels = {int(v) for v in _read(args.symbols).split()}
    penalty = None if args.penalty == float("-inf") else args.penalty
    _write(args.output, _native.fst_remove_symbols(_read(args.input), labels, args.apply_to_output == "true",
                                                  args.remove_arcs == "true", penalty))


def _weighted_transform(name, transform):
    p = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    p.add_argument("--delta", type=float, default=1/1024)
    _io_args(p)
    args = p.parse_args()
    _write(args.output, transform(_read(args.input), args.delta))


def fstminimizeencoded():
    _weighted_transform("fstminimizeencoded", _native.fst_minimize_encoded)


def fstpushspecial():
    _weighted_transform("fstpushspecial", _native.fst_push_special)


def fsttablecompose():
    from .align_cli import _graphs, _writer
    p = argparse.ArgumentParser(prog="fsttablecompose", allow_abbrev=False)
    p.add_argument("--match-side", choices=("left", "right"), default="left")
    p.add_argument("--compose-filter", choices=("sequence", "alt_sequence", "auto", "match"), default="sequence")
    p.add_argument("--connect", choices=("true", "false"), default="true")
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument("output", nargs="?", default="-")
    args = p.parse_args()
    def compose(a, b):
        return _native.fst_table_compose(a, b, args.connect == "true", args.compose_filter)
    table1, table2, out = [name.partition(":")[0].split(",")[0] in {"ark", "scp"}
                           for name in (args.left, args.right, args.output)]
    if out != (table1 or table2) or (table1 and not table2):
        p.error("unsupported combination of FST files and archives")
    if not out:
        _write(args.output, compose(_read(args.left), _read(args.right)))
        return 0
    with _writer(args.output) as (emit, text):
        if text:
            p.error("expected a binary FST archive")
        done = 0
        if table1:
            right = dict(_graphs(args.right))
            for key, fst in _graphs(args.left):
                if key in right:
                    result = compose(fst, right[key])
                    if int.from_bytes(result[50:58], "little", signed=True) > 0:
                        emit(key, result)
                        done += 1
        else:
            if args.match_side != "left":
                p.error("a single left FST and a right archive require --match-side=left")
            left = _read(args.left)
            for key, fst in _graphs(args.right):
                emit(key, compose(left, fst))
                done += 1
    return 0 if done else 1


def fstrmepslocal():
    p = argparse.ArgumentParser(prog="fstrmepslocal", allow_abbrev=False)
    p.add_argument("--use-log", choices=("true", "false"), default="false")
    p.add_argument("--stochastic-in-log", choices=("true", "false"), default="true")
    _io_args(p)
    args = p.parse_args()
    _write(args.output, _native.fst_rm_eps_local(_read(args.input), args.use_log == "true",
                                                args.stochastic_in_log == "true"))


def fstarcsort():
    p = argparse.ArgumentParser(prog="fstarcsort", allow_abbrev=False)
    p.add_argument("--sort_type", choices=("ilabel", "olabel"), default="ilabel")
    _io_args(p)
    args = p.parse_args()
    _write(args.output, _native.fst_arc_sort(_read(args.input), args.sort_type == "ilabel"))


def fstconvert():
    p = argparse.ArgumentParser(prog="fstconvert", allow_abbrev=False)
    p.add_argument("--fst_type", choices=("vector", "const"), default="vector")
    _io_args(p)
    args = p.parse_args()
    _write(args.output, _native.fst_convert_type(_read(args.input), args.fst_type == "const"))
