"""Determinize a weighted functional FST using Kaldi's input-epsilon closure."""
import argparse
import re
import subprocess
import sys

from . import _native
from .align_cli import _graph, _graphs, _writer
from .cli import _input, _records, _specifier
from .fst_cli import _read, _write


def _scp_graphs(spec):
    source, _ = _specifier(spec, "scp", {"s", "cs", "p"})
    with _input(source) as index:
        for key, location in _records(index):
            match = re.fullmatch(r"(.*):(\d+)", location)
            if match:
                with open(match[1], "rb") as stream:
                    stream.seek(int(match[2]))
                    yield key, _graph(stream)
            else:
                yield key, _read(location)


def fstdeterminizestar():
    parser = argparse.ArgumentParser(prog="fstdeterminizestar", description=__doc__, allow_abbrev=False)
    parser.add_argument("--use-log", choices=("true", "false"), default="false")
    parser.add_argument("--delta", type=float, default=1 / 1024)
    parser.add_argument("--max-states", type=int, default=-1)
    parser.add_argument("input", nargs="?", default="-")
    parser.add_argument("output", nargs="?", default="-")
    args = parser.parse_args()

    def apply(data):
        return _native.fst_determinize_star(data, args.use_log == "true", args.delta, args.max_states)

    kind = args.input.partition(":")[0].split(",")[0]
    try:
        if kind not in ("ark", "scp"):
            _write(args.output, apply(_read(args.input)))
        else:
            items = _graphs(args.input) if kind == "ark" else _scp_graphs(args.input)
            with _writer(args.output) as (emit, text):
                if text:
                    parser.error("FST archive output must use binary encoding")
                for key, graph in items:
                    try:
                        result = apply(graph)
                    except ValueError as exc:
                        print(f"fstdeterminizestar: {key}: {exc}", file=sys.stderr)
                        continue
                    emit(key, result)
    except (OSError, ValueError, OverflowError, subprocess.CalledProcessError) as exc:
        sys.exit(f"fstdeterminizestar: {exc}")
