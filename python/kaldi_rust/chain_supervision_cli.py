"""Generate Kaldi chain supervision from a duration table or a phone lattice."""
import argparse
import struct
import sys

from . import _native
from .align_cli import _writer
from .cli import _input
from .feature_cli import _read_exact
from .lattice_cli import iter_lattices
from .phone_cli import _iter_table


def _durations(stream):
    first = _read_exact(stream, 1)
    if first != b"\0":
        line = first + stream.readline()
        return [tuple(map(int, pair.split())) for pair in line.strip().split(b";") if pair.strip()]
    if _read_exact(stream, 1) != b"B":
        raise ValueError("invalid binary pair vector")
    def integer():
        size, value = struct.unpack("<Bi", _read_exact(stream, 5))
        if size != 4:
            raise ValueError("invalid int32 in phone durations")
        return value
    n = integer()
    if n < 0:
        raise ValueError("invalid phone duration count")
    return [(integer(), integer()) for _ in range(n)]


def _object(frames, dim, graph, text):
    if text:
        printed = _native.fst_print(graph, "", "", "", True, False, False, "", "\t", "", "")
        return (f"<Supervision> <Weight> 1 <NumSequences> 1 <FramesPerSeq> {frames} "
                f"<LabelDim> {dim} <End2End> F ".encode() + b"\n" + printed.rstrip()
                + b"\n\n</Supervision> \n")
    return (b"\0B<Supervision> <Weight> " + struct.pack("<Bf", 4, 1.) +
            b"<NumSequences> " + struct.pack("<Bi", 4, 1) +
            b"<FramesPerSeq> " + struct.pack("<Bi", 4, frames) +
            b"<LabelDim> " + struct.pack("<Bi", 4, dim) +
            b"<End2End> F" + graph + b"</Supervision> ")


def main():
    parser = argparse.ArgumentParser(prog="chain-get-supervision")
    parser.add_argument("--lattice-input", choices=("true", "false"), default="false")
    parser.add_argument("--convert-to-pdfs", choices=("true", "false"), default="true")
    parser.add_argument("--left-tolerance", type=int, default=5)
    parser.add_argument("--right-tolerance", type=int, default=5)
    parser.add_argument("--frame-subsampling-factor", type=int, default=1)
    parser.add_argument("--lm-scale", type=float, default=0.)
    # Pinned upstream accepts this option and emits unit supervision weight.
    parser.add_argument("--weight", type=float, default=1.)
    for name in ("tree", "model", "phones", "output"):
        parser.add_argument(name)
    args = parser.parse_args()
    tol = (args.left_tolerance, args.right_tolerance, args.frame_subsampling_factor, args.lm_scale)
    if min(tol[:2]) < 0 or not 1 <= tol[2] <= 1 + sum(tol[:2]) or not 0 <= tol[3] < 1:
        parser.error("invalid tolerances, frame subsampling factor or LM scale")
    with _input(args.tree) as src:
        tree = src.read()
    with _input(args.model) as src:
        model = _native.copy_transition_model(src.read(), True)
    lattice_input = args.lattice_input == "true"
    inputs = iter_lattices(args.phones) if lattice_input else _iter_table(args.phones, _durations)
    count = errors = 0
    with _writer(args.output) as (emit, text):
        for key, data in inputs:
            try:
                seq = {"lattice": data} if lattice_input else {"durations": data}
                frames, dim, graph = _native.make_chain_supervision(
                    tree, model, tol, args.convert_to_pdfs == "true", text=text, **seq)
            except ValueError as exc:
                print(f"{key}: {exc}", file=sys.stderr)
                errors += 1
                continue
            emit(key, _object(frames, dim, graph, text))
            count += 1
    print(f"Generated supervision for {count} utterances, {errors} errors", file=sys.stderr)
    return 0 if count > errors else 1
