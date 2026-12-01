"""Initialize context-dependent GMMs and transfer alignments to a new tree."""
import argparse
import math
from pathlib import Path
import struct
import sys
import tempfile

from . import _native
from .align_cli import _writer
from .phone_cli import _encode, iter_alignments
from .training_cli import _parser, _read, _split_targets, _write


def gmm_init_model():
    parser = argparse.ArgumentParser(prog="gmm-init-model", allow_abbrev=False)
    parser.add_argument("--var-floor", type=float, default=0.01)
    parser.add_argument("--binary", choices=("true", "false"), default="true")
    parser.add_argument("--write-occs")
    parser.add_argument("tree")
    parser.add_argument("stats")
    parser.add_argument("topology")
    parser.add_argument("output")
    args = parser.parse_args()
    model, occs = _native.initialize_tree_model(
        _read(args.tree), _read(args.stats), _read(args.topology).decode(),
        args.var_floor, args.binary == "true")
    if args.write_occs:
        _write(args.write_occs, occs)
    _write(args.output, model)


def _occupancies(data):
    if data.startswith(b"\0B"):
        tag = data[2:5]
        if tag not in (b"FV ", b"DV ") or len(data) < 10 or data[5] != 4:
            raise ValueError("invalid Kaldi binary occupancy vector")
        count, = struct.unpack_from("<i", data, 6)
        values = [v for v, in struct.iter_unpack("<f" if tag == b"FV " else "<d", data[10:])]
        if len(values) != count:
            raise ValueError("invalid occupancy vector length")
    else:
        tokens = data.split()
        if tokens[:1] != [b"["] or tokens[-1:] != [b"]"]:
            raise ValueError("invalid Kaldi text occupancy vector")
        values = [float(token) for token in tokens[1:-1]]
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("invalid Gaussian occupancy")
    return values


def gmm_mixup():
    parser = _parser("gmm-mixup")
    parser.add_argument("--mix-up", type=int, default=0)
    parser.add_argument("--mix-down", type=int, choices=(0,), default=0)
    parser.add_argument("--power", type=float, default=0.2)
    parser.add_argument("--min-count", type=float, default=20)
    parser.add_argument("--perturb-factor", type=float, default=0.01)
    parser.add_argument("model")
    parser.add_argument("occupancies")
    parser.add_argument("output")
    args = parser.parse_args()
    if args.mix_up < 0 or any(not math.isfinite(x) or x < 0 for x in
                              (args.power, args.min_count, args.perturb_factor)):
        parser.error("invalid mixture splitting options")
    data = _read(args.model)
    if not args.mix_up:
        _write(args.output, data)
        return
    occs = _occupancies(_read(args.occupancies))
    with tempfile.TemporaryDirectory() as folder:
        source, result = Path(folder) / "input", Path(folder) / "output"
        source.write_bytes(data)
        models = _native.read_gmm_pdfs(source)
        if len(occs) != len(models):
            parser.error("model and occupancy PDF counts differ")
        targets = _split_targets(occs, args.mix_up, args.power, args.min_count)
        pdfs = _native.split_gmm_pdfs(models, targets, args.perturb_factor)
        _native.write_gmm_pdfs(source, result, pdfs)
        _write(args.output, result.read_bytes())


def convert_ali():
    parser = argparse.ArgumentParser(prog="convert-ali", allow_abbrev=False)
    parser.add_argument("--phone-map")
    parser.add_argument("--reorder", choices=("true", "false"), default="true")
    parser.add_argument("--repeat-frames", choices=("true", "false"), default="false")
    parser.add_argument("--frame-subsampling-factor", type=int, default=1)
    parser.add_argument("old_model")
    parser.add_argument("new_model")
    parser.add_argument("tree")
    parser.add_argument("alignments")
    parser.add_argument("output")
    args = parser.parse_args()
    if args.frame_subsampling_factor <= 0:
        parser.error("frame subsampling factor must be positive")
    phone_map = None
    if args.phone_map:
        phone_map = {}
        for line in _read(args.phone_map).splitlines():
            old, new = map(int, line.split())
            if old in phone_map:
                parser.error(f"duplicate old phone {old}")
            phone_map[old] = new
    converter = _native.AlignmentConverter(
        _read(args.old_model), _read(args.new_model), _read(args.tree), phone_map)
    done = failed = 0
    with _writer(args.output) as (write, text):
        for key, ids in iter_alignments(args.alignments):
            converted = converter.convert(ids, args.reorder == "true", args.frame_subsampling_factor, args.repeat_frames == "true")
            if converted is None:
                print(f"Could not convert alignment for {key}", file=sys.stderr)
                failed += 1
                continue
            write(key, _encode([(i,) for i in converted], text))
            done += 1
    print(f"Converted {done} alignments, failed for {failed}", file=sys.stderr)
    return 0 if done else 1
