"""Convert frame alignments into Kaldi phone intervals or acoustic pdf IDs."""
import argparse
import math
import struct
import sys
from contextlib import ExitStack

from ._native import TransitionModel, copy_transition_model as _copy_transition_model, copy_tree as _copy_tree
from .align_cli import _writer
from .cli import _input, _records, _specifier
from .feature_cli import _output, _read_exact


def _vector(stream):
    first = stream.read(1)
    if not first:
        raise ValueError("missing alignment vector")
    if first != b"\0":
        if first == b"\n":
            return []
        return [int(word) for word in (first + stream.readline()).split()]
    tag, length = struct.unpack("<2si", _read_exact(stream, 6))
    if tag != b"B\x04" or length < 0:
        raise ValueError("invalid alignment vector header")
    path = []
    for width, value in struct.iter_unpack("<Bi", _read_exact(stream, length * 5)):
        if width != 4:
            raise ValueError("invalid int32 alignment entry")
        path.append(value)
    return path


def _iter_table(spec, read_object):
    kind = spec.partition(":")[0].split(",")[0]
    name, _ = _specifier(spec, kind, {"s", "cs", "o", "t"})
    with _input(name) as stream:
        if kind == "scp":
            for key, location in _records(stream):
                file, sep, offset = location.rpartition(":")
                if sep and offset.isascii() and offset.isdecimal():
                    with open(file, "rb") as src:
                        src.seek(int(offset))
                        yield key, read_object(src)
                else:
                    with _input(location) as src:
                        yield key, read_object(src)
            return
        if kind != "ark":
            raise ValueError("expected an ark or scp table")
        yield from _archive_vectors(stream, read_object)


def _archive_vectors(stream, read_object=_vector):
    while True:
        char = stream.read(1)
        while char and char.isspace():
            char = stream.read(1)
        if not char:
            return
        key = bytearray()
        while char and not char.isspace():
            key.extend(char)
            char = stream.read(1)
        if not char:
            raise ValueError("truncated archive key")
        yield key.decode(), [] if char == b"\n" else read_object(stream)


def iter_alignments(spec):
    return _iter_table(spec, _vector)


def _encode(groups, text, paired=False):
    if text:
        joiner = " ; " if paired else " "
        return ((joiner.join(" ".join(map(str, row)) for row in groups) + " " if groups else "")
                + "\n").encode()
    data = bytearray(b"\0B" + struct.pack("<Bi", 4, len(groups)))
    for row in groups:
        for value in row:
            data.extend(struct.pack("<Bi", 4, value))
    return data


def _float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _convert(phones, argv):
    name = "ali-to-phones" if phones else "ali-to-pdf"
    parser = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    flags = ("ctm-output", "per-frame", "write-lengths") if phones else ()
    for flag in flags:
        parser.add_argument(f"--{flag}", choices=("true", "false"), default="false")
    if phones:
        parser.add_argument("--frame-shift", type=float, default=0.01)
    parser.add_argument("model")
    parser.add_argument("alignments")
    parser.add_argument("output")
    args = parser.parse_args([f"{arg}=true" if arg.removeprefix("--") in flags and arg.startswith("--")
                              else arg for arg in argv])
    if phones:
        if args.per_frame == args.write_lengths == "true":
            parser.error("--write-lengths and --per-frame are incompatible")
        shift = _float32(args.frame_shift)
        if not math.isfinite(shift) or shift <= 0:
            parser.error("--frame-shift must be positive and finite")
        precision = 2 if shift >= 0.01 else 3
    ctm = phones and args.ctm_output == "true"
    with _input(args.model) as stream:
        model = TransitionModel(stream.read())
    with ExitStack() as stack:
        if ctm:
            output = stack.enter_context(_output(args.output))
        else:
            write, text = stack.enter_context(_writer(args.output))
        for key, ids in iter_alignments(args.alignments):
            if not phones:
                write(key, _encode([(pdf,) for pdf in model.pdf_ids(ids)], text))
                continue
            lengths = model.phone_lengths(ids)
            if ctm:
                start = 0.0
                for phone, size in lengths:
                    duration = _float32(shift * size)
                    output.write(f"{key} 1 {start:.{precision}f} {duration:.{precision}f} {phone}\n".encode())
                    start = _float32(start + duration)
            elif args.write_lengths == "true":
                write(key, _encode(lengths, text, paired=True))
            else:
                sequence = [(phone,) for phone, size in lengths
                            for _ in range(size if args.per_frame == "true" else 1)]
                write(key, _encode(sequence, text))


def ali_to_phones():
    _convert(True, sys.argv[1:])


def ali_to_pdf():
    _convert(False, sys.argv[1:])


def _transition_info(name):
    p = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    p.add_argument("--print-args", choices=("true","false"), default="true")
    p.add_argument("model")
    with _input(p.parse_args().model) as source:
        data = source.read()
        counts = TransitionModel(data if data.startswith(b"\0B") else _copy_transition_model(data, True)).info()
    for label, count in zip(("phones","pdfs","transition-ids","transition-states"), counts):
        print("number of", label, count)


def am_info():
    _transition_info("am-info")


def hmm_info():
    _transition_info("hmm-info")


def _copy_model(name, convert):
    parser = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    parser.add_argument("--binary", choices=("true", "false"), default="true")
    parser.add_argument("model")
    parser.add_argument("output")
    args = parser.parse_args()
    with _input(args.model) as src:
        data = convert(src.read(), args.binary == "true")
    with _output(args.output) as dst:
        dst.write(data)


def copy_transition_model():
    _copy_model("copy-transition-model", _copy_transition_model)


def copy_tree():
    _copy_model("copy-tree", _copy_tree)
