"""Align single-path compact lattices and extract training pronunciations."""
import argparse
import math
import struct
import sys

from . import _native
from .align_cli import _writer
from .feature_cli import _output, _read_exact
from .phone_cli import _iter_table, iter_alignments
from .training_cli import _read

_TAG = bytes.fromhex("d6fdb27e06000000") + b"vector\x10\0\0\0compactlattice44"
_HEADER = struct.Struct("<iiQqqq")
_WEIGHT = struct.Struct("<ffi")
_INT = struct.Struct("<i")
_LONG = struct.Struct("<q")
_LABELS = struct.Struct("<ii")
_ZERO = _WEIGHT.pack(math.inf, math.inf, 0)


def _weight(stream):
    graph, acoustic, size = _WEIGHT.unpack(_read_exact(stream, _WEIGHT.size))
    if size < 0:
        raise ValueError("negative compact lattice alignment length")
    ids = list(struct.unpack(f"<{size}i", _read_exact(stream, 4*size)))
    return graph, acoustic, ids


def decode_path(stream, *, allow_empty=False):
    """Read a native vector compact lattice and visit its unique accepting path."""
    if _read_exact(stream, len(_TAG)) != _TAG:
        raise ValueError("expected a binary compactlattice44 vector FST")
    version, flags, _, start, size, _ = _HEADER.unpack(_read_exact(stream, _HEADER.size))
    if version != 2 or flags != 0 or size < 0 or not -1 <= start < size:
        raise ValueError("invalid compact lattice header")
    states = []
    for _ in range(size):
        final = _weight(stream)
        count, = _LONG.unpack(_read_exact(stream, _LONG.size))
        if count < 0:
            raise ValueError("negative compact lattice arc count")
        outgoing = []
        for _ in range(count):
            word, output = _LABELS.unpack(_read_exact(stream, _LABELS.size))
            weight = _weight(stream)
            dest, = _INT.unpack(_read_exact(stream, _INT.size))
            if word != output or not 0 <= dest < size:
                raise ValueError("invalid compact lattice arc")
            outgoing.append((word, weight, dest))
        states.append((final, outgoing))
    if start == -1:
        if allow_empty:
            return None
        raise ValueError("compact lattice has no start state")
    path = []
    graph = acoustic = 0.
    seen = set()
    state = start
    while state not in seen:
        seen.add(state)
        (fg, fa, final_ids), arcs = states[state]
        if (fg, fa) != (math.inf, math.inf):
            if arcs:
                break
            return path, (graph + fg, acoustic + fa), final_ids
        if len(arcs) != 1:
            break
        word, (g, a, ids), state = arcs[0]
        graph += g
        acoustic += a
        path.append((word, ids))
    raise ValueError("expected a single-path compact lattice")


def encode_path(path, cost):
    """Serialize an acyclic linear acceptor with its total cost at the final state."""
    out = bytearray(_TAG + _HEADER.pack(2, 0, 3, 0, len(path)+1, 0))
    for i, (word, ids) in enumerate(path):
        out.extend(_ZERO)
        out.extend(_LONG.pack(1))
        out.extend(_LABELS.pack(word, word))
        out.extend(_WEIGHT.pack(0., 0., len(ids)))
        out.extend(struct.pack(f"<{len(ids)}i", *ids))
        out.extend(_INT.pack(i+1))
    out.extend(_WEIGHT.pack(*cost, 0))
    out.extend(_LONG.pack(0))
    return out


def _cost(stream):
    first = _read_exact(stream, 1)
    if first == b"\0":
        if _read_exact(stream, 2) != b"B\x04":
            raise ValueError("invalid binary lattice cost")
        return struct.unpack("<f", _read_exact(stream, 4))[0]
    return float(first + stream.readline())


def linear_to_nbest():
    p = argparse.ArgumentParser(prog="linear-to-nbest", allow_abbrev=False)
    p.add_argument("alignments")
    p.add_argument("transcripts")
    p.add_argument("lm_cost")
    p.add_argument("acoustic_cost")
    p.add_argument("output")
    args = p.parse_args()
    texts = dict(iter_alignments(args.transcripts))
    costs = [dict(_iter_table(name, _cost)) if name else None for name in (args.lm_cost, args.acoustic_cost)]
    done = 0
    with _writer(args.output) as (write, text):
        if text:
            p.error("compact lattice output requires a binary table")
        for key, ids in iter_alignments(args.alignments):
            words = texts[key]
            path = [(word, ids[i:i+1]) for i, word in enumerate(words)]
            if len(ids) > len(words):
                if path:
                    path[-1][1].extend(ids[len(words):])
                else:
                    path.append((0, ids))
            cost = tuple(c[key] if c is not None else 0.0 for c in costs)
            write(key, encode_path(path, cost))
            done += 1
    return 0 if done else 1


def lattice_align_words():
    p = argparse.ArgumentParser(prog="lattice-align-words", description="Align words on single-path compact lattices",
                                allow_abbrev=False)
    p.add_argument("--silence-label", type=int, default=0)
    p.add_argument("--partial-word-label", type=int, default=0)
    p.add_argument("--output-error-lats", choices=("true", "false"), default="true")
    p.add_argument("--reorder", choices=("true", "false"), default="true")
    p.add_argument("boundaries")
    p.add_argument("model")
    p.add_argument("lattices")
    p.add_argument("output")
    args = p.parse_args()
    bounds = {}
    for line in _read(args.boundaries).decode().splitlines():
        phone, kind = line.split()
        bounds[int(phone)] = kind
    model = _native.TransitionModel(_read(args.model))
    done = errors = 0
    with _writer(args.output) as (write, text):
        if text:
            p.error("compact lattice output requires a binary table")
        for key, lattice in _iter_table(args.lattices, lambda stream: decode_path(stream, allow_empty=True)):
            if lattice is None:
                print(f"Empty aligned lattice for {key}, producing no output.", file=sys.stderr)
                errors += 1
                continue
            arcs, cost, final_ids = lattice
            ids = [tid for _, part in arcs for tid in part] + final_ids
            words = [word for word, _ in arcs if word]
            lengths, error = model.align_words(ids, words, bounds, args.silence_label,
                                               args.partial_word_label, args.reorder == "true")
            if error:
                errors += 1
                if args.output_error_lats == "false":
                    print(f"Lattice for {key} did not align correctly, producing no output. {error}", file=sys.stderr)
                    continue
                print(f"Outputting partial lattice for {key}. {error}", file=sys.stderr)
            else:
                done += 1
            path = []
            start = 0
            for word, length in lengths:
                path.append((word, ids[start:start+length]))
                start += length
            write(key, encode_path(path, cost))
    print(f"Successfully aligned {done} lattices; {errors} had errors.", file=sys.stderr)
    return 0 if done > errors else 1


def nbest_to_prons():
    p = argparse.ArgumentParser(prog="nbest-to-prons", allow_abbrev=False)
    p.add_argument("--print-lengths-per-phone", choices=("true","false"), default="false")
    p.add_argument("model")
    p.add_argument("lattices")
    p.add_argument("output")
    args = p.parse_args()
    model = _native.TransitionModel(_read(args.model))
    done = 0
    with _output(args.output) as stream:
        for key, (path, _, _) in _iter_table(args.lattices, decode_path):
            begin = 0
            for word, ids in path:
                lengths = model.phone_lengths(ids)
                length = ",".join(str(n) for _, n in lengths) if args.print_lengths_per_phone == "true" else str(len(ids))
                fields = [key, str(begin), length, str(word), *(str(p) for p, _ in lengths)]
                stream.write((" ".join(fields) + "\n").encode())
                begin += len(ids)
            done += 1
    return 0 if done else 1


def nbest_to_ctm():
    from .lattice_cli import iter_lattices
    from .phone_cli import _float32

    p = argparse.ArgumentParser(prog="nbest-to-ctm", allow_abbrev=False)
    p.add_argument("--print-silence", choices=("true", "false"), default="false")
    p.add_argument("--frame-shift", type=float, default=0.01)
    p.add_argument("--precision", type=int, default=2)
    p.add_argument("lattices")
    p.add_argument("ctm")
    args = p.parse_args()
    shift = _float32(args.frame_shift)
    if not math.isfinite(shift) or shift <= 0 or args.precision < 0:
        p.error("expected positive finite frame shift and nonnegative precision")
    # The upstream comparison promotes the f32 frame shift to double.
    precision = max(args.precision, 4 if shift < .001 else 3 if shift < .01 else args.precision)
    done = 0
    with _output(args.ctm) as ctm:
        for key, lattice in iter_lattices(args.lattices):
            if not lattice.compact:
                lattice = _native.lattice_rescale(lattice, [1., 0., 0., 1.], 0., True)
            try:
                intervals = lattice.word_intervals()
            except ValueError as exc:
                print(f"nbest-to-ctm: {key}: {exc}", file=sys.stderr)
                continue
            for word, start, size in intervals:
                if word or args.print_silence == "true":
                    begin = _float32(shift * start)
                    duration = _float32(shift * size)
                    ctm.write(f"{key} 1 {begin:.{precision}f} {duration:.{precision}f} {word}\n".encode())
            done += 1
    return 0 if done else 1
