"""Kaldi sparse frame posteriors used by acoustic model training."""

import argparse
from contextlib import closing, contextmanager
import struct
import sys

from ._native import TransitionModel
from .align_cli import _writer
from .cli import _input
from .feature_cli import _read_exact
from .phone_cli import _iter_table, iter_alignments


_INT = struct.Struct("<Bi")
_PAIR = struct.Struct("<BiBf")


def _size(stream):
    width, size = _INT.unpack(_read_exact(stream, _INT.size))
    if width != 4 or size < 0:
        raise ValueError("invalid posterior length")
    return size


def _read(stream):
    first = stream.read(1)
    if not first:
        raise ValueError("missing posterior object")
    result = []
    if first == b"\0":
        if stream.read(1) != b"B":
            raise ValueError("invalid posterior binary marker")
        frames = _size(stream)
        if frames > 10_000_000:
            raise ValueError("invalid posterior frame count")
        for _ in range(frames):
            frame = []
            data = _read_exact(stream, _size(stream) * _PAIR.size)
            for iw, tid, fw, prob in _PAIR.iter_unpack(data):
                if iw != 4 or fw != 4:
                    raise ValueError("invalid binary posterior entry")
                frame.append((tid, prob))
            result.append(frame)
        return result

    if first == b"\n":
        return result
    # A posterior occupies one line, including when every frame is empty.
    tokens = iter((first + stream.readline()).replace(b"[", b" [ ").replace(b"]", b" ] ").split())
    for token in tokens:
        if token != b"[":
            raise ValueError("expected '[' before posterior frame")
        frame = []
        for index in tokens:
            if index == b"]":
                break
            weight = next(tokens, None)
            if weight is None:
                raise ValueError("posterior entry has no weight")
            frame.append((int(index), float(weight)))
        else:
            raise ValueError("unterminated posterior frame")
        result.append(frame)
    return result


def iter_posteriors(spec):
    return _iter_table(spec, _read)


@contextmanager
def _posterior_lookup(spec):
    with closing(iter_posteriors(spec)) as posteriors:
        options = spec.partition(":")[0].split(",")
        if {"s", "cs"}.issubset(options):
            current = next(posteriors, None)
            def get(key):
                nonlocal current
                while current is not None and current[0] < key:
                    current = next(posteriors, None)
                return current[1] if current is not None and current[0] == key else None
            yield get
        else:
            yield dict(posteriors).get


def encode(post, text=False):
    if text:
        return ("".join("[ " + "".join(f"{i} {p:.7g} " for i, p in frame) + "] "
                        for frame in post) + "\n").encode()
    data = bytearray(b"\0B" + _INT.pack(4, len(post)))
    for frame in post:
        data.extend(_INT.pack(4, len(frame)))
        for index, weight in frame:
            data.extend(_PAIR.pack(4, index, 4, weight))
    return data


def _convert(argv):
    parser = argparse.ArgumentParser(prog="ali-to-post", allow_abbrev=False)
    parser.add_argument("alignments")
    parser.add_argument("posteriors")
    args = parser.parse_args(argv)
    count = 0
    with _writer(args.posteriors) as (write, text):
        for key, ids in iter_alignments(args.alignments):
            write(key, encode([[(tid, 1.0)] for tid in ids], text))
            count += 1
    return 0 if count else 1


def _weight(argv):
    parser = argparse.ArgumentParser(prog="weight-silence-post", allow_abbrev=False)
    parser.add_argument("--distribute", choices=("true", "false"), default="false")
    parser.add_argument("scale", type=float)
    parser.add_argument("silence_phones")
    parser.add_argument("model")
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args(["--distribute=true" if a == "--distribute" else a for a in argv])
    phones = {int(i) for i in args.silence_phones.split(":")} if args.silence_phones else set()
    with _input(args.model) as stream:
        model = TransitionModel(stream.read())
    count = 0
    with _writer(args.output) as (write, text):
        for key, post in iter_posteriors(args.input):
            result = model.weight_silence_post(post, phones, args.scale, args.distribute == "true")
            write(key, encode(result, text))
            count += 1
    return 0 if count else 1


def ali_to_post():
    return _convert(sys.argv[1:])


def weight_silence_post():
    return _weight(sys.argv[1:])
