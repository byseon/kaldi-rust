"""Build Gaussian posteriors for SAT speaker adaptation."""
import argparse
import struct
import sys

from . import _native
from .align_cli import _writer
from .feature_cli import _objects, _read_exact
from .lda_training_cli import _posterior_lookup
from .phone_cli import _iter_table
from .posterior_cli import _INT, _size
from .training_cli import _read


def _tokens(stream, first):
    word = first
    while True:
        c = stream.read(1)
        if not c or c.isspace():
            if word:
                yield word
                word = b""
            if not c:
                return
        else:
            word += c


def decode_gpost(stream):
    first = _read_exact(stream, 1)
    frames = []
    if first != b"\0":
        words = _tokens(stream, first)
        for _ in range(int(next(words))):
            frame = []
            for _ in range(int(next(words))):
                pdf = int(next(words))
                if next(words) != b"[":
                    raise ValueError("missing bracket in Gaussian posterior")
                weights = [float(w) for w in iter(lambda: next(words), b"]")]
                frame.append((pdf, weights))
            frames.append(frame)
        return frames
    if _read_exact(stream, 1) != b"B":
        raise ValueError("invalid Gaussian posterior binary header")
    for _ in range(_size(stream)):
        frame = []
        for _ in range(_size(stream)):
            pdf = _size(stream)
            if _read_exact(stream, 3) != b"FV ":
                raise ValueError("expected a Gaussian posterior vector")
            n = _size(stream)
            frame.append((pdf, list(struct.unpack(f"<{n}f", _read_exact(stream, 4*n)))))
        frames.append(frame)
    return frames


def encode_gpost(frames, text):
    if text:
        tokens = [str(len(frames))]
        for frame in frames:
            tokens.append(str(len(frame)))
            for pdf, weights in frame:
                tokens.extend([str(pdf), "[", *(f"{v:.9g}" for v in weights), "]"])
        return (" ".join(tokens) + "\n").encode()
    out = bytearray(b"\0B" + _INT.pack(4, len(frames)))
    for frame in frames:
        out.extend(_INT.pack(4, len(frame)))
        for pdf, weights in frame:
            out.extend(_INT.pack(4, pdf))
            out.extend(b"FV ")
            out.extend(_INT.pack(4, len(weights)))
            out.extend(struct.pack(f"<{len(weights)}f", *weights))
    return out


def iter_gposts(spec):
    return _iter_table(spec, decode_gpost)


def gmm_post_to_gpost():
    p = argparse.ArgumentParser(prog="gmm-post-to-gpost", allow_abbrev=False)
    p.add_argument("--rand-prune", type=float, default=0)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("posteriors")
    p.add_argument("output")
    args = p.parse_args()
    converter = _native.GpostComputer(args.rand_prune)
    acoustic = _native._AlignmentModel(_read(args.model), 0, 0)
    done = 0
    with _posterior_lookup(args.posteriors) as get, _writer(args.output) as (write, text):
        for key, features in _objects(args.features):
            post = get(key)
            gpost = None if post is None else converter.compute(acoustic, features, post)
            if gpost is None:
                print(f"Missing or wrong-length posterior for {key}", file=sys.stderr)
                continue
            write(key, encode_gpost(gpost, text))
            done += 1
    return 0 if done else 1


def gmm_est_fmllr_gpost():
    from .fmllr_cli import _estimate

    return _estimate(sys.argv[1:], gaussian=True, iter_posts=iter_gposts)
