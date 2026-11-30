"""Splice feature frames and apply Kaldi linear or affine transforms."""
import argparse
import sys

from . import _native
from .cli import _input, _transcripts
from .feature_cli import iter_matrices, matrix_writer


def splice_feats():
    p = argparse.ArgumentParser(prog="splice-feats", allow_abbrev=False)
    p.add_argument("--left-context", type=int, default=4)
    p.add_argument("--right-context", type=int, default=4)
    p.add_argument("features")
    p.add_argument("output")
    args = p.parse_args()
    if min(args.left_context, args.right_context) < 0:
        p.error("context must be nonnegative")
    with matrix_writer(args.output) as emit:
        for key, rows in iter_matrices(args.features):
            emit(key, _native.splice_frames(rows, args.left_context, args.right_context))


def transform_feats():
    p = argparse.ArgumentParser(prog="transform-feats", allow_abbrev=False)
    p.add_argument("--utt2spk")
    p.add_argument("transform")
    p.add_argument("features")
    p.add_argument("output")
    args = p.parse_args()
    table = args.transform.partition(":")[0].split(",")[0] in {"scp", "ark"}
    if args.utt2spk and not table:
        p.error("--utt2spk requires a transform table")
    if table:
        transforms = dict(iter_matrices(args.transform))
        speakers = {}
        if args.utt2spk:
            for key, values in _transcripts(args.utt2spk):
                if len(values) != 1:
                    p.error(f"expected one speaker for {key}")
                speakers[key] = values[0]
    else:
        with _input(args.transform) as stream:
            global_transform = _native._decode_feature_matrix(stream.read())
    done = 0
    with matrix_writer(args.output) as emit:
        for key, rows in iter_matrices(args.features):
            transform = (transforms.get(speakers.get(key) if args.utt2spk else key)
                         if table else global_transform)
            if transform is None:
                print(f"No transform for {key}", file=sys.stderr)
                continue
            try:
                projected = _native.transform_frames(rows, transform)
            except ValueError as error:
                print(f"{key}: {error}", file=sys.stderr)
                continue
            emit(key, projected)
            done += 1
    return 0 if done else 1
