"""Feature transform commands used by Kaldi training recipes."""

import argparse
import contextlib
import struct
import sys

from . import AmDiagGmm, add_deltas, apply_cmvn, read_matrix
from .cli import _input, _records, _transcripts
from .feature_cli import _archive_writer, _objects, iter_matrices, matrix_writer
from . import _native


def deltas():
    p = argparse.ArgumentParser(prog="add-deltas")
    p.add_argument("--delta-order", type=int, default=2)
    p.add_argument("--delta-window", type=int, default=2)
    p.add_argument("--truncate", type=int, default=0)
    p.add_argument("features")
    p.add_argument("output")
    args = p.parse_args()
    with matrix_writer(args.output) as write:
        for key, rows in iter_matrices(args.features):
            if rows:
                write(key, add_deltas(rows, order=args.delta_order, window=args.delta_window,
                                      truncate=args.truncate))


def cmvn():
    p = argparse.ArgumentParser(prog="apply-cmvn")
    p.add_argument("--utt2spk")
    p.add_argument("--norm-vars", choices=("true", "false"), default="false")
    p.add_argument("--norm-means", choices=("true", "false"), default="true")
    p.add_argument("--reverse", choices=("true", "false"), default="false")
    p.add_argument("--skip-dims", default="")
    p.add_argument("statistics")
    p.add_argument("features")
    p.add_argument("output")
    args = p.parse_args()
    normalize = args.norm_means == "true"
    if args.norm_vars == "true" and not normalize:
        p.error("variance normalization requires mean normalization")
    speakers = {}
    stats_by_key = {}
    global_stats = None
    if normalize:
        if args.statistics.split(":", 1)[0].split(",")[0] in ("ark", "scp"):
            stats_by_key = dict(iter_matrices(args.statistics))
            if args.utt2spk:
                for key, value in _transcripts(args.utt2spk):
                    if len(value) != 1:
                        p.error(f"expected one speaker for {key}")
                    speakers[key] = value[0]
        else:
            if args.utt2spk:
                p.error("a global statistics file is incompatible with --utt2spk")
            global_stats = read_matrix(args.statistics)
    skip = [int(d) for d in args.skip_dims.split(":")] if args.skip_dims else []
    done = 0
    with matrix_writer(args.output) as write:
        for key, rows in iter_matrices(args.features):
            if normalize:
                speaker = speakers.get(key) if args.utt2spk else key
                stats = global_stats if global_stats is not None else stats_by_key.get(speaker)
                if stats is None:
                    print(f"no statistics for {key}, skipping", file=sys.stderr)
                    continue
                rows = apply_cmvn(rows, stats, norm_vars=args.norm_vars == "true",
                                  reverse=args.reverse == "true", skip_dims=skip)
            write(key, rows)
            done += 1
    return 0 if done else 1


def _dimensions(length):
    p = argparse.ArgumentParser(prog="feat-to-len" if length else "feat-to-dim")
    p.add_argument("features")
    if length:
        p.add_argument("output", nargs="?")
    else:
        p.add_argument("output")
    args = p.parse_args()
    rows = iter_matrices(args.features)
    if args.output is None:
        print(sum(len(matrix) for _, matrix in rows))
        return
    spec, sep, name = args.output.partition(":")
    table = bool(sep and spec.split(",")[0] == "ark")
    if length and not table:
        p.error("expected an ark output specifier")
    if table and set(spec.split(",")[1:]) - {"t"}:
        p.error("expected ark: or ark,t:")
    dest = name if table else args.output
    out = contextlib.nullcontext(sys.stdout.buffer) if dest == "-" else open(dest, "wb")
    with out as stream:
        for key, matrix in rows:
            value = len(matrix) if length else (len(matrix[0]) if matrix else 0)
            if not table:
                stream.write(f"{value}\n".encode())
                return
            stream.write(key.encode() + b" ")
            if "t" in spec.split(","):
                stream.write(f"{value}\n".encode())
            else:
                stream.write(b"\0B\4" + struct.pack("<i", value))
    if not table:
        p.error("empty input archive")


def feat_to_len():
    _dimensions(length=True)


def feat_to_dim():
    _dimensions(length=False)


def subset_feats():
    p = argparse.ArgumentParser(prog="subset-feats")
    p.add_argument("--n", type=int, default=10)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--include")
    group.add_argument("--exclude")
    p.add_argument("features")
    p.add_argument("output")
    args = p.parse_args()
    listing = args.include or args.exclude
    if args.n == 0 or (listing and args.n != 10):
        p.error("invalid subset size or conflicting filter options")
    selected = set()
    if listing:
        with _input(listing) as stream:
            selected = {key for key, _ in _records(stream)}
    written = 0
    with contextlib.closing(_objects(args.features)) as source, _archive_writer(args.output) as write:
        for key, data in source:
            if listing:
                if (key in selected) != bool(args.include):
                    continue
            elif written >= args.n:
                break
            _, data = _native._copy_feature_matrix(data, False, 1)
            write(key, data)
            written += 1
    return int(bool(listing) and not written)


def gmm_compute_likes():
    p = argparse.ArgumentParser(prog="gmm-compute-likes")
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("output")
    args = p.parse_args()
    acoustic = AmDiagGmm(args.model)
    done = 0
    with matrix_writer(args.output) as write:
        for key, rows in iter_matrices(args.features):
            write(key, acoustic.log_likelihoods(rows))
            done += 1
    return 0 if done else 1


def gmm_info():
    p = argparse.ArgumentParser(prog="gmm-info")
    p.add_argument("--print-args", choices=("true", "false"), default="true")
    p.add_argument("model")
    args = p.parse_args()
    with _input(args.model) as src:
        counts = _native._AlignmentModel(src.read(), 0, 0).info()
    labels = ("number of phones", "number of pdfs", "number of transition-ids",
              "number of transition-states", "feature dimension", "number of gaussians")
    for label, count in zip(labels, counts):
        print(label, count)
