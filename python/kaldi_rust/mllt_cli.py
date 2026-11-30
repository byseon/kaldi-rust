"""Kaldi global semi-tied covariance accumulation and transformation commands."""
import argparse
from pathlib import Path
import sys
import tempfile

from . import _native
from .cli import _transcripts
from .feature_cli import _objects, iter_matrices, matrix_writer
from .lda_training_cli import _matrix as encode_matrix, _posterior_lookup
from .training_cli import _parser, _read, _write


def _matrix(name):
    return _native._decode_feature_matrix(_read(name))


def gmm_acc_mllt():
    p = _parser("gmm-acc-mllt")
    p.add_argument("--rand-prune", type=float, default=0.25)
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("posteriors")
    p.add_argument("output")
    args = p.parse_args()
    model = _native._AlignmentModel(_read(args.model), 0, 0)
    stats = _native.MlltStats(model.info()[4], args.rand_prune)
    done = 0
    with _posterior_lookup(args.posteriors) as get:
        for key, feats in _objects(args.features):
            posteriors = get(key)
            if posteriors is None or not stats.accumulate(model, feats, posteriors):
                print(f"Missing or wrong-length posterior for {key}", file=sys.stderr)
                continue
            done += 1
    _write(args.output, stats.bytes())
    print(f"Accumulated {done} utterances, posterior count {stats.count:g}", file=sys.stderr)
    return 0 if done else 1


def est_mllt():
    p = argparse.ArgumentParser(prog="est-mllt", allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("output")
    p.add_argument("inputs", nargs="+")
    args = p.parse_args()
    stats = _native.MlltStats.read(_read(args.inputs[0]))
    for name in args.inputs[1:]:
        stats.add(_native.MlltStats.read(_read(name)))
    _write(args.output, encode_matrix(stats.estimate(), args.binary == "true"))


def gmm_transform_means():
    p = _parser("gmm-transform-means")
    p.add_argument("transform")
    p.add_argument("model")
    p.add_argument("output")
    args = p.parse_args()
    matrix = _matrix(args.transform)
    with tempfile.TemporaryDirectory() as folder:
        source, result = Path(folder) / "input", Path(folder) / "output"
        source.write_bytes(_read(args.model))
        models = _native.read_gmm_pdfs(source)
        models = [pdf.transform_means(matrix) for pdf in models]
        _native.write_gmm_pdfs(source, result, models)
        _write(args.output, result.read_bytes())


def compose_transforms():
    p = argparse.ArgumentParser(prog="compose-transforms", allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("--b-is-affine", choices=("true", "false"), default="false")
    p.add_argument("--print-args", choices=("true", "false"), default="true")
    p.add_argument("--utt2spk")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("output")
    args = p.parse_args()
    a_table, b_table, out_table = [
        name.partition(":")[0].split(",")[0] in ("ark", "scp") for name in (args.a, args.b, args.output)
    ]
    if out_table != (a_table or b_table):
        p.error("table inputs require a table output")
    if args.utt2spk and not (a_table and b_table):
        p.error("--utt2spk requires two table inputs")
    affine = args.b_is_affine == "true"
    if not out_table:
        result = _native.compose_transforms(_matrix(args.a), _matrix(args.b), affine)
        _write(args.output, encode_matrix(result, args.binary == "true"))
        return
    with matrix_writer(args.output) as emit:
        if a_table and b_table:
            by_key = dict(iter_matrices(args.b))
            mapping = dict(_transcripts(args.utt2spk)) if args.utt2spk else None
            for key, a in iter_matrices(args.a):
                speaker = mapping.get(key) if mapping is not None else [key]
                b = by_key.get(speaker[0]) if speaker and len(speaker) == 1 else None
                if b is None:
                    print(f"Missing transform for {key}", file=sys.stderr)
                    continue
                emit(key, _native.compose_transforms(a, b, affine))
        elif a_table:
            b = _matrix(args.b)
            for key, a in iter_matrices(args.a):
                emit(key, _native.compose_transforms(a, b, affine))
        else:
            a = _matrix(args.a)
            for key, b in iter_matrices(args.b):
                emit(key, _native.compose_transforms(a, b, affine))
