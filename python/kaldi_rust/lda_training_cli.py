"""Accumulate class-conditioned statistics and estimate Kaldi's LDA projection."""
import argparse
import sys

from . import _native
from .feature_cli import _objects
from .posterior_cli import _posterior_lookup
from .training_cli import _read, _write


def _parser(name):
    p = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    return p


def _acc(argv):
    p = _parser("acc-lda")
    p.add_argument("--rand-prune", type=float, default=0.)
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("posteriors")
    p.add_argument("output")
    a = p.parse_args(argv)
    acc = _native._LdaStats(_read(a.model), a.rand_prune)
    done = 0
    with _posterior_lookup(a.posteriors) as get:
        for key, feature in _objects(a.features):
            post = get(key)
            if post is not None and acc.accumulate(feature, post):
                done += 1
            else:
                print(f"Missing or wrong-length posteriors for {key}", file=sys.stderr)
    if done:
        _write(a.output, acc.bytes(a.binary == "true"))
    return 0 if done else 1


def _merged(filenames):
    acc = _native._LdaStats()
    for path in filenames:
        acc.merge_bytes(_read(path))
    return acc


def _matrix(rows, binary):
    if binary:
        return _native._encode_feature_matrix(rows, False, False, 1)
    return ("[\n" + "\n".join(" ".join(f"{x:.9g}" for x in row) for row in rows) + " ]\n").encode()


def _estimate(argv):
    p = _parser("est-lda")
    p.add_argument("--write-full-matrix")
    p.add_argument("--dim", type=int, default=40)
    p.add_argument("--remove-offset", choices=("true", "false"), default="false")
    p.add_argument("--allow-large-dim", choices=("true", "false"), default="false")
    p.add_argument("--within-class-factor", type=float, default=1.)
    p.add_argument("output")
    p.add_argument("inputs", nargs="+")
    a = p.parse_args(argv)
    projection, full = _merged(a.inputs).estimate(a.dim, a.remove_offset == "true",
                                                 a.allow_large_dim == "true", a.within_class_factor)
    if a.write_full_matrix:
        _write(a.write_full_matrix, _matrix(full, a.binary == "true"))
    _write(a.output, _matrix(projection, a.binary == "true"))


def _sum(argv):
    p = _parser("sum-lda-accs")
    p.add_argument("output")
    p.add_argument("inputs", nargs="+")
    a = p.parse_args(argv)
    _write(a.output, _merged(a.inputs).bytes(a.binary == "true"))


def acc_lda():
    return _acc(sys.argv[1:])


def est_lda():
    return _estimate(sys.argv[1:])


def sum_lda_accs():
    return _sum(sys.argv[1:])
