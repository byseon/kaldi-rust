"""Compare Rust chain example decoding and score occupations with C++ Kaldi.

From the repository root with the local wheel installed, run

    python tools/check_chain_objective.py target/mini-librispeech/native/runtime \
        target/check-cpu-chain/default.den.fst target/check-cpu-chain/egs

The runtime prefix must provide Kaldi/OpenFst headers and shared libraries.
A temporary C++ executable reads the same denominator FST and unmerged example
as the wheel. --amplitude 45 checks the C++ denominator's saturation behavior.
Use --index 14 with the smoke archive to exercise pre-start epsilon removal.
"""
import argparse
from itertools import chain, islice
import json
import math
from pathlib import Path
import subprocess
import tempfile

from kaldi_rust.chain_examples import iter_chain_examples
from kaldi_rust.chain_training import load_denominator


def max_error(left, right):
    if len(left) != len(right) or any(not math.isfinite(x) for x in chain(left, right)):
        raise ValueError("invalid comparison dimensions or non-finite values")
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def check(args):
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "check-chain-objective"
        lib = args.runtime.resolve() / "lib"
        include = args.runtime.resolve() / "include"
        subprocess.run([args.cxx, "-std=c++17", "-DOPENFST_VER=10804", f"-I{include / 'kaldi'}",
                        f"-I{include}", f"-L{lib}", f"-Wl,-rpath,{lib}", Path(__file__).with_suffix(".cc"),
                        "-lkaldi-nnet3", "-lkaldi-chain", "-lkaldi-cudamatrix", "-lkaldi-matrix",
                        "-lkaldi-util", "-lkaldi-base", "-lfst", "-o", binary], check=True)
        lines = subprocess.check_output([binary, args.den_fst, args.egs, str(args.index),
                                         str(args.leak), str(args.amplitude)], text=True).splitlines()
    key, features, rows, weights, supervision_weight, scores, ref_den, ref_den_post, ref_num, ref_num_post = lines
    example = next(islice(iter_chain_examples(args.egs), args.index, None))
    if key != example.key or list(map(int, rows.split())) != example.output_rows:
        raise ValueError("example key or row indexes differ")
    values = lambda line: list(map(float, line.split()))
    feature_error = max_error(list(chain.from_iterable(example.features)), values(features))
    if (feature_error > 2e-5 or max_error(example.deriv_weights, values(weights)) > 1e-7
            or example.weight != float(supervision_weight)):
        raise ValueError("example features or supervision weights differ")
    den = load_denominator(args.den_fst.read_bytes(), example.num_pdfs, args.leak)
    frames = len(example.output_rows)
    den_z, den_post = den.forward_backward(values(scores), frames)
    num_z, num_post = example.numerator.forward_backward(values(scores), frames)
    num_z *= example.weight
    num_post = [w * example.weight for w in num_post]
    result = dict(key=key, frames=frames, pdfs=example.num_pdfs, numerator_arcs=example.num_arcs,
                  score_amplitude=args.amplitude, feature_max_abs_error=feature_error,
                  denominator_log_mass=den_z, denominator_log_mass_error=abs(den_z - float(ref_den)),
                  denominator_occupation_error=max_error(den_post, values(ref_den_post)),
                  numerator_log_mass=num_z, numerator_log_mass_error=abs(num_z - float(ref_num)),
                  numerator_occupation_error=max_error(num_post, values(ref_num_post)))
    for graph in ("numerator", "denominator"):
        if result[f"{graph}_log_mass_error"] > max(1e-5, 3e-6 * frames) or result[f"{graph}_occupation_error"] > 1e-5:
            raise ValueError(f"{graph} differs from Kaldi: {result}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runtime", type=Path)
    p.add_argument("den_fst", type=Path)
    p.add_argument("egs", type=Path)
    p.add_argument("--cxx", default="c++")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--leak", type=float, default=0.1)
    p.add_argument("--amplitude", type=float, default=1.7)
    args = p.parse_args()
    if args.index < 0 or not 0 < args.leak < 1 or not math.isfinite(args.amplitude):
        p.error("expected a nonnegative index, 0 < leak < 1, and finite amplitude")
    print(json.dumps(check(args), indent=2))
