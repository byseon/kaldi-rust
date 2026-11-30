"""Compare the CPU TDNN objective and an SGD step against native Kaldi.

With the current wheel installed and the eight-utterance fixture from
tools/check_cpu_chain.py prepared, run

    python tools/compare_chain_tdnn.py target/check-cpu-chain \
        --native-bin target/mini-librispeech/native/runtime/bin

The fixture must contain the original unmerged egs archive and default.den.fst.
The comparison builds the native minibatches from those same examples.
"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

from kaldi_rust import ChainTdnn
from kaldi_rust.chain_examples import iter_chain_examples
from kaldi_rust.chain_training import load_denominator


def parameters(path):
    contents = path.read_text()
    arrays = re.findall(r"<(?:Linear|Bias)Params>\s*\[([^\]]*)\]", contents)
    if len(arrays) != 4:
        raise ValueError(f"expected two affine matrices and bias vectors in {path}")
    return [float(v) for array in arrays for v in array.split()]


def check(fixture, native_bin, work):
    egs = fixture.resolve(strict=True) / "egs"
    fst = fixture.resolve(strict=True) / "default.den.fst"
    binaries = native_bin.resolve(strict=True)

    def run(name, *args):
        executable = (binaries / name).resolve(strict=True)
        proc = subprocess.run([executable, *args], cwd=work, capture_output=True, text=True)
        if proc.returncode:
            raise ValueError(f"{name} failed\n{proc.stderr}")
        return proc.stderr

    first = next(iter_chain_examples(egs), None)
    if first is None:
        raise ValueError("empty chain archive")
    leak = 0.1
    lr = 0.001
    den = load_denominator(fst.read_bytes(), first.num_pdfs, leak)
    model = ChainTdnn(len(first.features[0]), 64, first.num_pdfs, [-1, 0, 1], seed=3)
    model.save(work / "init.raw")
    # Reduce the initial affine weights to keep this gradient check inside
    # the differentiable region of Kaldi's limited denominator exponential.
    run("nnet3-copy", "--scale=0.2", "--binary=false", "init.raw", "shared.raw")
    model = ChainTdnn.load(work / "shared.raw")

    run("nnet3-chain-merge-egs", "--minibatch-size=8", f"ark:{egs}", "ark:merged.ark")
    opts = ["--leaky-hmm-coefficient=0.1", "--out-of-range-regularize=0"]
    log = run("nnet3-chain-compute-prob", *opts, "shared.raw", fst, "ark:merged.ark")
    match = re.search(r"Overall log-probability for 'output' is (\S+) per frame, over (\S+) frames", log)
    if not match:
        raise ValueError(f"missing native objective\n{log}")
    kaldi_obj, kaldi_frames = map(float, match.groups())
    total = weighted_frames = frames = examples = max_score = 0
    for ex in iter_chain_examples(egs):
        n = len(ex.output_rows)
        total += n * model.objective_egs(ex.features, ex.numerator, den, ex.output_rows, ex.weight)
        weighted_frames += n * ex.weight
        frames += n
        examples += 1
        max_score = max(max_score, max(abs(x) for row in model.scores(ex.features) for x in row))
    obj_error = abs(total / weighted_frames - kaldi_obj)
    if weighted_frames != kaldi_frames or max_score >= 30 or not obj_error < 2e-5:
        raise ValueError(f"objective mismatch or saturated test inputs: {obj_error=}, {max_score=}, "
                         f"{weighted_frames=}, {kaldi_frames=}")

    # Duplicating one example before native merging exercises the upstream
    # epsilon-removal path, even if that example contains an initial fan-out.
    run("nnet3-chain-copy-egs", f"ark:{egs}", f"ark,scp:{work}/indexed.ark,{work}/all.scp")
    with (work / "all.scp").open() as stream:
        first_key, loc = next(stream).split()
    if first_key != first.key:
        raise ValueError("native and Rust readers selected different first examples")
    (work / "pair.scp").write_text(f"copy-a {loc}\ncopy-b {loc}\n")
    run("nnet3-chain-merge-egs", "--minibatch-size=2", "scp:pair.scp", "ark:pair.ark")
    run("nnet3-copy", f"--learning-rate={lr / 2}", "shared.raw", "step.raw")
    run("nnet3-chain-train", "--use-gpu=no", "--max-param-change=0", "--binary=false", *opts,
        "step.raw", fst, "ark:pair.ark", "kaldi.raw")
    # Rust averages over output frames. Native sums over both copies.
    model.train_egs(first.features, first.numerator, den, first.output_rows, first.deriv_weights,
                    first.weight, lr * len(first.output_rows))
    model.save(work / "rust.raw")
    ref, got, base = (parameters(work / f"{name}.raw") for name in ("kaldi", "rust", "shared"))
    if not len(ref) == len(got) == len(base):
        raise ValueError("model parameter count mismatch")
    err = [a - b for a, b in zip(ref, got)]
    step = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref, base)))
    if not step > 0:
        raise ValueError("native training step did not change parameters")
    max_err = max(map(abs, err))
    relative = math.sqrt(sum(v*v for v in err)) / step
    if not (max_err < 3e-5 and relative < 1e-4):
        raise ValueError(f"SGD parameter mismatch: {max_err=}, {relative=}")
    return dict(examples=examples, frames=frames, rust_objective=total/weighted_frames,
                kaldi_objective=kaldi_obj, objective_absolute_error=obj_error, max_abs_logit=max_score,
                step_key=first.key, parameters=len(got), max_parameter_error=max_err,
                relative_step_l2_error=relative)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--native-bin", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(check(args.fixture, args.native_bin, Path(directory)), indent=2))
