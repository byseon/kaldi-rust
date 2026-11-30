"""Compare both Kaldi-style Rust trainer commands against the native CPU CLIs.

Use a wheel environment containing the Rust commands and a fixture created by
check_cpu_chain.py. For example, from the repository root,

    python tools/compare_chain_train_cli.py target/check-cpu-chain \
        --native-bin target/mini-librispeech/native/runtime/bin

Both trainers start with identical binary network parameters, denominator and
merged minibatches. Native nnet3-copy reads all four binary outputs to compare
both affine matrices and both bias vectors. This check covers the constrained
single-output affine–ReLU–affine configuration used by that fixture.
"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from compare_chain_tdnn import parameters


def check(args, work):
    native = args.native_bin.resolve(strict=True)
    rust = args.rust_bin.resolve(strict=True)
    fixture = args.fixture.resolve(strict=True)
    files = {name: fixture / name for name in ("before.raw", "default.den.fst", "merged")}

    def run(exe, *argv):
        return subprocess.run([exe, *argv], cwd=work, check=True, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, text=True).stderr

    classic_model = work / "classic.raw"
    run(native / "nnet3-copy", "--edits=rename-node old-name=output-default new-name=output",
        files["before.raw"], classic_model)
    comparison = {}
    for name, before, denominator in (
            ("nnet3-chain-train", classic_model, files["default.den.fst"]),
            ("nnet3-chain-train2", files["before.raw"], fixture)):
        models, objectives, frame_counts = [], [], []
        for backend, directory in (("native", native), ("rust", rust)):
            trained = work / f"{name}-{backend}.raw"
            log = run(directory / name, "--use-gpu=no", "--xent-regularize=0", "--print-interval=5",
                      before, denominator, f"ark:{files['merged']}", trained)
            match = re.search(r"Overall average objective function for '([^']+)' is (\S+) over (\d+) frames", log)
            if match is None:
                raise ValueError(f"missing {backend} objective for {name}")
            objectives.append(float(match[2]))
            frame_counts.append(int(match[3]))
            text = work / f"{name}-{backend}.txt"
            run(native / "nnet3-copy", "--binary=false", trained, text)
            models.append(parameters(text))
        if frame_counts[0] != frame_counts[1] or len(models[0]) != len(models[1]) or not frame_counts[0]:
            raise ValueError(f"{name} output dimensions or frame counts differ")
        errors = [abs(a - b) for a, b in zip(*models)]
        result = dict(frames=frame_counts[0], native_objective=objectives[0], rust_objective=objectives[1],
                      parameters=len(errors), max_abs_parameter_error=max(errors),
                      rms_parameter_error=math.sqrt(sum(e*e for e in errors) / len(errors)))
        if (not all(math.isfinite(x) for x in [*objectives, *errors]) or abs(objectives[0] - objectives[1]) > 1e-4
                or max(errors) > 2e-3 or result["rms_parameter_error"] > 1e-4):
            raise ValueError(f"{name} differs from native training: {result}")
        comparison[name] = result
    return comparison


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("--native-bin", required=True, type=Path)
    p.add_argument("--rust-bin", type=Path, default=Path(sys.executable).parent)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(args, Path(tmp)), indent=2))
