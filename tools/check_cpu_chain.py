"""Run a small CPU LF-MMI TDNN update on eight aligned mini-LibriSpeech utterances."""

import argparse
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from kaldi_rust.phone_cli import iter_alignments


def check(recipe, work):
    mono = recipe / "exp/mono"
    work.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

    def run(command, *args):
        result = subprocess.run([command, *args], cwd=work, env=env, capture_output=True)
        (work / f"{command}.log").write_bytes(result.stderr)
        result.check_returncode()
        return result.stdout

    scp = (recipe / "data/train_500short/feats.scp").read_text().splitlines()[:8]
    (work / "feats.scp").write_text("\n".join(scp) + "\n")
    keys = {line.split()[0] for line in scp}
    alignments = {}
    for archive in sorted(mono.glob("ali.*.gz")):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ali"
            with gzip.open(archive) as src:
                path.write_bytes(src.read())
            alignments.update((k, ids) for k, ids in iter_alignments(f"ark:{path}") if k in keys)
    if len(keys) != 8 or keys != alignments.keys():
        raise ValueError("expected alignments for all eight selected utterances")
    (work / "ali").write_text("".join(f"{k} {' '.join(map(str, alignments[k]))}\n" for k in sorted(keys)))

    run("ali-to-phones", "--write-lengths=true", mono / "final.mdl", "ark:ali", "ark:durs")
    run("ali-to-phones", mono / "final.mdl", "ark:ali", "ark:phones")
    run("chain-est-phone-lm", "--num-extra-lm-states=0", "ark:phones", "phone.fst")
    run("chain-make-den-fst", mono / "tree", mono / "final.mdl", "phone.fst", "default.den.fst", "norm.fst")
    run("chain-get-supervision", "--frame-subsampling-factor=1", mono / "tree", mono / "final.mdl", "ark:durs", "ark:sup")
    run("nnet3-chain-get-egs", "--num-frames=32", "--left-context=1", "--right-context=1",
        "--frame-subsampling-factor=1", "norm.fst", "scp:feats.scp", "ark:sup", "ark:egs")
    run("nnet3-chain-merge-egs", "--minibatch-size=8", "ark:egs", "ark:merged")
    (work / "tdnn.conf").write_text("""component name=splice-affine type=AffineComponent learning-rate=0.0001 input-dim=39 output-dim=64
component name=nonlin type=RectifiedLinearComponent dim=64
component name=out-affine type=AffineComponent learning-rate=0.0001 input-dim=64 output-dim=127
input-node name=input dim=13
component-node name=affine component=splice-affine input=Append(Offset(input,-1),input,Offset(input,1))
component-node name=relu component=nonlin input=affine
component-node name=logits component=out-affine input=relu
output-node name=output-default input=logits
""")
    run("nnet3-init", "--srand=0", "tdnn.conf", "before.raw")
    run("nnet3-chain-train2", "--use-gpu=no", "--xent-regularize=0", "--print-interval=5",
        "before.raw", ".", "ark:merged", "after.raw")

    def linear_weights(model):
        text = run("nnet3-copy", "--binary=false", model, "-").decode()
        matrices = re.findall(r"<LinearParams>\s*\[([^\]]+)\]", text)
        return [float(x) for matrix in matrices for x in matrix.split()]

    before, after = linear_weights("before.raw"), linear_weights("after.raw")
    if len(before) != 10624 or len(after) != len(before) or before == after:
        raise ValueError("CPU update did not change the expected TDNN weights")
    trainer_log = (work / "nnet3-chain-train2.log").read_text()
    objective = re.search(r"Overall average objective function for 'output-default' is ([^ ]+) over (\d+) frames", trainer_log)
    if objective is None:
        raise ValueError("missing objective from CPU training run")
    result = {"backend": "Kaldi C++ CPU", "utterances": len(keys),
              "aligned_frames": sum(map(len, alignments.values())), "training_frames": int(objective[2]),
              "objective_per_frame": float(objective[1]), "linear_weights": len(before),
              "changed_linear_weights": sum(x != y for x, y in zip(before, after))}
    (work / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="trained reference mini_librispeech/s5 directory")
    parser.add_argument("work_dir", type=Path, help="new directory for models, examples and logs")
    args = parser.parse_args()
    print(json.dumps(check(args.recipe.resolve(), args.work_dir.resolve()), indent=2))
