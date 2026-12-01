#!/usr/bin/env python3
"""Train and decode the mini LibriSpeech six-layer chain2 TDNN on CPU using a Rust wheel."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time


def checksum(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def save(path, obj):
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(obj, indent=2) + "\n")
    staged.replace(path)


def transcript(path):
    records = {}
    for key, *words in (line.split() for line in path.read_text().splitlines()):
        if key in records:
            raise ValueError(f"duplicate utterance {key} in {path}")
        records[key] = words
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", type=Path, required=True, help="Kaldi mini_librispeech/s5 recipe with prepared Rust chain2 data")
    p.add_argument("--bin-dir", type=Path, required=True, help="bin directory of the installed Rust wheel")
    p.add_argument("--optimizer", choices=("natural-gradient", "sgd"), default="natural-gradient",
                   help="online natural gradient from each Kaldi affine component, or explicit plain SGD")
    p.add_argument("--max-jobs", type=int, default=2, help="simultaneous training jobs in each scheduled iteration")
    p.add_argument("--decode-threads", type=int, default=4)
    p.add_argument("--blas-threads", type=int, default=1, help="Accelerate threads per CPU training process")
    p.add_argument("--output", type=Path, help="default exp/chain2/tdnn1a_sp/training-cpu")
    p.add_argument("--egs", type=Path, help="default exp/chain2/tdnn1a_sp/egs")
    p.add_argument("--init", type=Path, help="default exp/chain2/tdnn1a_sp/init")
    p.add_argument("--graph", type=Path, help="default exp/chain2/tree_sp/graph_tgsmall")
    p.add_argument("--dev-data", type=Path, default=Path("data/dev_clean_2_hires"))
    p.add_argument("--ivectors", type=Path, default=Path("exp/nnet3/ivectors_dev_clean_2_hires/ivector_online.scp"))
    args = p.parse_args()
    if min(args.max_jobs, args.decode_threads, args.blas_threads) < 1:
        p.error("thread and job counts must be positive")
    base = args.recipe.resolve()
    bin_dir = args.bin_dir.resolve()
    stage = Path("exp/chain2/tdnn1a_sp")
    egs = base / (args.egs or stage / "egs")
    init = base / (args.init or stage / "init")
    graph = base / (args.graph or "exp/chain2/tree_sp/graph_tgsmall")
    data = base / args.dev_data
    out = base / (args.output or stage / "training-cpu")
    logs = out / "log"
    logs.mkdir(parents=True, exist_ok=True)
    os.chdir(base)
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS=str(args.blas_threads))
    env.pop("PYTHONPATH", None)
    runtime = Path(subprocess.check_output([
        bin_dir / "python", "-c", "from kaldi_rust import _native; print(_native.__file__)"
    ], env=env, text=True).strip())
    wheel_record = next(runtime.parent.parent.glob("kaldi_rust-*.dist-info/RECORD"))
    binaries = {}
    for name in ("nnet3-chain-train2", "nnet3-chain-copy-egs", "nnet3-chain-shuffle-egs", "nnet3-chain-merge-egs",
                 "nnet3-average", "nnet3-chain-combine2", "nnet3-copy", "nnet3-am-init", "nnet3-latgen-faster-parallel", "compute-wer"):
        file = bin_dir / name
        if b"from kaldi_rust." not in file.read_bytes()[:4096]:
            raise ValueError(f"{file} is not an installed kaldi-rust CLI")
        binaries[name] = str(file)
    archives = sorted(egs.glob("train.[0-9]*.scp"))
    if len(archives) != 2:
        raise ValueError(f"the mini LibriSpeech six-iteration schedule requires 2 randomized archives, found {len(archives)}")
    source = init / "default.raw"
    den = egs / "misc"
    trans = init / "default_trans.mdl"
    fingerprint = {str(f): checksum(f) for f in [source, trans, den / "default.den.fst", *archives, egs / "train_subset.scp", egs / "heldout_subset.scp"]}
    manifest = {"optimizer": args.optimizer, "objective": "LF-MMI with auxiliary xent", "minibatch_size": "256,128,64",
                "recipe": str(base), "input_sha256": fingerprint,
                "runtime": {"extension": str(runtime), "extension_sha256": checksum(runtime),
                            "wheel_record_sha256": checksum(wheel_record)}}
    if (out / "inputs.json").exists() and json.loads((out / "inputs.json").read_text()) != manifest:
        raise ValueError(f"training inputs changed; choose a new --output or restore the original inputs for {out}")
    save(out / "inputs.json", manifest)

    def run(label, pipeline, outputs=()):
        marker = logs / (label + ".json")
        commands = [[binaries.get(str(cmd[0]), str(cmd[0])), *map(str, cmd[1:])] for cmd in pipeline]
        if marker.exists() and all(f.is_file() and f.stat().st_size for f in outputs):
            status = json.loads(marker.read_text())
            if status["commands"] == commands:
                hashes = {str(f): checksum(f) for f in outputs}
                if hashes == status.get("output_sha256", {}):
                    return status
                raise ValueError(f"checkpoint hash mismatch for {label}; inspect {marker} before resuming")
        print(f"{time.strftime('%F %T')} starting {label}", flush=True)
        started = time.monotonic()
        start_epoch = time.time()
        children = []
        path = logs / (label + ".log")
        with path.open("wb") as log:
            log.write((" | ".join(map(shlex.join, commands)) + "\n").encode())
            log.flush()
            try:
                for i, command in enumerate(commands):
                    prev = children[-1].stdout if children else None
                    proc = subprocess.Popen(command, cwd=base, env=env, stdin=prev, stderr=log,
                                            stdout=log if i + 1 == len(commands) else subprocess.PIPE)
                    children.append(proc)
                    if prev is not None:
                        prev.close()
                codes = [proc.wait() for proc in children]
                if any(codes):
                    raise RuntimeError(f"{label} failed with exit codes {codes}; see {path}")
            finally:
                for proc in children:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
        if any(not f.is_file() or f.stat().st_size == 0 for f in outputs):
            raise ValueError(f"{label} produced an empty or missing output")
        record = {"commands": commands, "start_epoch": start_epoch, "end_epoch": time.time(),
                  "elapsed_s": time.monotonic() - started, "log": str(path),
                  "output_sha256": {str(f): checksum(f) for f in outputs}}
        save(marker, record)
        print(f"{time.strftime('%F %T')} finished {label} in {record['elapsed_s']:.1f}s", flush=True)
        return record

    schedule = out / "schedule.txt"
    schedule_script = base / "steps/chain2/internal/get_train_schedule.py"
    run("schedule", [[sys.executable, schedule_script, "--num-scp-files=2", "--frame-subsampling-factor=3",
                      "--num-jobs-initial=2", "--num-jobs-final=5", "--num-epochs=4", f"--schedule-out={schedule}"]], [schedule])
    plans = []
    for line in schedule.read_text().splitlines():
        values = dict(field.strip().split("=", 1) for field in line.split(";"))
        indexes = [int(x) for x in values["scp_indexes"].strip("()").split()[1:]]
        shifts = [int(x) for x in values["frame_shifts"].strip("()").split()[1:]]
        if len(indexes) != len(shifts) or len(indexes) != int(values["num_jobs"]):
            raise ValueError("inconsistent training job schedule")
        plans.append((float(values["lrate"]), list(zip(indexes, shifts))))
    if [len(jobs) for rate, jobs in plans] != [2, 3, 3, 4, 4, 5]:
        raise ValueError("unexpected mini LibriSpeech schedule")
    common = [f"--optimizer={args.optimizer}", "--use-gpu=no", "--leaky-hmm-coefficient=0.1", "--xent-regularize=0.1",
              "--apply-deriv-weights=false", "--max-param-change=2", "--print-interval=10"]
    def diagnostics(iteration, model):
        for subset in ("train", "heldout"):
            run(f"diagnostic.{iteration}.{subset}", [
                ["nnet3-chain-merge-egs", "--minibatch-size=1:64", f"scp:{egs / (subset + '_subset.scp')}", "ark:-"],
                ["nnet3-chain-train2", *common, "--learning-rate=0", model, den, "ark:-", os.devnull]])

    model = source
    for iteration, (rate, jobs) in enumerate(plans):
        if iteration > 0:
            diagnostics(iteration, model)
        training_model = out / f"learning-rate.{iteration}.raw"
        run(f"set-rate.{iteration}", [["nnet3-copy", f"--learning-rate={rate}", model, training_model]], [training_model])
        def train_job(item):
            j, (archive, shift) = item
            path = out / f"{iteration + 1}.{j}.raw"
            opts = [f"--l2-regularize-factor={1 / len(jobs)}", f"--write-cache={out}/cache.{iteration + 1}.{j}"]
            if iteration:
                opts += [f"--read-cache={out}/cache.{iteration}.1"]
            run(f"train.{iteration}.{j}", [
                ["nnet3-chain-copy-egs", f"--frame-shift={shift}", f"scp:{egs}/train.{archive}.scp", "ark:-"],
                ["nnet3-chain-shuffle-egs", "--buffer-size=1000", f"--srand={iteration}", "ark:-", "ark:-"],
                ["nnet3-chain-merge-egs", "--minibatch-size=256,128,64", "ark:-", "ark:-"],
                ["nnet3-chain-train2", *common, *opts, training_model, den, "ark:-", path]], [path, out / f"cache.{iteration + 1}.{j}"])
            return path
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_jobs) as pool:
            models = list(pool.map(train_job, enumerate(jobs, 1)))
        model = out / f"{iteration + 1}.raw"
        if iteration:
            run(f"average.{iteration}", [["nnet3-average", *models, model]], [model])
        else:
            def objective(path):
                content = (logs / f"train.0.{path.name.split('.')[1]}.log").read_text()
                return float(re.findall(r"^log-prob-per-frame=([-+0-9.eE]+)$", content, re.M)[-1])
            best = max(models, key=objective)
            staged = model.with_suffix(".tmp")
            shutil.copyfile(best, staged)
            staged.replace(model)
            save(logs / "select.0.json", {"selected": str(best), "selected_sha256": checksum(model), "objectives": [objective(m) for m in models]})
    combined = out / "final.raw"
    run("combine", [["nnet3-chain-merge-egs", f"scp:{egs}/train_subset.scp", "ark:-"],
                    ["nnet3-chain-combine2", "--use-gpu=no", "--leaky-hmm-coefficient=0.1", den,
                     *[out / f"{i}.raw" for i in (4, 5, 6)], "ark:-", combined]], [combined])
    diagnostics("final", combined)
    acoustic = out / "final.mdl"
    run("am-init", [["nnet3-copy", "--edits=rename-node old-name=output new-name=output-dummy; rename-node old-name=output-default new-name=output",
                     combined, "-"], ["nnet3-am-init", trans, "-", acoustic]], [acoustic])

    words = out / "dev.words.int"
    align = out / "dev.ali"
    lattice = out / "dev.lat.gz"
    refs = transcript(data / "text")
    tables = {k: checksum(k) for k in (graph / "HCLG.fst", graph / "words.txt", data / "feats.scp", data / "text", base / args.ivectors)}
    decode_input = {str(k): v for k, v in tables.items()}
    if (out / "decode-inputs.json").exists() and json.loads((out / "decode-inputs.json").read_text()) != decode_input:
        raise ValueError("dev inputs or HCLG changed since previous decode")
    save(out / "decode-inputs.json", decode_input)
    run("decode", [["nnet3-latgen-faster-parallel", f"--num-threads={args.decode_threads}", f"--num-threads-total={args.decode_threads+2}",
                    "--frame-subsampling-factor=3", "--frames-per-chunk=140", "--extra-left-context=22", "--extra-right-context=16",
                    "--extra-left-context-initial=0", "--extra-right-context-final=0", "--minimize=false", "--online-ivector-period=10",
                    f"--online-ivectors=scp:{base / args.ivectors}", "--min-active=200", "--max-active=7000", "--beam=15", "--lattice-beam=8",
                    "--acoustic-scale=1", "--allow-partial=true", acoustic, graph / "HCLG.fst", f"scp:{data}/feats.scp",
                    "ark:| gzip -1 -c > " + shlex.quote(str(lattice)), f"ark,t:{words}", f"ark,t:{align}"]], [words, align, lattice])
    symbols = {i: word for word, i in (line.split() for line in (graph / "words.txt").read_text().splitlines())}
    hypotheses = transcript(words)
    if hypotheses.keys() != refs.keys():
        raise ValueError(f"decoded {len(hypotheses)} utterances, expected {len(refs)} matching keys")
    hyp = out / "dev.hyp"
    hyp.write_text("".join(" ".join([key, *(symbols[i] for i in values)]) + "\n" for key, values in sorted(hypotheses.items())))
    run("wer", [["compute-wer", "--mode=strict", f"ark:{data}/text", f"ark:{hyp}"]])
    metrics = (logs / "wer.log").read_text().splitlines()[1:]
    stages = {f.stem: json.loads(f.read_text()) for f in sorted(logs.glob("*.json")) if f.stem != "select.0"}
    trains = [s for name, s in stages.items() if name.startswith("train.")]
    result = {"wer": metrics, "utterances": len(refs), "reference_words": sum(map(len, refs.values())),
              "model_sha256": checksum(acoustic), "training_iterations": 6, "training_jobs": 21,
              "optimizer": manifest["optimizer"], "host": platform.platform(), "bin_dir": str(bin_dir),
              "max_concurrent_jobs": args.max_jobs, "blas_threads_per_job": args.blas_threads,
              "timings_s": {name: record["elapsed_s"] for name, record in stages.items()}}
    training_objectives = {}
    for label, record in stages.items():
        if label.startswith(("train.", "diagnostic.")):
            log = Path(record["log"]).read_text()
            mmi = re.search(r"Overall average objective function for 'output-default' is ([-+0-9.eE]+) over ([-+0-9.eE]+) frames", log)
            aux = re.search(r"Auxiliary xent objective per frame = ([-+0-9.eE]+)", log)
            if mmi and aux:
                training_objectives[label] = {"lf_mmi": float(mmi[1]), "xent": float(aux[1]), "frames": int(float(mmi[2]))}
    result["objectives"] = training_objectives
    result["training_output_frames"] = sum(v["frames"] for k, v in training_objectives.items() if k.startswith("train."))
    if all("start_epoch" in s for s in trains):
        result["elapsed_between_first_and_last_job_s"] = max(s["end_epoch"] for s in trains) - min(s["start_epoch"] for s in trains)
    if all("start_epoch" in s for s in stages.values()):
        result["elapsed_end_to_end_s"] = max(s["end_epoch"] for s in stages.values()) - min(s["start_epoch"] for s in stages.values())
    save(out / "result.json", result)
    print("\n".join(metrics))


if __name__ == "__main__":
    main()
