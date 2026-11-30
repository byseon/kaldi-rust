"""Run mini LibriSpeech's native chain2 TDNN on CPU after the GMM recipe.

The source recipe must contain the trained tri3b model, speaker-normalized data
and the official tgsmall/tglarge language models. Generated features, iVectors,
egs, models, lattices and logs all live under the separate work directory.
"""
import argparse
import filecmp
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
import zipfile

from run_mini_librispeech import REVISION, RUN_SHA256, best_score


PINNED_SCRIPTS = {
    "run.sh": RUN_SHA256,
    "local/chain2/run_tdnn.sh": "a9bb240dcdc998d8bf08ec33804791a6ad85974e99c6c1fbc0d137695745b4f8",
    "steps/chain2/train.sh": "3c2796ae812a93307df6a2721752cc6a25bb9e7a774675dab1b4ba336e06ef5e",
    "steps/lmrescore_const_arpa.sh": "dd8246e441d3a44c75d4fa06c9642aeefc9b8577b4d693353aee5c9909d5c125",
}


def verify_source_scripts(source):
    for name, expected in PINNED_SCRIPTS.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"expected {name} from Kaldi revision {REVISION}")


def verify_scores(s5):
    directory = s5 / "exp/chain2/tdnn1a_sp"
    model = directory / "final.mdl"
    if not model.is_file() or model.stat().st_size == 0:
        raise ValueError(f"missing trained chain model: {model}")
    scores = {lm: best_score(directory / f"decode_{lm}_dev_clean_2", 20138, 1089)
              for lm in ("tgsmall", "tglarge")}
    return {"scores": scores, "model_bytes": model.stat().st_size, "reference_sentences": 1089}


def verify_run(s5, work):
    evidence = verify_scores(s5)
    experiment = s5 / "exp/chain2/tdnn1a_sp"
    schedule = (experiment / "schedule.txt").read_text().splitlines()
    n = len(schedule)
    if not n or f"will train for 4.0 epochs = {n} iterations" not in (work / "tdnn.log").read_text():
        raise ValueError("missing four-epoch training schedule")
    jobs, frames = [], 0
    for i, line in enumerate(schedule):
        entry = re.match(r"iter=(\d+); num_jobs=(\d+);", line)
        if not entry or int(entry[1]) != i or int(entry[2]) == 0:
            raise ValueError(f"invalid training schedule at iteration {i}")
        count = int(entry[2])
        jobs.append(count)
        for j in range(1, count + 1):
            path = experiment / f"log/train.{i}.{j}.log"
            log = path.read_text()
            obj = re.search(r"Overall average objective function for 'output-default' is (.*?) over (\d+) frames", log)
            if (not obj or not math.isfinite(float(obj[1].split()[-1])) or int(obj[2]) == 0
                    or "# Ended (code 0)" not in log or "--use-gpu=no" not in log):
                raise ValueError(f"missing successful CPU training update: {path}")
            frames += int(obj[2])
    def count(path, name):
        match = re.search(rf"(?m)^{name} (\d+)$", path.read_text())
        if match is None or int(match[1]) == 0:
            raise ValueError(f"missing {name} in {path}")
        return int(match[1])
    archives = count(experiment / "egs/info.txt", "num_scp_files")
    shifts = count(experiment / "init/info.txt", "frame_subsampling_factor")
    # The pinned scheduler rounds the number of iterations to an integer. With
    # two archives, three frame shifts, and the 2-to-5 job ramp, it executes 21
    # of the nominal 24 shard visits requested by --num-epochs=4.0.
    evidence["training"] = dict(requested_epochs=4.0, iterations=n, jobs_per_iteration=jobs,
                                successful_jobs=sum(jobs), objective_frames=frames,
                                expanded_archives_per_epoch=archives*shifts,
                                complete_expanded_archive_passes=sum(jobs)/(archives*shifts))
    evidence["cpu_scheduling"] = json.loads((work / "cpu-scheduling.json").read_text())
    return evidence


def record(path, summary):
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(path)


def provision_sox(repodata, tool_dir):
    """Install a private SoX for Apple Silicon from a local conda-forge index."""
    binary = tool_dir / "bin/sox"
    if binary.exists() and subprocess.run([binary, "--version"], capture_output=True).returncode == 0:
        return
    index = json.loads(subprocess.check_output(["zstd", "-dc", repodata]))
    entries = index["packages"] | index["packages.conda"]
    specs = {"sox": "14.4.2-h6ac6df2_1021", "lame": "3.100", "mad": "0.15.1b",
             "libflac": "1.5.", "libogg": "1.3.", "libvorbis": "1.3.",
             "libopus": "1.6.", "mpg123": "1.32.", "libsndfile": "1.2.2-hf95f74e_2",
             "libpng": "1.6.", "libzlib": "1.3.", "liblzma": "5.8.",
             "libcxx": "23.", "libiconv": "1.18"}
    cache = tool_dir / "packages"
    cache.mkdir(parents=True, exist_ok=True)
    for name, version in specs.items():
        choices = [(v["timestamp"], k, v) for k, v in entries.items()
                   if v["name"] == name and k.startswith(f"{name}-{version}")]
        _, filename, record = max(choices)
        path = repodata.parent / filename
        if not path.exists():
            path = cache / filename
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                subprocess.run(["curl", "-fsSL", "--retry", "3",
                                "https://conda.anaconda.org/conda-forge/osx-arm64/" + filename,
                                "-o", path], check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"package checksum mismatch: {filename}")
        if filename.endswith(".conda"):
            with zipfile.ZipFile(path) as z:
                payload = next(n for n in z.namelist() if n.startswith("pkg-"))
                tarball = subprocess.check_output(["zstd", "-dc"], input=z.read(payload))
                subprocess.run(["tar", "-xf", "-", "-C", tool_dir], input=tarball, check=True)
        else:
            subprocess.run(["tar", "-xf", path, "-C", tool_dir], check=True)
    subprocess.run([binary, "--version"], check=True)


def link_directory_contents(source, target, exclude=()):
    target.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        if entry.name in exclude:
            continue
        dest = target / entry.name
        if not dest.exists() and not dest.is_symlink():
            dest.symlink_to(entry.resolve())


def configure_schedule_reader(source, s5):
    # Apple's Bash 3.2 can source /dev/fd/* before the producer writes a line,
    # silently leaving the variables unset. Finish reading before sourcing the
    # exact same upstream-generated assignments (including its shell arrays).
    if os.uname().sysname != "Darwin":
        return
    shared = (source / "steps/chain2").resolve()
    private = s5 / "steps/chain2"
    if private.is_symlink() and private.resolve() == shared:
        private.unlink()
    link_directory_contents(shared, private, exclude={"train.sh"})
    contents = (shared / "train.sh").read_text()
    substitutions = {
        '. <(head -n 1 $dir/schedule.txt)': 'eval "$(head -n 1 "$dir/schedule.txt")"',
        '. <(grep "^iter=$x;" $dir/schedule.txt)': 'eval "$(grep "^iter=$x;" "$dir/schedule.txt")"',
    }
    for old, new in substitutions.items():
        if contents.count(old) != 1:
            raise ValueError("unrecognized upstream training schedule reader")
        contents = contents.replace(old, new)
    script = private / "train.sh"
    if script.is_symlink():
        script.unlink()
    if not script.exists() or script.read_text() != contents:
        script.write_text(contents)
        script.chmod(0o755)


def isolate_graph_cache(source, work, s5):
    # mkgraph writes CLG and other derived objects under the language directory.
    # Keep the immutable inputs linked and give this run its own scratch path.
    language = s5 / "data/lang_test_tgsmall"
    if language.is_symlink() and language.resolve() == source / "data/lang_test_tgsmall":
        language.unlink()
    link_directory_contents(source / "data/lang_test_tgsmall", language, exclude={"tmp"})
    (language / "tmp").mkdir(exist_ok=True)
    wsj = work / "egs/wsj"
    if not wsj.exists():
        wsj.symlink_to(source.parents[1] / "wsj")


def initialize(source, work, runtime, sox_bin, jobs, python):
    marker = work / "cpu-config.json"
    config = dict(source=str(source), runtime=str(runtime), jobs=jobs, python=str(python),
                  sox_bin=str(sox_bin))
    s5 = work / "egs/mini_librispeech/s5"
    if marker.exists():
        if json.loads(marker.read_text()) != config:
            raise ValueError(f"CPU run configuration differs from {marker}")
        isolate_graph_cache(source, work, s5)
        return s5
    if s5.exists():
        raise ValueError(f"existing unmarked recipe directory: {s5}")
    for file in ["exp/tri3b/final.mdl", "data/train_clean_5/feats.scp", "data/dev_clean_2/feats.scp",
                 "data/lang_test_tgsmall/G.fst"]:
        if not (source / file).is_file():
            raise FileNotFoundError(source / file)
    for folder in ("data", "exp", "steps"):
        (s5 / folder).mkdir(parents=True, exist_ok=True)
    for name in ("train_clean_5", "dev_clean_2", "lang"):
        shutil.copytree(source / "data" / name, s5 / "data" / name,
                        ignore=shutil.ignore_patterns("split[0-9]*"))
    isolate_graph_cache(source, work, s5)
    large = source / "data/lang_test_tglarge"
    if (large / "G.carpa").exists():
        (s5 / "data/lang_test_tglarge").symlink_to(large)
    else:
        candidate = source / "data/lang_nosp_test_tglarge"
        for dictionary in ("words.txt", "oov.int"):
            if not filecmp.cmp(source / "data/lang" / dictionary, candidate / dictionary, shallow=False):
                raise ValueError(f"tglarge symbol mismatch: {dictionary}")
        if not (candidate / "G.carpa").is_file():
            raise FileNotFoundError(candidate / "G.carpa")
        link_directory_contents(source / "data/lang", s5 / "data/lang_test_tglarge")
        (s5 / "data/lang_test_tglarge/G.carpa").symlink_to(candidate / "G.carpa")
    (s5 / "exp/tri3b").symlink_to(source / "exp/tri3b")
    (s5 / "conf").symlink_to(source / "conf")
    (s5 / "utils").symlink_to((source / "utils").resolve())
    link_directory_contents((source / "steps").resolve(), s5 / "steps")
    script = s5 / "steps/lmrescore_const_arpa.sh"
    text = script.read_text()
    help_text = subprocess.run([runtime / "fstproject", "--help"], capture_output=True, text=True)
    if "--project_type" in help_text.stdout + help_text.stderr:
        script.unlink()
        script.write_text(text.replace("--project_output=true", "--project_type=output"))
        script.chmod(0o755)
    shutil.copytree(source / "local", s5 / "local", symlinks=True)
    (s5 / "local/chain2/run_tdnn.sh").resolve(strict=True)
    tdnn = s5 / "local/chain2/tuning/run_tdnn_1a.sh"
    script = tdnn.read_text()
    script, changes = re.subn(r'^if ! cuda-compiled; then\n.*?^fi\n', '', script, count=1,
                              flags=re.MULTILINE | re.DOTALL)
    anchor = "steps/chain2/train.sh " + chr(92)
    if changes != 1 or script.count(anchor) != 1:
        raise ValueError("unrecognized upstream chain2 driver")
    tdnn.write_text(script.replace(anchor, "steps/chain2/train.sh --use-gpu no " + chr(92)))
    # Scripts sometimes look for KALDI_ROOT/src or tools. Outputs remain in s5.
    (work / "tools").symlink_to(source.parents[2] / "tools")
    (work / "src").symlink_to(source.parents[2] / "src")
    compat = work / "command-bin"
    compat.mkdir(exist_ok=True)
    for name in ("python", "python3"):
        wrapper = compat / name
        wrapper.write_text("#!/bin/sh\nexec " + shlex.quote(str(python)) + ' "$@"\n')
        wrapper.chmod(0o755)
    shutil.copyfile(source / "path.sh", s5 / "path.sh")
    with (s5 / "path.sh").open("a") as f:
        parts = [str(compat), str(runtime), str(sox_bin)]
        f.write("\nexport PATH=" + shlex.quote(":".join(parts)) + ':"$PATH"\n')
    (s5 / "cmd.sh").write_text("".join(
        f"export {name}_cmd='run.pl --max-jobs-run {jobs}'\n"
        for name in ("train", "decode", "mkgraph", "cuda")))
    marker.write_text(json.dumps(config, indent=2) + "\n")
    return s5


def check_trainer_blas(s5, work, runtime, threads):
    """Compare four genuine, identical LF-MMI minibatches from this recipe."""
    experiment = s5 / "exp/chain2/tdnn1a_sp"
    probe = work / "blas-check"
    probe.mkdir(exist_ok=True)
    lib = probe / "lib"
    lib.mkdir(exist_ok=True)
    dylib = lib / "libcblas.3.dylib"
    # Re-export Apple's CBLAS ABI under the install name the conda Kaldi
    # executable requests. Its Fortran LAPACK and all other libraries stay stock.
    temporary = lib / f"libcblas.{os.getpid()}.tmp"
    subprocess.run(["clang", "-dynamiclib", "-x", "c", "-", "-Wl,-reexport_framework,Accelerate",
                    "-framework", "Accelerate", "-Wl,-install_name,@rpath/libcblas.3.dylib",
                    "-o", temporary], input=b"", check=True)
    temporary.replace(dylib)
    source = experiment / "egs/train.1.scp"
    rows = [line for line in source.read_text().splitlines()
            if "-22-141-16-v1" in line.split()[0]][:256]
    if len(rows) != 256:
        raise ValueError("expected 256 examples of the recipe's 141-frame chunk size")
    (probe / "examples.scp").write_text("\n".join(rows) + "\n")
    env = {**os.environ, "PATH": str(runtime) + ":" + os.environ["PATH"],
           "OPENBLAS_NUM_THREADS": str(threads), "VECLIB_MAXIMUM_THREADS": str(threads)}
    def run(name, *args, log, overrides=None):
        with (probe / log).open("w") as out:
            subprocess.run([runtime / name, *args], cwd=s5, env={**env, **(overrides or {})},
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        return (probe / log).read_text()
    run("nnet3-chain-merge-egs", "--minibatch-size=64", f"scp:{probe}/examples.scp",
        f"ark:{probe}/merged.ark", log="merge.log")
    run("nnet3-copy", "--learning-rate=0.002", experiment / "init/default.raw", probe / "initial.raw", log="copy.log")
    report = {}
    for vendor in ("openblas", "accelerate"):
        output = probe / f"{vendor}.raw"
        start = time.monotonic()
        extra = {"DYLD_LIBRARY_PATH": str(lib), "DYLD_PRINT_LIBRARIES": "1"} if vendor == "accelerate" else {}
        log = run("nnet3-chain-train2", "--use-gpu=no", "--srand=0", "--print-interval=1", "--apply-deriv-weights=false",
                  "--leaky-hmm-coefficient=0.1", "--xent-regularize=0.1", "--max-param-change=2",
                  "--l2-regularize-factor=0.5", probe / "initial.raw", experiment / "egs/misc",
                  f"ark:{probe}/merged.ark", output, overrides=extra, log=f"{vendor}.log")
        elapsed = time.monotonic() - start
        if vendor == "accelerate" and str(dylib) not in log:
            raise ValueError("trainer did not load the private Accelerate CBLAS library")
        objective = re.search(r"Overall average objective function for 'output-default' is (.*?) over (\d+) frames", log)
        first = re.search(r"'output-default' for minibatches 0-0 is (.*?) over ", log)
        if objective is None or first is None:
            raise ValueError(f"no chain objective in {vendor} trainer log")
        progress = run("nnet3-show-progress", "--use-gpu=no", probe / "initial.raw", output, log=f"{vendor}-weights.log")
        delta = re.search(r"Parameter differences per layer are \[ ([^\]]+)", progress)
        weights = [float(pair.split(":")[1]) for pair in delta[1].split()] if delta else []
        value = float(objective[1].split()[-1])
        if not (math.isfinite(value) and weights and all(math.isfinite(x) for x in weights) and max(weights) > 0):
            raise ValueError(f"expected finite objective and changed model parameters for {vendor}")
        report[vendor] = dict(objective=value, first_objective=float(first[1].split()[-1]),
                              frames=int(objective[2]), seconds=elapsed,
                              max_layer_weight_change=max(weights), threads=threads)
    a, b = report["openblas"], report["accelerate"]
    # Before any update the forward objective should agree. Natural-gradient
    # updates from a newly initialized model are sensitive to rounding, so
    # measure their cumulative change in nats/frame separately.
    if (a["frames"] != b["frames"] or not math.isclose(a["first_objective"], b["first_objective"], abs_tol=1e-4)
            or abs(a["objective"] - b["objective"]) > 0.02
            or b["seconds"] >= a["seconds"]):
        raise ValueError(f"CBLAS equivalence/performance check failed: {report}")
    record(probe / "result.json", report)
    print(json.dumps(report, indent=2))


def limit_cpu_trainers(work, runtime, jobs, blas_threads=None, blas_vendor=None):
    # chain2 starts separate run.pl instances for training and diagnostics.
    # run.pl's array limit alone does not bound these independent processes.
    slots = work / "cpu-slots"
    slots.mkdir(exist_ok=True)
    history_file = work / "cpu-scheduling.json"
    history = json.loads(history_file.read_text()) if history_file.is_file() else []
    previous = history[-1]["trainer_blas_threads"] if history else 1
    threads = previous if blas_threads is None else blas_threads
    previous_vendor = history[-1].get("trainer_cblas", "openblas") if history else "openblas"
    vendor = blas_vendor or previous_vendor
    blas_env = {"OPENBLAS_NUM_THREADS": str(threads)}
    if vendor == "accelerate":
        lib = work / "blas-check/lib"
        if not (lib / "libcblas.3.dylib").is_file() or not (lib.parent / "result.json").is_file():
            raise ValueError("run --check-trainer-blas successfully before enabling Accelerate")
        blas_env.update(DYLD_LIBRARY_PATH=str(lib), VECLIB_MAXIMUM_THREADS=str(threads))
    if not history or previous != threads or previous_vendor != vendor:
        history.append(dict(changed=time.time(), preparation_blas_threads=1,
                            max_simultaneous_trainers=jobs, trainer_blas_threads=threads, trainer_cblas=vendor))
        record(history_file, history)
    template = '''#!/usr/bin/env python3
import fcntl, os, sys, time
from pathlib import Path
slots = Path(%r)
while True:
    for i in range(%d):
        fd = os.open(slots / str(i), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        os.set_inheritable(fd, True)
        os.environ.update(%r)
        os.execv(%r, [%r, *sys.argv[1:]])
    time.sleep(0.25)
'''
    for name in ("nnet3-chain-train2", "nnet3-chain-combine2"):
        tool = str(runtime / name)
        runner = work / "command-bin" / name
        temporary = runner.with_name(f"{name}.{os.getpid()}.tmp")
        temporary.write_text(template % (str(slots), jobs, blas_env, tool, tool))
        temporary.chmod(0o755)
        temporary.replace(runner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="trained native mini_librispeech/s5")
    parser.add_argument("work", type=Path, help="new independent directory on a volume with space for egs")
    parser.add_argument("--runtime-bin", type=Path, required=True, help="native Kaldi and OpenFst executables")
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=2)
    parser.add_argument("--trainer-blas-threads", type=int, choices=range(1, 17),
                        help="OpenBLAS threads per trainer (initially 1); changes apply to new jobs")
    parser.add_argument("--trainer-cblas", choices=("openblas", "accelerate"),
                        help="trainer-only CBLAS backend (initially openblas)")
    parser.add_argument("--check-trainer-blas", action="store_true",
                        help="compare OpenBLAS and Apple Accelerate on four real LF-MMI minibatches")
    parser.add_argument("--python", type=Path, default=Path(shutil.which("python3")))
    parser.add_argument("--conda-repodata", type=Path, help="compressed osx-arm64 conda-forge index for private SoX")
    parser.add_argument("--prepare-only", action="store_true", help="configure the private recipe without starting jobs")
    parser.add_argument("--verify-only", action="store_true", help="validate and report an existing completed run")
    parser.add_argument("--stage", type=int, default=0, help="chain2 substage for resuming")
    parser.add_argument("--train-stage", type=int, default=-10, help="trainer stage for resuming")
    args = parser.parse_args()
    source, work, runtime = (p.resolve() for p in (args.source, args.work, args.runtime_bin))
    if source == work or source.is_relative_to(work) or work.is_relative_to(source):
        raise ValueError("work directory must be separate from the upstream recipe")
    verify_source_scripts(source)
    if args.verify_only:
        evidence = verify_run(work / "egs/mini_librispeech/s5", work)
        record(work / "verification.json", evidence)
        print(json.dumps(evidence, indent=2))
        return
    work.mkdir(parents=True, exist_ok=True)
    if args.conda_repodata:
        tool_dir = work / "sox-runtime"
        provision_sox(args.conda_repodata.resolve(), tool_dir)
        sox_bin = tool_dir / "bin"
    else:
        sox = shutil.which("sox")
        if not sox:
            raise ValueError("install SoX or pass --conda-repodata")
        sox_bin = Path(sox).parent
    s5 = initialize(source, work, runtime, sox_bin, args.jobs, args.python.absolute())
    configure_schedule_reader(source, s5)
    if args.check_trainer_blas:
        check_trainer_blas(s5, work, runtime, args.trainer_blas_threads or 3)
        return
    limit_cpu_trainers(work, runtime, args.jobs, args.trainer_blas_threads, args.trainer_cblas)
    if args.prepare_only:
        return
    scratch = work / "tmp"
    scratch.mkdir(exist_ok=True)
    env = {**os.environ, "TMPDIR": str(scratch), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = ["bash", "local/chain2/run_tdnn.sh", "--stage", str(args.stage),
           "--train-stage", str(args.train_stage)]
    summary = {"command": cmd, "state": "running", "backend": "native-kaldi-cpu",
               "work": str(s5), "jobs": args.jobs, "started": time.time(), "driver_pid": os.getpid()}
    result = work / "result.json"
    record(result, summary)
    with (work / "tdnn.log").open("ab", buffering=0) as log:
        log.write(f"\n{time.asctime()}  {shlex.join(cmd)}\n".encode())
        run = subprocess.run(cmd, cwd=s5, env=env, stdout=log, stderr=subprocess.STDOUT)
    status = run.returncode
    if run.returncode == 0:
        try:
            summary.update(verify_run(s5, work))
        except (OSError, ValueError) as exc:
            summary["validation_error"] = str(exc)
            status = 1
    summary["cpu_scheduling"] = json.loads((work / "cpu-scheduling.json").read_text())
    summary.update(state="completed" if status == 0 else "failed",
                   exit_code=status, recipe_exit_code=run.returncode, finished=time.time())
    record(result, summary)
    print(json.dumps(summary, indent=2))
    raise SystemExit(status)


if __name__ == "__main__":
    main()
