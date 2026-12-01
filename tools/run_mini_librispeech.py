"""Run the pinned Kaldi recipe in a fresh directory with an explicit backend."""

import argparse
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import struct
import sys
from pathlib import Path


REVISION = "e02e35f0254bb033fab73d1df99fc34123e31d56"
RUN_SHA256 = "3491a0d176179991288564b6d5a200244294f6ffecb3c6df05d5e6947a1c0312"


def upstream_tools(root):
    groups = {}
    cmake = root / "CMakeLists.txt"
    cmake_dirs = set(re.findall(r"add_subdirectory\(src/(\w*bin)\)",
                                cmake.read_text())) if cmake.is_file() else set()
    retained = root / "src/.cmake-binary-sources.json"
    source_names = json.loads(retained.read_text()) if retained.is_file() else {}
    for makefile in sorted((root / "src").glob("*bin/Makefile")):
        rules = makefile.read_text().replace("\\\n", " ")
        names = set()
        for line in re.findall(r"(?m)^\s*BINFILES\s*\+?=\s*(.*)$", rules):
            names.update(word for word in line.split("#")[0].split()
                         if re.fullmatch(r"[a-zA-Z0-9_.-]+", word))
        # The pinned CMake generator includes non-test .cc sources in executable directories.
        # Its tfrnnlm directory uses a handwritten CMakeLists and also declares both in Make.
        directory = makefile.parent
        if directory.name in cmake_dirs and directory.name != "tfrnnlmbin":
            files = source_names.get(directory.name)
            if files is None:
                files = [p.name for p in directory.glob("*.cc")]
            names.update(f[:-3] for f in files if not f.endswith("-test.cc") and f != "kenlm.cc")
        if names:
            groups[makefile.parent.name] = sorted(names)
    return groups


def rust_entry_points(bin_dir):
    # Use the installed wheel's entry points. Merely finding an executable under
    # this directory cannot prove it belongs to the port.
    probe = (
        "import json; from importlib.metadata import distribution; "
        "d = distribution('kaldi-rust'); "
        "print(json.dumps([d.version, {e.name:e.value for e in d.entry_points "
        "if e.group == 'console_scripts'}]))"
    )
    result = subprocess.run([bin_dir / "python", "-I", "-c", probe], check=True,
                            capture_output=True, text=True)
    return json.loads(result.stdout)


def openfst_projection(guard, candidates):
    # Kaldi's pinned LM rescoring scripts use --project_output. OpenFst
    # 1.8.4 renamed this external tool option to --project_type.
    for binary in candidates:
        if not binary or not Path(binary).is_file():
            continue
        help_text = subprocess.run([binary, "--help"], capture_output=True)
        help_text = help_text.stdout + help_text.stderr
        if b"--project_type" in help_text and b"--project_output" not in help_text:
            wrapper = guard / "fstproject"
            wrapper.write_text("#!/usr/bin/env python3\nimport os, sys\n"
                               "options = {'--project_output=true': '--project_type=output', "
                               "'--project_output=false': '--project_type=input', "
                               "'--project_output': '--project_type=output'}\n"
                               f"binary = {str(Path(binary).resolve())!r}\n"
                               "os.execv(binary, [binary, *(options.get(a, a) for a in sys.argv[1:])])\n")
            wrapper.chmod(0o755)
            return True
        return False
    return False


def best_score(directory, expected_words, expected_sentences):
    scores = []
    for path in directory.glob("wer_*"):
        if not path.is_file():
            continue
        text = path.read_text()
        score = re.search(r"(?m)^%WER ([\d.]+) \[ (\d+) / (\d+),", text)
        coverage = re.search(r"Scored (\d+) sentences, 0 not present in hyp\.", text)
        if (score and coverage and "[PARTIAL]" not in text
                and int(score[3]) == expected_words and int(coverage[1]) == expected_sentences):
            scores.append((float(score[1]), int(score[2]), path.name))
    if not scores:
        raise ValueError(f"no WER scoring all {expected_sentences} references in {directory}")
    wer, errors, filename = min(scores)
    return {"wer": wer, "word_errors": errors, "reference_words": expected_words, "file": filename}


def read_table(path):
    entries = {}
    for line in path.read_text().splitlines():
        key, value = line.split(maxsplit=1)
        if key in entries:
            raise ValueError(f"duplicate key {key} in {path}")
        entries[key] = value
    return entries


def verify_alignment(directory, frame_counts):
    lengths = {}
    for archive in sorted(directory.glob("ali.*.gz")):
        with gzip.open(archive, "rb") as records:
            data = records.read()
        pos = 0
        while pos < len(data):
            end = data.find(b" ", pos)
            if end < 0:
                raise ValueError(f"invalid alignment key in {archive}")
            key = data[pos:end].decode()
            pos = end + 1
            if data.startswith(b"\0B", pos):
                if len(data)-pos < 7:
                    raise ValueError(f"truncated alignment vector for {key}")
                width, n = struct.unpack_from("<Bi", data, pos+2)
                pos += 7
                if width != 4 or n <= 0 or 5*n > len(data)-pos:
                    raise ValueError(f"invalid alignment vector for {key}")
                ids = struct.iter_unpack("<Bi", memoryview(data)[pos:pos+5*n])
                valid = all(tag == 4 and value > 0 for tag, value in ids)
                pos += 5*n
            else:
                end = data.find(b"\n", pos)
                if end < 0:
                    end = len(data)
                words = data[pos:end].split()
                n = len(words)
                valid = n > 0 and all(s.isdigit() and int(s)>0 for s in words)
                pos = end+1
            if not valid or key in lengths:
                raise ValueError(f"invalid or duplicate alignment for {key} in {archive}")
            lengths[key] = n
    if lengths != {k: int(v) for k, v in frame_counts.items()}:
        raise ValueError(f"alignment keys or frame counts differ in {directory}")
    return {"utterances": len(lengths), "frames": sum(lengths.values())}


def verify_outputs(recipe, stop):
    evidence = {}
    if stop >= 2:
        for split, expected in (("train_clean_5", 1519), ("dev_clean_2", 1089)):
            data = recipe / "data" / split
            text = read_table(data / "text")
            frames = read_table(data / "utt2num_frames")
            if (len(text) != expected or frames.keys() != text.keys()
                    or read_table(data / "feats.scp").keys() != text.keys()
                    or any(int(n) <= 0 for n in frames.values())):
                raise ValueError(f"missing feature outputs in {split}")
            speakers = read_table(data / "spk2utt")
            if speakers.keys() != read_table(data / "cmvn.scp").keys():
                raise ValueError(f"missing speaker statistics in {split}")
            evidence[split] = {"utterances": len(frames), "frames": sum(map(int, frames.values())),
                               "cmvn_speakers": len(speakers)}
    for stage, experiment in ((3, "mono"), (4, "tri1"), (5, "tri2b"), (6, "tri3b")):
        model = recipe / "exp" / experiment / "final.mdl"
        if stage <= stop:
            if not model.is_file() or not model.stat().st_size:
                raise ValueError(f"missing trained model: {model}")
            evidence[experiment] = {"model_bytes": model.stat().st_size}
    if stop >= 3:
        frames = read_table(recipe / "data/train_clean_5/utt2num_frames")
        for stage, model in ((3, "mono"), (4, "tri1"), (5, "tri2b"), (7, "tri3b")):
            if stop >= stage:
                directory = recipe / f"exp/{model}_ali_train_clean_5"
                evidence[f"{model}_alignment"] = verify_alignment(directory, frames)
    if stop >= 8:
        text = (recipe / "data/dev_clean_2/text").read_text().splitlines()
        words = sum(len(line.split()) - 1 for line in text)
        for lm in ("tgsmall", "tgmed", "tglarge"):
            evidence[lm] = best_score(recipe / f"exp/tri3b/decode_{lm}_dev_clean_2", words, len(text))
    if stop == 9:
        tdnn = recipe / "exp/chain2/tdnn1a_sp"
        if not (tdnn / "final.mdl").is_file():
            raise ValueError(f"missing chain model: {tdnn}")
        evidence["chain"] = {lm: best_score(tdnn / f"decode_{lm}_dev_clean_2", words, len(text))
                             for lm in ("tgsmall", "tglarge")}
    return evidence


def prepare_downloaders(local):
    # Measure the target of a cache symlink. A cached archive can be on another volume.
    lm_size = """set -o pipefail; du -b $f 2>/dev/null | awk '{print $1}' || stat '-f %z' $f"""
    audio_size = """/bin/ls -l $data/$part.tar.gz | awk '{print $5}'"""
    changes = {
        "download_lm.sh": [(lm_size, 'wc -c < "$f"', 2)],
        "download_and_untar.sh": [(audio_size, 'wc -c < "$data/$part.tar.gz"', 1)],
    }
    if not shutil.which("wget") and shutil.which("curl"):
        changes["download_lm.sh"].append((
            "wget --no-check-certificate -O $dst_dir/$fname $base_url/$fname",
            'curl --fail --location --output "$dst_dir/$fname" "$base_url/$fname"', 1))
        changes["download_and_untar.sh"].extend([
            ("which wget", "command -v curl", 1), ("wget is not installed", "curl is not installed", 1),
            ("wget --no-check-certificate $full_url", 'curl --fail --location --output "$part.tar.gz" "$full_url"', 1),
        ])
    for name, replacements in changes.items():
        path = local / name
        source = path.read_text()
        for old, new, expected in replacements:
            if source.count(old) != expected:
                raise ValueError(f"unexpected pinned download helper {name}")
            source = source.replace(old, new)
        # The pinned helper may itself be a symlink. Replace its directory entry
        # in this private recipe and leave the original checkout intact.
        temporary = path.with_suffix(".local")
        temporary.write_text(source.replace("#!/usr/bin/env bash",
            "#!/usr/bin/env bash\n# Modified by kaldi-rust for archive size checks and available download utilities.", 1))
        temporary.chmod(0o755)
        temporary.replace(path)


def run(args):
    source = args.kaldi_root.resolve()
    original = source / "egs/mini_librispeech/s5"
    run_script = (original / "run.sh").read_bytes()
    if hashlib.sha256(run_script).hexdigest() != RUN_SHA256:
        raise ValueError(f"expected mini_librispeech/s5/run.sh from {REVISION}")
    groups = upstream_tools(source)
    work = args.work_dir.resolve()
    resume = args.resume_stage is not None
    recipe = work / "egs/mini_librispeech/s5"
    if resume:
        previous = json.loads((work / "result.json").read_text())
        if (previous["revision"] != REVISION or previous["backend"] != args.backend
                or previous["features_only"] or args.features_only
                or previous.get("data_root", str(args.data.resolve())) != str(args.data.resolve())):
            raise ValueError("work directory belongs to a different recipe, corpus or backend")
        verify_outputs(recipe, args.resume_stage - 1)
        attempts = work / "attempts"
        attempts.mkdir(exist_ok=True)
        index = len(list(attempts.iterdir())) + 1
        attempt = attempts / f"{index:03d}-stage{args.resume_stage}"
        attempt.mkdir()
        shutil.copy2(work / "result.json", attempt / "previous-result.json")
    else:
        attempt = work
        work.mkdir(parents=True, exist_ok=False)
        recipe.mkdir(parents=True)
        for sibling in (source / "egs").iterdir():
            if sibling.name != "mini_librispeech":
                (work / "egs" / sibling.name).symlink_to(sibling)
        shutil.copytree(original / "conf", recipe / "conf")
        shutil.copytree(original / "local", recipe / "local", symlinks=True)
        prepare_downloaders(recipe / "local")
        for name in ("steps", "utils"):
            (recipe / name).symlink_to((original / name).resolve())
        (work / "tools").symlink_to(source / "tools")

    # Resolve every Kaldi command individually. A C++ install inherited in PATH
    # must never satisfy a missing Rust command, including in nested shell pipes.
    guard = attempt / "bin"
    guard.mkdir()
    missing = guard / ".missing"
    missing_log = attempt / "missing-commands.log"
    missing.write_text('#!/bin/sh\n'
                       f'printf "%s\\n" "${{0##*/}}" >> {shlex.quote(str(missing_log))}\n'
                       'echo "Missing backend executable: $0" >&2\nexit 127\n')
    missing.chmod(0o755)
    available = set()
    bin_dir = args.bin_dir.resolve()
    version, entries = rust_entry_points(bin_dir) if args.backend == "rust" else (None, {})
    # OpenFst supplies these programs in upstream Kaldi's tools directory.
    # Graph construction under the Rust backend uses the wheel implementations.
    command_groups = dict(groups)
    graph_programs = ("fstcompile", "fstarcsort", "fstconvert", "fstprint", "fstproject",
                      "fstinfo", "fstcompose", "fstrandgen", "fstrmepsilon", "fsttopsort")
    if args.backend == "rust":
        command_groups["openfst-graph-tools"] = graph_programs
    for group, names in command_groups.items():
        for name in names:
            link = guard / name
            if link.exists() or link.is_symlink():
                continue
            command = bin_dir / name
            if args.backend == "rust":
                if name in entries and command.is_file() and os.access(command, os.X_OK):
                    module, function = entries[name].split(":")
                    if not (module.startswith("kaldi_rust.") and all(s.isidentifier() for s in module.split("."))
                            and function.isidentifier()):
                        raise ValueError(f"unexpected wheel entry point for {name}")
                    code = f"import sys; from {module} import {function}; sys.exit({function}())"
                    link.write_text(f'#!/bin/sh\nexec {shlex.quote(str(bin_dir / "python"))} '
                                    f'-I -c {shlex.quote(code)} "$@"\n')
                    link.chmod(0o755)
                    available.add(name)
                else:
                    link.symlink_to(missing)
                continue
            if args.backend == "reference" and not command.is_file():
                command = source / "src" / group / name
            target = command if command.is_file() and os.access(command, os.X_OK) else missing
            if target != missing:
                available.add(name)
            link.symlink_to(target)

    root = shlex.quote(str(work))
    projection_compat = args.backend == "reference" and openfst_projection(
        guard, [source / "tools/openfst/bin/fstproject", bin_dir / "fstproject", shutil.which("fstproject")])
    # Some recipe subprocesses source path.sh a second time.
    fst_path = '"$KALDI_ROOT/tools/openfst/bin":' if args.backend == 'reference' else ''
    (recipe / "path.sh").write_text(
        f"export KALDI_ROOT={root}\n"
        f'export PATH={shlex.quote(str(guard))}:"$PWD/utils":"$PWD":{fst_path}'
        f'{shlex.quote(str(args.bin_dir.resolve()))}:"$PATH"\n'
        'export LC_ALL=C PYTHONUNBUFFERED=1\n')
    runner = "run.pl" if args.max_jobs is None else f"run.pl --max-jobs-run {args.max_jobs}"
    (recipe / "cmd.sh").write_text(f"export train_cmd='{runner}' decode_cmd='{runner}' "
                                   f"mkgraph_cmd='{runner}' cuda_cmd='{runner}'\n")
    script = run_script.decode()
    if args.features_only:
        # Run the recipe's own stage-2 block with its normal inputs. Lexicon
        # compilation is independent of feature extraction and can be tested separately.
        before_dict = script.index("  local/prepare_dict.sh")
        before_mfcc = script.index("if [ $stage -le 2 ]; then")
        script = script[:before_dict] + "fi\n" + script[before_mfcc:]
        script = script.replace("stage=0\n", "stage=1\n")
    for stage in range(10):
        test = f"if [ $stage -le {stage} ]; then"
        if script.count(test) != 1:
            raise ValueError(f"unrecognized upstream stage {stage}")
        script = script.replace(test, f"if [ $stage -le {stage} ] && [ {stage} -le {args.stop_stage} ]; then")
    marked = script.replace("#!/usr/bin/env bash", "#!/usr/bin/env bash\n# Modified by kaldi-rust to select recipe stages.", 1)
    if resume and (recipe / "run.sh").read_text() not in (script, marked):
        raise ValueError("prepared run.sh differs from the requested pinned recipe and stop stage")
    if not resume:
        (recipe / "run.sh").write_text(marked)
    summary = {"revision": REVISION, "backend": args.backend, "features_only": args.features_only,
               "last_requested_stage": args.stop_stage, "start_stage": args.resume_stage or 0,
               "data_root": str(args.data.resolve()), "log_file": str((attempt/"run.log").relative_to(work)),
               "upstream_cli_count": len(set().union(*map(set, groups.values()))),
               "available_cli_count": len(available.intersection(set().union(*map(set, groups.values())))),
               "openfst_projection_compat": projection_compat}
    if version:
        summary["wheel_version"] = version
        summary["wheel_commands"] = sorted(available)
    inventory = {group: {name: name in available for name in names} for group, names in command_groups.items()}
    (attempt / "cli-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    command = ["bash", "run.sh", "--data", str(args.data.resolve()),
               "--data-url", "https://www.openslr.org/resources/31",
               "--lm-url", "https://www.openslr.org/resources/11"]
    if resume:
        command += ["--stage", str(args.resume_stage)]
    else:
        # Record the input identity before launching a long GMM run, so an
        # interrupted process can verify its artifacts and resume at stage 3–7.
        (work / "result.json").write_text(json.dumps({**summary, "exit_code": None}, indent=2) + "\n")
    with (attempt / "run.log").open("wb") as log:
        proc = subprocess.run(command, cwd=recipe, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    summary["exit_code"] = proc.returncode
    if missing_log.is_file():
        summary["missing_commands"] = sorted(set(missing_log.read_text().splitlines()))
        summary["exit_code"] = proc.returncode or 1
    if summary["exit_code"] == 0:
        try:
            summary["results"] = verify_outputs(recipe, args.stop_stage)
        except (OSError, ValueError) as exc:
            summary.update(exit_code=1, verification_error=str(exc))
    result = json.dumps(summary, indent=2) + "\n"
    (attempt / "result.json").write_text(result)
    if resume:
        (work / "result.json").write_text(result)
    print(json.dumps(summary, indent=2))
    return summary["exit_code"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("reference", "rust"), required=True)
    p.add_argument("--kaldi-root", type=Path, required=True, help="pinned upstream source tree")
    p.add_argument("--bin-dir", type=Path, required=True, help="backend executables directory")
    p.add_argument("--data", type=Path, required=True, help="shared SLR31/SLR11 download cache")
    p.add_argument("--work-dir", type=Path, required=True, help="new directory for this run")
    p.add_argument("--stop-stage", type=int, choices=range(10), default=9)
    p.add_argument("--resume-stage", type=int, choices=range(3, 10),
                   help="resume a previously prepared full run after verifying its earlier outputs")
    p.add_argument("--max-jobs", type=int, help="maximum concurrent jobs per run.pl invocation")
    p.add_argument("--features-only", action="store_true",
                   help="run official data preparation and stage 2 in isolation")
    args = p.parse_args()
    if args.max_jobs is not None and args.max_jobs < 1:
        p.error("--max-jobs must be positive")
    if args.resume_stage is not None and (args.features_only or args.resume_stage > args.stop_stage):
        p.error("resume-stage requires a full run and must be at most stop-stage")
    if args.features_only:
        args.stop_stage = 2
    sys.exit(run(args))
