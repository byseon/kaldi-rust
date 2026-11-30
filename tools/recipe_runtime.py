"""Run trusted, pinned Kaldi drivers with an isolated collection of wheel commands."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile

from run_mini_librispeech import REVISION, best_score, read_table, rust_entry_points, upstream_tools

TARBALL_SHA256 = "fd77fa31e8f21ccbc050bd0ee9ab80e3e0d83ad827b4e5a4d9a4cf7144ff62c1"
# OpenFst is built outside the Kaldi Makefiles. Include command names even
# when the corresponding program has no implementation in the wheel.
OPENFST = """farcompilestrings farconvert farcreate farencode farequal farextract farinfo farisomorphic farprintstrings
fstarcsort fstclosure fstcompile fstcompose fstcompress fstconcat fstconnect fstconvert
fstdeterminize fstdifference fstdisambiguate fstdraw fstencode fstepsnormalize fstequal fstequivalent
fstinfo fstintersect fstinvert fstisomorphic fstlinear fstloglinearapply fstmap fstminimize fstprint
fstproject fstprune fstpush fstrandgen fstrelabel fstreplace fstreverse
fstreweight fstrmepsilon fstshortestdistance fstshortestpath fstsymbols fstsynchronize fsttopsort
fstspecial fstunion mpdtcompose mpdtexpand mpdtinfo mpdtreverse
pdtcompose pdtexpand pdtinfo pdtreplace pdtreverse pdtshortestpath""".split()


def pinned_sources(root, archive, dest):
    """Materialize only scripts, configuration, and Makefiles from the pin."""
    if archive is not None and not archive.is_file():
        raise ValueError(f"source archive does not exist: {archive}")
    archive = archive or root.parent / "kaldi-source.tar.gz"
    with tempfile.TemporaryFile() as git_tar:
        if archive.is_file():
            digest = hashlib.sha256()
            with archive.open("rb") as stream:
                for block in iter(lambda: stream.read(1048576), b""):
                    digest.update(block)
            if digest.hexdigest() != TARBALL_SHA256:
                raise ValueError(f"unexpected archive checksum: {archive}")
            source = tarfile.open(archive, "r:gz")
        else:
            subprocess.run(["git", "-C", root, "archive", "--prefix=kaldi/", REVISION,
                            "egs", "scripts", "tools/config", "src", "CMakeLists.txt"], stdout=git_tar, check=True)
            git_tar.seek(0)
            source = tarfile.open(fileobj=git_tar, mode="r:")
        with source:
            executable_sources = {}
            for member in source:
                parts = Path(member.name).parts[1:]
                if not parts or parts[0] not in {"egs", "scripts", "tools", "src", "CMakeLists.txt"}:
                    continue
                if (len(parts) == 3 and parts[0] == "src" and parts[1].endswith("bin")
                        and parts[2].endswith(".cc") and member.isfile()):
                    executable_sources.setdefault(parts[1], []).append(parts[2])
                    continue
                if parts[0] == "tools" and parts[:2] != ("tools", "config"):
                    continue
                if parts[0] == "src" and not (len(parts) == 3 and parts[1].endswith("bin") and parts[2] == "Makefile"):
                    continue
                if ".." in parts:
                    raise ValueError(f"unsafe archive path: {member.name}")
                path = dest.joinpath(*parts)
                path.parent.mkdir(exist_ok=True, parents=True)
                if member.isdir():
                    path.mkdir(exist_ok=True)
                elif member.issym():
                    if Path(member.linkname).is_absolute() or not (path.parent / member.linkname).resolve().is_relative_to(dest):
                        raise ValueError(f"unsafe archive symlink: {member.name}")
                    path.symlink_to(member.linkname)
                elif member.isfile():
                    with source.extractfile(member) as content, path.open("xb") as out:
                        shutil.copyfileobj(content, out)
                    # Only interpreter scripts from the pin are executable.
                    with path.open("rb") as stored:
                        header = stored.read(2)
                    path.chmod(0o755 if member.mode & 0o111 and (header == b"#!" or path.suffix == ".sh") else 0o644)
                else:
                    raise ValueError(f"unsupported archive member: {member.name}")
            (dest / "src/.cmake-binary-sources.json").write_text(json.dumps(executable_sources))


def command_paths(work, bin_dir):
    guard = work / ".commands"
    guard.mkdir()
    missing = work / "missing-commands.log"
    sentinel = guard / ".missing"
    sentinel.write_text('#!/bin/sh\nname=${0##*/}\necho "$name" >> ' + shlex.quote(str(missing))
                        + '\necho "Missing wheel executable: $name" >&2\nexit 127\n')
    sentinel.chmod(0o755)
    version, entries = rust_entry_points(bin_dir)
    groups = upstream_tools(work)
    groups["openfst"] = OPENFST
    groups["wheel"] = set(entries) - set().union(*groups.values())
    for group, names in groups.items():
        directory = guard if group == "wheel" else work / ("tools/openfst/bin" if group == "openfst" else "src/" + group)
        directory.mkdir(parents=True, exist_ok=True)
        for name in sorted(set(names)):
            wrapper = guard / name
            if not wrapper.exists():
                if name in entries and os.access(bin_dir / name, os.X_OK):
                    module, method = entries[name].split(":")
                    if not module.startswith("kaldi_rust.") or not all(p.isidentifier() for p in [*module.split("."), method]):
                        raise ValueError(f"unexpected wheel entry point {entries[name]}")
                    code = f"from {module} import {method}; import sys; sys.exit({method}())"
                    wrapper.write_text(
                        f"#!/bin/sh\necho {shlex.quote(name)} >> {shlex.quote(str(work / 'wheel-commands.log'))}\n"
                        f"exec {shlex.quote(str(bin_dir / 'python'))} -I -c {shlex.quote(code)} \"$@\"\n"
                    )
                    wrapper.chmod(0o755)
                else:
                    wrapper.symlink_to(sentinel)
            if directory != guard:
                (directory / name).symlink_to(wrapper)
    return version, guard


def utility_paths(work, python, guard):
    """Expose tools already on PATH without exposing native Kaldi/OpenFst command names."""
    directory = work / ".utilities"
    directory.mkdir()
    reserved = {p.name for p in guard.iterdir()} | {"python", "python3"}
    for prefix in os.get_exec_path():
        base = Path(prefix)
        if not base.is_absolute() or not base.is_dir():
            continue
        for tool in base.iterdir():
            if tool.name in reserved or tool.name.startswith("."):
                continue
            if tool.is_file() and os.access(tool, os.X_OK):
                (directory / tool.name).symlink_to(tool)
                reserved.add(tool.name)
    for name in ("python", "python3"):
        (directory / name).symlink_to(python)
    return directory


def portable_best_wer(work, utilities):
    # The upstream final sed expression treats 's' as whitespace with BSD sed,
    # which corrupts 'ins', 'sub' and any scoring filename containing an 's'.
    if not (utilities / "sed").is_file():
        return
    probe = subprocess.run([utilities / "sed", "-e", r"s|\s\s*| |g"],
                           input="yesno  test\n", capture_output=True, text=True, check=True)
    if probe.stdout == "yesno test\n":
        return
    script = work / "egs/wsj/s5/utils/best_wer.sh"
    lines = script.read_text().splitlines()
    old, = (i for i, line in enumerate(lines) if line.startswith(r"  sed -e 's|\s\s*| |g'"))
    lines[old] = "  sed -e 's/[[:space:]][[:space:]]*/ /g' -e 's/:[[:space:]]*$//' -e 's/[[:space:]]*$//'"
    lines.insert(1, "# Modified by kaldi-rust to use POSIX whitespace classes with BSD sed.")
    script.write_text("\n".join(lines) + "\n")


def verify_yesno(recipe):
    data = recipe / "data"
    model = recipe / "exp/mono0a"
    decode = model / "decode_test_yesno"
    for name in ("train_yesno", "test_yesno"):
        text = read_table(data / name / "text")
        if not text or text.keys() != read_table(data / name / "feats.scp").keys():
            raise ValueError(f"incomplete feature coverage for {name}")
    for artifact in (model / "final.mdl", model / "graph_tgpr/HCLG.fst", decode / "lat.1.gz",
                     decode / "scoring_kaldi/wer_details/per_utt", decode / "scoring_kaldi/wer_details/wer_bootci"):
        if not artifact.is_file() or not artifact.stat().st_size:
            raise ValueError(f"missing recipe artifact {artifact}")
    refs = read_table(data / "test_yesno/text")
    score = best_score(decode, sum(len(line.split()) for line in refs.values()), len(refs))
    return {"training_utterances": len(read_table(data / "train_yesno/text")), "test_utterances": len(refs), **score}


def run_generic(args, driver, forwarded):
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    pinned_sources(args.kaldi_root.resolve(), args.source_archive, work)
    recipe = work / "egs" / args.recipe
    if not (recipe / driver).is_file():
        raise ValueError(f"driver absent at {REVISION}: {args.recipe}/{driver}")
    bin_dir = args.bin_dir.resolve()
    version, guard = command_paths(work, bin_dir)
    utilities = utility_paths(work, bin_dir / "python", guard)
    portable_best_wer(work, utilities)
    path = f"{guard}:{recipe / 'utils'}:{recipe}:{utilities}"
    for name, content in {
        "path.sh": f"export KALDI_ROOT={shlex.quote(str(work))}\nexport PATH={shlex.quote(path)}\n",
        "cmd.sh": "".join(f"export {n}_cmd='run.pl --max-jobs-run {args.max_jobs or 1}'\n"
                          for n in ("train", "decode", "mkgraph", "cuda")),
    }.items():
        dest = recipe / name
        if dest.is_symlink():
            dest.unlink()
        dest.write_text("# Generated by kaldi-rust for local wheel execution.\n" + content)
    if args.data and args.recipe == "yesno/s5":
        waves = sorted(args.data.glob("*.wav"))
        if not waves:
            raise ValueError("--data for yesno/s5 must contain the source WAV files")
        dest = recipe / "waves_yesno"
        dest.mkdir()
        for wave in waves:
            shutil.copyfile(wave, dest / wave.name)
    home = work / ".home"
    home.mkdir()
    env = {"PATH": path, "HOME": str(home), "LC_ALL": "C", "KALDI_ROOT": str(work),
           "PYTHONNOUSERSITE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if args.data:
        env["KALDI_RECIPE_DATA"] = str(args.data.resolve())
    command = [str(utilities / ("bash" if driver.endswith(".sh") else "python")), "./" + driver, *forwarded]
    if driver.endswith(".sh"):
        subprocess.run([command[0], "-n", command[1]], cwd=recipe, check=True)
    with (work / "run.log").open("wb") as log:
        result = subprocess.run(command, env=env, cwd=recipe, stdout=log, stderr=subprocess.STDOUT)
    missing_log = work / "missing-commands.log"
    missing = sorted(set(missing_log.read_text().splitlines())) if missing_log.exists() else []
    status = result.returncode or int(bool(missing))
    summary = {"backend": "rust", "wheel_version": version, "revision": REVISION, "recipe": args.recipe,
               "driver": driver, "driver_exit_code": result.returncode, "missing_commands": missing,
               "exit_code": status, "output_validation": "inspect recipe-specific artifacts", "log": str(work / "run.log")}
    usage = work / "wheel-commands.log"
    summary["wheel_commands_used"] = sorted(set(usage.read_text().splitlines())) if usage.is_file() else []
    if status == 0 and args.recipe == "yesno/s5" and driver == "run.sh":
        try:
            summary["results"] = verify_yesno(recipe)
            summary["output_validation"] = "verified features, model, graph, lattices and scoring"
        except (OSError, ValueError) as exc:
            status = summary["exit_code"] = 1
            summary["verification_error"] = str(exc)
    (work / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return status
