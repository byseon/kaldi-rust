#!/usr/bin/env python3
"""Explore a Kaldi egs tree and launch a recipe in its expected working directory."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from run_mini_librispeech import REVISION, run as run_mini, rust_entry_points, upstream_tools
from recipe_runtime import run_generic


# Entry points documented upstream outside the usual run*.sh convention.
EXTRA = {
    "apiai_decode/s5": ("download-model.sh", "recognize-wav.sh"),
    "babel_multilang/s5": ("local/nnet3/run_tdnn_multilingual.sh",),
    "librispeech/s5": ("fairseq_ltlm/recipes/run.sh",),
    "material/s5": ("local/semisup/run.sh",),
}
MINI = "mini_librispeech/s5"


def command_report(groups, available, version, fmt, missing_only):
    upstream = set().union(*groups.values())
    present = upstream & available
    summary = f"kaldi-rust {version}: {len(present)}/{len(upstream)} Kaldi command names"
    if fmt == "markdown":
        yield "# Kaldi command inventory"
        yield ""
        yield summary + f", {len(upstream - present)} missing."
        yield ""
        yield (f"Source: [Kaldi executable directories](https://github.com/kaldi-asr/kaldi/tree/{REVISION}/src), "
               "including conditional Make and CMake targets. CMake also builds `apply-cmvn-online-cuda`. "
               "Installed names are executable console scripts owned by the "
               "selected wheel. Option coverage, model types and numerical agreement require execution tests.")
        yield ""
        yield "| Directory | Upstream | In wheel | Missing |"
        yield "| --- | ---: | ---: | ---: |"
        for group, names in groups.items():
            count = len(present.intersection(names))
            yield f"| `{group}` | {len(names)} | {count} | {len(names) - count} |"
        for group, names in groups.items():
            missing = sorted(set(names) - present)
            if missing:
                yield ""
                yield f"## Missing from `{group}`"
                yield ""
                yield ", ".join(f"`{name}`" for name in missing)
        if not missing_only:
            yield ""
            yield "## Installed Kaldi names"
            yield ""
            yield ", ".join(f"`{name}`" for name in sorted(present))
            yield ""
            yield "## Other wheel commands"
            yield ""
            yield ", ".join(f"`{name}`" for name in sorted(available - upstream))
        return
    yield summary
    for group, names in groups.items():
        for name in names:
            if name not in present or not missing_only:
                yield "\t".join((group, name, "wheel" if name in present else "missing"))
    if not missing_only:
        for name in sorted(available - upstream):
            yield "\t".join(("additional", name, "wheel"))


def catalog(egs):
    recipes = {}
    for recipe in sorted(egs.glob("*/*")):
        if recipe.is_dir():
            name = recipe.relative_to(egs).as_posix()
            files = [*recipe.glob("run*.sh"), *recipe.glob("run*.py")]
            files.extend(recipe / script for script in EXTRA.get(name, ()))
            scripts = sorted(path.relative_to(recipe).as_posix() for path in files if path.is_file())
            if scripts:
                recipes[name] = scripts
    return recipes


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Reference revision: {REVISION}")
    parser.add_argument("--kaldi-root", type=Path, default=os.environ.get("KALDI_ROOT"),
                        help="path to the upstream Kaldi tree (default: $KALDI_ROOT)")
    commands = parser.add_subparsers(dest="action", required=True)
    view = commands.add_parser("list", help="list recipe IDs, or all drivers for one recipe")
    view.add_argument("recipe", nargs="?")
    coverage = commands.add_parser("commands", help="compare wheel entry points with upstream Make and CMake executables")
    coverage.add_argument("--missing", action="store_true", help="list only absent command names")
    coverage.add_argument("--format", choices=("tsv", "markdown"), default="tsv")
    coverage.add_argument("--bin-dir", type=Path, default=Path(sys.executable).parent,
                          help="wheel environment's bin directory containing python")
    reference = commands.add_parser("reference", help="execute the upstream driver with its native environment")
    reference.add_argument("--script", help="driver relative to the recipe directory (default: run.sh)")
    reference.add_argument("--dry-run", action="store_true", help="print working directory and command")
    reference.add_argument("recipe", help="corpus/version, as printed by list")
    reference.add_argument("args", nargs=argparse.REMAINDER, help="arguments passed unchanged to the driver")
    rust = commands.add_parser("rust", help="run an upstream driver with wheel commands in a fresh working tree")
    rust.add_argument("recipe")
    rust.add_argument("--bin-dir", type=Path, default=Path(sys.executable).parent,
                      help="wheel environment's bin directory containing python")
    rust.add_argument("--data", type=Path, help="mini LibriSpeech cache, YesNo WAV directory, or KALDI_RECIPE_DATA")
    rust.add_argument("--source-archive", type=Path, help="pinned upstream .tar.gz for general recipes (Git checkout also supported)")
    rust.add_argument("--script", help="alternate upstream driver (see list)")
    rust.add_argument("--work-dir", type=Path, required=True, help="new directory for outputs, or an earlier run to resume")
    rust.add_argument("--stop-stage", type=int, choices=range(10))
    rust.add_argument("--resume-stage", type=int, choices=range(3, 10))
    rust.add_argument("--features-only", action="store_true", help="run data preparation and feature extraction only")
    rust.add_argument("--max-jobs", type=int, help="maximum concurrent run.pl jobs")

    argv = sys.argv[1:]
    # Keep upstream driver options after '--' separate from launcher options.
    separator = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:separator])
    forwarded = argv[separator + 1:]
    if args.kaldi_root is None:
        parser.error("provide --kaldi-root or set KALDI_ROOT")
    root = args.kaldi_root.resolve()
    if not (root / "egs").is_dir() or not (root / "src/bin/Makefile").is_file():
        parser.error(f"expected an upstream Kaldi source tree at {root}")
    if args.action == "commands":
        version, entry_points = rust_entry_points(args.bin_dir.resolve())
        groups = upstream_tools(root)
        available = {key for key in entry_points if (args.bin_dir / key).is_file()
                     and os.access(args.bin_dir / key, os.X_OK)}
        print("\n".join(command_report(groups, available, version, args.format, args.missing)))
        return 0

    recipes = catalog(root / "egs")
    if args.recipe is not None and args.recipe not in recipes:
        parser.error(f"unknown recipe {args.recipe!r} (see list)")
    if args.action == "list":
        print("\n".join(recipes if args.recipe is None else recipes[args.recipe]))
        return 0
    if args.action == "rust":
        if args.max_jobs is not None and args.max_jobs < 1:
            parser.error("--max-jobs must be positive")
        if args.recipe != MINI or (args.script and args.script != "run.sh"):
            if args.features_only or args.resume_stage is not None or args.stop_stage is not None:
                parser.error("use '--' to pass options accepted by this upstream driver")
            script = args.script or "run.sh"
            if script not in recipes[args.recipe]:
                parser.error(f"select --script from: {', '.join(recipes[args.recipe])}")
            return run_generic(args, script, forwarded)
        if not args.data or forwarded:
            parser.error("mini LibriSpeech requires --data and accepts --stop-stage or --features-only")
        args.stop_stage = 2 if args.features_only else (8 if args.stop_stage is None else args.stop_stage)
        if args.resume_stage is not None and args.resume_stage > args.stop_stage:
            parser.error("--resume-stage must be at most --stop-stage")
        args.backend = "rust"
        return run_mini(args)

    script = args.script or "run.sh"
    if script not in recipes[args.recipe]:
        parser.error(f"select --script from: {', '.join(recipes[args.recipe])}")
    cwd = root / "egs" / args.recipe
    command = ["./" + script, *args.args, *forwarded]
    if script.endswith(".sh"):
        command.insert(0, "bash")
    print(f"cd {shlex.quote(str(cwd))} && {shlex.join(command)}", file=sys.stderr, flush=True)
    if args.dry_run:
        return 0
    if script.endswith(".sh"):
        syntax = subprocess.run(["bash", "-n", "./" + script], cwd=cwd)
        if syntax.returncode:
            return syntax.returncode
    result = subprocess.run(command, cwd=cwd, env={**os.environ, "KALDI_ROOT": str(root)})
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
