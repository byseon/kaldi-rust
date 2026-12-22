"""Check the official MFA installation and its native bindings."""
import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import sys


def activate():
    missing = [name for name in ("montreal_forced_aligner", "_kalpy", "kalpy", "pynini", "_pywrapfst", "pgvector", "rich_click", "sqlalchemy")
               if find_spec(name) is None]
    if missing:
        raise ImportError("install kaldi-rust[mfa] with CPython 3.11–3.13 on Apple Silicon macOS 26+ or Linux x86_64 (glibc 2.28+). Missing " + ", ".join(missing))


def child_environment():
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(filter(None, (str(Path(sys.executable).parent), env.get("PATH"))))
    return env


def use_cli_runtime(module, argv):
    """Activate the in-environment bindings for both project alignment commands."""
    activate()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="use installed wheel files (the default)")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        activate()
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if command:
            os.execvpe(command[0], command, child_environment())
        print(Path(find_spec("kalpy").origin).parent)
    except (ImportError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
