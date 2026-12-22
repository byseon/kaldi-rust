"""Find the MFA and native bindings installed with the kaldi-rust MFA wheel."""
import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import sys


def _vendor():
    location = Path(__file__).resolve().parent.parent / "kaldi_rust_mfa" / "_vendor"
    if not location.exists():
        return None
    if not (location / "montreal_forced_aligner/__init__.py").is_file():
        raise RuntimeError(f"incomplete MFA files in the kaldi-rust-mfa wheel at {location}")
    return location


def activate():
    vendor = _vendor()
    if vendor is not None and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    missing = [name for name in ("montreal_forced_aligner", "_kalpy", "kalpy", "pynini", "_pywrapfst", "pgvector", "rich_click", "sqlalchemy")
               if find_spec(name) is None]
    if missing:
        raise ImportError("install kaldi-rust[mfa] with CPython 3.11–3.13 on Apple Silicon macOS 14+ or Linux x86_64 (glibc 2.28+). Missing " + ", ".join(missing))
    return vendor


def child_environment(vendor):
    env = os.environ.copy()
    if vendor is not None:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(vendor), env.get("PYTHONPATH"))))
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
        vendor = activate()
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if command:
            os.execvpe(command[0], command, child_environment(vendor))
        print(vendor if vendor else Path(find_spec("kalpy").origin).parent)
    except (ImportError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
