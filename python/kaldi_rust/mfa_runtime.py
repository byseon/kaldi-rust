"""Prepare verified Apple Silicon bindings and run a command in their environment."""
import argparse
import hashlib
import json
import importlib.util
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile

from .mfa_runtime_lock import PACKAGES

BASE_URL = 'https://conda.anaconda.org/conda-forge/osx-arm64/'
SITE = Path('lib/python3.12/site-packages')
MANIFEST = {'format': 2, 'artifacts': [dict(file=f, sha256=h, license=l) for f, h, l in PACKAGES]}
FINGERPRINT = hashlib.sha256(json.dumps(MANIFEST, sort_keys=True).encode()).hexdigest()[:16]


def _verified_package(cache, name, digest, offline):
    package = cache / name
    if package.is_file():
        with package.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() == digest:
                return package
    if offline:
        raise ValueError(f'missing or incorrect SHA-256 in offline cache: {package}')
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        downloaded = Path(folder) / name
        checksum = hashlib.sha256()
        with urlopen(BASE_URL + name, timeout=60) as response, downloaded.open('wb') as out:
            while chunk := response.read(1024 * 1024):
                checksum.update(chunk)
                out.write(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f'SHA-256 mismatch downloading {name}')
        downloaded.replace(package)
    return package


def _destination(name, package, payload):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'unsafe package path {name!r}')
    if path.parts[:2] in (('info', 'licenses'), ('share', 'licenses')) or name in (
        'info/about.json', 'info/index.json',
    ) or (path.parts[:2] == ('info', 'recipe') and ('license' in path.name.lower())):
        return Path('notices', package, *path.parts)
    if payload and (path.parent == PurePosixPath('lib') and path.suffix == '.dylib'
                    or path.is_relative_to(SITE) and '__pycache__' not in path.parts):
        return Path(*path.parts)
    return None


def _extract(package, root):
    import zstandard

    with zipfile.ZipFile(package) as outer:
        for prefix in ('info-', 'pkg-'):
            member = prefix + package.stem + '.tar.zst'
            with outer.open(member) as compressed, zstandard.ZstdDecompressor().stream_reader(compressed) as data:
                with tarfile.open(fileobj=data, mode='r|') as archive:
                    for entry in archive:
                        rel = _destination(entry.name, package.stem, prefix == 'pkg-')
                        if rel is None or entry.isdir():
                            continue
                        dest = root / rel
                        # Only relative, same-directory symlinks are needed by these builds.
                        # Never write through a symlink, including one from a previous archive.
                        if dest.parent.resolve() != dest.parent or dest.is_symlink() or dest.exists():
                            raise ValueError(f'unsafe or duplicate package destination: {rel}')
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if entry.issym():
                            target = PurePosixPath(entry.linkname)
                            if len(target.parts) != 1 or target.name == '..' or target.is_absolute():
                                raise ValueError(f'unsafe link in package: {rel} -> {target}')
                            dest.symlink_to(entry.linkname)
                        elif entry.isfile():
                            with archive.extractfile(entry) as source, dest.open('xb') as output:
                                shutil.copyfileobj(source, output)
                            dest.chmod(0o755 if entry.mode & 0o111 else 0o644)
                        else:
                            raise ValueError(f'unsupported tar member type: {rel}')


def _check(prefix):
    required = [prefix / SITE / f'_{name}.cpython-312-darwin.so' for name in ('kalpy', 'pynini', 'pywrapfst')]
    if not all(f.is_file() for f in required):
        raise ValueError(f'incomplete MFA native runtime at {prefix}')
    for link in (prefix / 'lib').glob('*.dylib'):
        if link.is_symlink() and not link.is_file():
            raise ValueError(f'missing target for {link}')


def prepare(root, cache, offline=False):
    import fcntl

    root = Path(root).expanduser().resolve()
    cache = Path(cache).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    prefix = root / ('osx-arm64-py312-' + FINGERPRINT)
    # Installation is immutable and private to this manifest. Wait for a concurrent
    # installer and publish only after extraction and validation have succeeded.
    with (root / (prefix.name + '.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if prefix.exists():
            if json.loads((prefix / 'manifest.json').read_text()) != MANIFEST:
                raise ValueError(f'conflicting manifest in runtime directory {prefix}')
            _check(prefix)
            return prefix
        print(f'Preparing the MFA native runtime in {prefix}', file=sys.stderr, flush=True)
        with tempfile.TemporaryDirectory(dir=root) as stage:
            staging = Path(stage) / 'runtime'
            staging.mkdir()
            for name, digest, _ in PACKAGES:
                _extract(_verified_package(cache, name, digest, offline), staging)
            _check(staging)
            (staging / 'manifest.json').write_text(json.dumps(MANIFEST, indent=2) + '\n')
            staging.rename(prefix)
    return prefix


def child_environment(prefix):
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(prefix / SITE), env.get('PYTHONPATH'))))
    env['PATH'] = os.pathsep.join(filter(None, (str(Path(sys.executable).parent), env.get('PATH'))))
    return env


def use_cli_runtime(module, argv):
    """Re-exec a project alignment CLI with the private native runtime on supported hosts."""
    if (sys.platform, platform.machine(), platform.python_implementation(), sys.version_info[:2]) != (
        'darwin', 'arm64', 'CPython', (3, 12),
    ):
        return
    if importlib.util.find_spec("montreal_forced_aligner") is None:
        return
    if all(importlib.util.find_spec(name) for name in ("_kalpy", "kalpy", "pynini", "_pywrapfst")):
        return
    if os.environ.get("_KALDI_RUST_MFA_CHILD"):
        raise RuntimeError("the prepared MFA runtime is missing Kalpy or Pynini")
    base = Path.home() / "Library/Caches/kaldi-rust/mfa"
    prefix = prepare(base / "runtimes", base / "packages")
    env = child_environment(prefix)
    env["_KALDI_RUST_MFA_CHILD"] = "1"
    os.execve(sys.executable, [sys.executable, "-m", module, *argv], env)


def main(argv=None):
    default = Path.home() / 'Library/Caches/kaldi-rust/mfa'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-dir', type=Path, default=default / 'runtimes', help='parent of the versioned native prefix')
    parser.add_argument('--cache', type=Path, default=default / 'packages', help='verified .conda artifact cache')
    parser.add_argument('--offline', action='store_true', help='require all needed artifacts to be cached')
    parser.add_argument('command', nargs=argparse.REMAINDER, help='command to run after -- (omit to print the installed prefix)')
    args = parser.parse_args(argv)
    if (sys.platform, platform.machine(), platform.python_implementation(), sys.version_info[:2]) != (
        'darwin', 'arm64', 'CPython', (3, 12),
    ):
        parser.exit(1, f'{parser.prog}: the pinned runtime supports native macOS arm64 CPython 3.12\n')
    try:
        prefix = prepare(args.runtime_dir, args.cache, args.offline)
        command = args.command[1:] if args.command[:1] == ['--'] else args.command
        if command:
            os.execvpe(command[0], command, child_environment(prefix))
        print(prefix)
    except ImportError as exc:
        parser.exit(1, f'{parser.prog}: install the mfa extra ({exc})\n')
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
