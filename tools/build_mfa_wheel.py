"""Build the private MFA runtime. Only kaldi-rust owns the mfa command."""
import argparse
from email.parser import BytesParser
import hashlib
from pathlib import Path
import re
import tomllib
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MFA_SHA256 = "aa0f153faa6ab48286fdc780844a3430febcd369ea14c71d6c89b045459f8e4d"


def runtime_tag(pynini):
    if pynini is None:
        return "py3-none-manylinux_2_28_x86_64"
    match = re.fullmatch(r"pynini-2\.1\.7-((cp31[123])-\2-macosx_14_0_arm64)\.whl", pynini.name)
    if not match:
        raise ValueError(f"unsupported Pynini wheel: {pynini}")
    # Pynini itself targets 14. Kalpy 0.10.7 imports libc++ __hash_memory,
    # absent on macOS 15.8.3. Restrict the complete runtime to tested hosts.
    return f"{match[2]}-{match[2]}-macosx_26_0_arm64"


def download(directory, name, version, digest):
    import json
    with urlopen(f"https://pypi.org/pypi/{name}/{version}/json") as response:
        item, = [x for x in json.load(response)["urls"] if x["digests"]["sha256"] == digest]
    path = directory / Path(item["filename"]).name
    if not path.exists():
        with urlopen(item["url"]) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"incorrect SHA-256 for {name}")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"incorrect SHA-256 for {name}")
    return path


def linux_alignment(data):
    # Pin the patch to MFA 3.4.4. Keep PostgreSQL and the surrounding ORM logic intact.
    if hashlib.sha256(data).hexdigest() != "a5ae28ff1e9f7a1ce8aaf4be18f5496e5fee6b8dc4dc1947e37bc1933de918d5":
        raise ValueError("review the MFA SQLite import patch for this source")
    start = data.index(b"            if has_words:", data.index(b"            phone_buf.close()"))
    end = data.index(b"        with self.session() as session:", start)
    return (data[:start] + b"            from kaldi_rust_mfa.mfa_sqlite import import_intervals\n"
            b"            import_intervals(self.db_path, word_csv_path if has_words else None, phone_csv_path)\n"
            + data[end:])


def vendor(dest, path, *, linux=False):
    with ZipFile(path) as src:
        metadata, = [n for n in src.namelist() if n.endswith(".dist-info/METADATA")]
        for name in src.namelist():
            if name.endswith(("/", ".dist-info/RECORD", ".dist-info/entry_points.txt")):
                continue
            relative = name
            if name == "montreal_forced_aligner-3.4.4.data/scripts/mfa_update":
                relative = "upstream_scripts/mfa_update"
            elif ".data/" in name or ".." in Path(name).parts or name.startswith("/"):
                raise ValueError(f"unexpected wheel member {name}")
            data = src.read(name)
            if linux and name == "montreal_forced_aligner/alignment/base.py":
                data = linux_alignment(data)
            dest.writestr("kaldi_rust_mfa/_vendor/" + relative, data)
        return BytesParser().parsebytes(src.read(metadata))


def build(output, mfa, pynini=None, notice=None):
    from wheel.wheelfile import WheelFile
    from packaging.requirements import Requirement

    if hashlib.sha256(mfa.read_bytes()).hexdigest() != MFA_SHA256:
        raise ValueError("expected the official MFA 3.4.4 PyPI wheel")
    if bool(pynini) != bool(notice):
        raise ValueError("the macOS runtime requires Pynini and the OpenFst notice together")
    tag = runtime_tag(pynini)
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"].replace("-alpha.", "a")
    base = f"kaldi_rust_mfa-{version}"
    dist = base + ".dist-info"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{base}-{tag}.whl"
    with WheelFile(path, "w") as dest:
        dest.writestr("kaldi_rust_mfa/__init__.py", "")
        fields = vendor(dest, mfa, linux=pynini is None)
        requires = ["kalpy-kaldi==0.10.7", "pgvector"]
        for raw in fields.get_all("Requires-Dist", []):
            marker = Requirement(raw).marker
            if marker is None or "extra" not in str(marker):
                requires.append(raw)
        if pynini:
            vendor(dest, pynini)
            dest.write(notice, f"{dist}/licenses/OpenFst-COPYING")
        else:
            dest.write(ROOT / "tools/mfa_sqlite.py", "kaldi_rust_mfa/mfa_sqlite.py")
        # uv lock may use any platform's metadata to resolve all environments.
        requires.append("pynini==2.1.7; sys_platform == 'linux'")
        headers = ["Metadata-Version: 2.4", "Name: kaldi-rust-mfa", f"Version: {version}",
                   "Summary: Private Montreal Forced Aligner runtime for kaldi-rust",
                   "Requires-Python: >=3.11,<3.14", *[f"Requires-Dist: {r}" for r in requires]]
        if notice:
            headers.append("License-File: OpenFst-COPYING")
        headers.append("Description-Content-Type: text/markdown")
        description = (
            "# MFA runtime for kaldi-rust\n\n"
            "Install `kaldi-rust[mfa]` to get the CLI and this matching runtime. "
            "It provides Montreal Forced Aligner 3.4.4 for CPython 3.11–3.13 on "
            "Apple Silicon macOS 26+ and Linux x86_64 with glibc 2.28+.\n"
        )
        dest.writestr(f"{dist}/METADATA", "\n".join(headers) + "\n\n" + description)
        dest.writestr(f"{dist}/WHEEL", f"Wheel-Version: 1.0\nGenerator: kaldi-rust\nRoot-Is-Purelib: false\nTag: {tag}\n")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mfa", type=Path)
    parser.add_argument("--pynini", type=Path)
    parser.add_argument("--notice", type=Path)
    args = parser.parse_args()
    mfa = args.mfa or download(Path.cwd(), "montreal-forced-aligner", "3.4.4", MFA_SHA256)
    build(args.output, mfa, args.pynini, args.notice)
