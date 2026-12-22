"""Add Pynini to a macOS kaldi-rust wheel for the official MFA CLI."""
import argparse
import hashlib
from pathlib import Path
import re
import tomllib
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]



def runtime_tag(pynini):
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


def build(output, core, pynini, notice):
    from wheel.wheelfile import WheelFile

    tag = runtime_tag(pynini)
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"].replace("-alpha.", "a")
    base = f"kaldi_rust-{version}"
    if core.name != f"{base}-cp310-abi3-macosx_11_0_arm64.whl":
        raise ValueError("expected the matching Apple Silicon ABI3 core")
    dist = base + ".dist-info"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{base}-{tag}.whl"
    with ZipFile(core) as src, ZipFile(pynini) as fst, WheelFile(path, "w") as dest:
        for name in src.namelist():
            if name.endswith(("/", ".dist-info/RECORD", ".dist-info/WHEEL", ".dist-info/METADATA")):
                continue
            dest.writestr(name, src.read(name))
        # Official MFA imports both modules directly, outside the Rust process.
        for name in fst.namelist():
            if name.endswith("/"):
                continue
            if ".dist-info/" in name:
                if ".dist-info/licenses/" in name:
                    dest.writestr(f"{dist}/licenses/Pynini-{Path(name).name}", fst.read(name))
                continue
            if not name.startswith(("pynini/", "pywrapfst/", "_pynini.", "_pywrapfst.")):
                raise ValueError(f"unexpected Pynini file {name}")
            dest.writestr(name, fst.read(name))
        dest.write(notice, f"{dist}/licenses/OpenFst-COPYING")
        headers, sep, body = src.read(f"{dist}/METADATA").partition(b"\n\n")
        for name in ("OpenFst-COPYING", "Pynini-LICENSE", "Pynini-AUTHORS"):
            if f"{dist}/licenses/{name}" not in dest.namelist():
                raise ValueError(f"missing {name}")
            headers += f"\nLicense-File: {name}".encode()
        dest.writestr(f"{dist}/METADATA", headers + sep + body)
        dest.writestr(f"{dist}/WHEEL", f"Wheel-Version: 1.0\nGenerator: kaldi-rust\nRoot-Is-Purelib: false\nTag: {tag}\n")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output", "core", "pynini", "notice"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    build(args.output, args.core, args.pynini, args.notice)
