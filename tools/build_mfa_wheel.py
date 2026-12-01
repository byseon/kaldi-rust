"""Build one kaldi-rust platform wheel with the official MFA CLI and its bindings."""
import argparse
from email.parser import BytesParser
import hashlib
from importlib.metadata import distribution
from pathlib import Path
import re
from zipfile import ZipFile


MFA_SHA256 = "aa0f153faa6ab48286fdc780844a3430febcd369ea14c71d6c89b045459f8e4d"


def pynini_header(source, destination):
    """Extract the layout from the exact translation unit used to build Pynini."""
    text = source.read_text()
    declarations = []
    for name in ("Fst", "MutableFst", "VectorFst", "SymbolTableView", "_MutableSymbolTable", "SymbolTable"):
        symbol = f"__pyx_obj_10_pywrapfst_{name}"
        match = re.search(rf"^struct {symbol} \{{.*?^\}};", text, re.M | re.S)
        if not match:
            raise ValueError(f"missing {symbol} layout in {source}")
        declarations.append(match[0])
    destination.write_text("#pragma once\n" + "\n".join(declarations) +
                           "\nusing VectorFstObject = __pyx_obj_10_pywrapfst_VectorFst;\n"
                           "using SymbolTableObject = __pyx_obj_10_pywrapfst_SymbolTable;\n")


def build(args):
    from packaging.requirements import Requirement
    from wheel.wheelfile import WheelFile

    wheels = [args.mfa, args.kalpy, args.pynini]
    if hashlib.sha256(args.mfa.read_bytes()).hexdigest() != MFA_SHA256:
        raise ValueError("expected the official MFA 3.4.4 PyPI wheel")
    inputs = [("montreal-forced-aligner", "3.4.4"), ("kalpy-kaldi", "0.10.6"), ("pynini", "2.1.7")]
    tag = f"cp312-cp312-{args.platform}"
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.core) as core:
        metadata, = (n for n in core.namelist() if n.endswith(".dist-info/METADATA"))
        dist = metadata.split("/")[0]
        body = core.read(metadata)
        fields = BytesParser().parsebytes(body)
        if fields["Name"] != "kaldi-rust" or not args.core.name.endswith("-abi3-macosx_11_0_arm64.whl"):
            raise ValueError("expected the Apple Silicon kaldi-rust abi3 wheel")
        if b"mfa=kaldi_rust.mfa_command:main" not in core.read(f"{dist}/entry_points.txt").replace(b" ", b""):
            raise ValueError("the core wheel must own the mfa entry point")
        available = {Requirement(raw).name.lower() for raw in fields.get_all("Requires-Dist", [])
                     if Requirement(raw).marker and Requirement(raw).marker.evaluate({"extra": "mfa"})}
        version = fields["Version"]
        output = args.output / f"kaldi_rust-{version}-{tag}.whl"
        with WheelFile(output, "w") as dest:
            for member in core.namelist():
                if member not in {metadata, f"{dist}/WHEEL", f"{dist}/RECORD"} and not member.endswith("/"):
                    dest.writestr(member, core.read(member))
            bundle(dest, wheels, inputs, available)
            pybind = distribution("pybind11")
            pybind_license, = (f for f in pybind.files or () if f.name == "LICENSE" and ".dist-info/" in str(f))
            notices = [("pybind11-LICENSE", Path(pybind.locate_file(pybind_license))),
                       ("MFA-native-notices.txt", Path(__file__).with_name("license_texts") / "MFA-native-notices.txt"),
                       *((f"{p.resolve().parent.name}-{p.name}", p) for p in args.notice)]
            headers, sep, description = body.partition(b"\n\n")
            if not sep:
                raise ValueError("missing core wheel description")
            for name, path in notices:
                headers += f"\nLicense-File: {name}".encode()
                dest.write(path, f"{dist}/licenses/{name}")
            dest.writestr(metadata, headers + sep + description)
            dest.writestr(f"{dist}/WHEEL", f"Wheel-Version: 1.0\nGenerator: kaldi-rust\nRoot-Is-Purelib: false\nTag: {tag}\n")
    print(output)


def bundle(dest, wheels, inputs, available):
    from packaging.requirements import Requirement

    for path, (name, version) in zip(wheels, inputs):
        with ZipFile(path) as src:
            metadata, = (n for n in src.namelist() if n.endswith(".dist-info/METADATA"))
            record = BytesParser().parsebytes(src.read(metadata))
            if record["Name"].lower().replace("_", "-") != name or record["Version"] != version:
                raise ValueError(f"unexpected wheel metadata in {path}")
            for raw in record.get_all("Requires-Dist", []):
                req = Requirement(raw)
                if req.marker is None or "extra" not in str(req.marker):
                    if req.name.lower() not in available:
                        raise ValueError(f"add {raw} to the kaldi-rust mfa extra")
            for member in src.namelist():
                if member.endswith("/") or member.endswith((".dist-info/RECORD", ".dist-info/entry_points.txt")):
                    continue
                if name == "montreal-forced-aligner" and member == "montreal_forced_aligner-3.4.4.data/scripts/mfa_update":
                    # Preserve the upstream maintenance script as package data.
                    dest.writestr("kaldi_rust/_mfa_vendor/upstream_scripts/mfa_update", src.read(member))
                    continue
                if ".data/" in member or ".." in Path(member).parts or member.startswith("/"):
                    raise ValueError(f"unhandled wheel member {member}")
                dest.writestr("kaldi_rust/_mfa_vendor/" + member, src.read(member))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    header = actions.add_parser("pynini-header")
    header.add_argument("source", type=Path)
    header.add_argument("destination", type=Path)
    wheel = actions.add_parser("wheel")
    for arg in ("core", "mfa", "kalpy", "pynini", "output"):
        wheel.add_argument("--" + arg, type=Path, required=True)
    wheel.add_argument("--platform", required=True)
    wheel.add_argument("--notice", type=Path, action="append", required=True)
    args = parser.parse_args()
    if args.action == "pynini-header":
        pynini_header(args.source, args.destination)
    else:
        build(args)
