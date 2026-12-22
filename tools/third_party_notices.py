#!/usr/bin/env python3
"""Refresh dependency notices from local, locked Cargo sources or verify release files."""

import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
LICENSES = ROOT / "licenses"
LEGAL_NAME = re.compile(r"^(licen[sc]e|copying|copyright|notice|unlicense|authors)(?:[._-].*)?$", re.I)


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def source_notices(package):
    """Retain additional permission grants embedded in source at the locked versions."""
    root = Path(package["manifest_path"]).parent
    paths = {
        "pyo3": ["src/buffer.rs"],
        "memoffset": ["src/lib.rs", "src/offset_of.rs", "src/raw_field.rs", "src/span_of.rs"],
        "minimal-lexical": ["src/libm.rs"],
        "khronos_api": ["api_webgl/specs/latest/1.0/webgl.idl",
                        "api_webgl/specs/latest/2.0/webgl2.idl"],
    }
    for name in paths.get(package["name"], ()):
        source = (root / name).read_text()
        blocks = re.findall(r"/\*.*?\*/|(?:^//[^\n]*\n)+", source, re.S | re.M)
        # Go's BSD notice for minimal-lexical is in LICENSE.md. The SunPro
        # permissions and the MIT grants in PyO3/memoffset are inline.
        for block in blocks:
            if "permission to use, copy" in block.lower() or "permission is hereby granted" in block.lower():
                yield name, block.strip()


def generated():
    metadata = json.loads(output("cargo", "metadata", "--format-version", "1", "--locked", "--offline"))
    rustdoc = Path(output("rustc", "--print", "sysroot")) / "share/doc/rust"
    texts = {}
    index = [
        "Dependencies of kaldi-rust",
        "Includes all registry entries resolved by Cargo.lock, including optional,",
        "build-only and other-target entries. Each bracketed ID names a text below.",
        "The package-specific license expressions come from the published manifests.",
        "",
    ]

    def register(content):
        identity = hashlib.sha256(content.encode()).hexdigest()[:16]
        if identity in texts and texts[identity] != content:
            raise ValueError("license text ID collision")
        texts[identity] = content
        return identity

    for pkg in sorted(metadata["packages"], key=lambda p: (p["name"], p["version"])):
        if pkg["id"] == metadata["resolve"]["root"]:
            continue
        root = Path(pkg["manifest_path"]).parent
        index.extend([f"{pkg['name']} {pkg['version']} — {pkg['license']}",
                      f"https://crates.io/crates/{pkg['name']}/{pkg['version']}"])
        files = sorted(p for p in root.rglob("*") if p.is_file() and LEGAL_NAME.match(p.name))
        notices = [(p.relative_to(root).as_posix(), p.read_text().strip()) for p in files]
        notices.extend(source_notices(pkg))
        if (pkg["name"] in {"r-efi", "rustfst"}
                or not files and pkg["license"] in {"Apache-2.0", "MIT OR Apache-2.0"}):
            # Some crates publish the license expression without the Apache text.
            notices.append(("Apache-2.0 option", (rustdoc / "licenses/Apache-2.0.txt").read_text().strip()))
        if not files and pkg["name"] in {"block", "malloc_buf"}:
            # These MIT crates list the same author as objc but omit the text.
            text = (rustdoc / "licenses/MIT.txt").read_text().strip()
            notices.append(("MIT (manifest authors)", text.replace(
                "<year> <copyright holders>", ", ".join(pkg["authors"]))))
        if not files and pkg["license"] == "CC0-1.0":
            # https://creativecommons.org/publicdomain/zero/1.0/legalcode.txt
            notices.append(("CC0-1.0", (ROOT / "tools/license_texts/CC0-1.0.txt").read_text().strip()))
        if not notices:
            raise ValueError(f"No license text for {pkg['name']} {pkg['version']}")
        for name, content in dict.fromkeys(notices):
            index.append(f"  {name} [{register(content)}]")
        index.append("")

    index.append(output("rustc", "--version") + " — Rust standard library")
    index.append("See Rust-Std-COPYRIGHT.html for this toolchain's notices and dependencies.")
    # The library's HTML lists in-tree licenses by identifier; out-of-tree
    # packages already have their complete texts in the HTML file.
    for name in ("Apache-2.0", "MIT", "BSD-2-Clause", "Unicode-3.0"):
        content = (rustdoc / f"licenses/{name}.txt").read_text().strip()
        index.append(f"  {name} [{register(content)}]")
    index.extend(["", "License and notice texts", ""])
    for identity, content in texts.items():
        index.extend([f"[{identity}]", content, ""])
    return {
        "Rust-dependencies.txt": "\n".join(index).encode(),
        "Rust-Std-COPYRIGHT.html": (rustdoc / "COPYRIGHT-library.html").read_bytes(),
    }


def check_wheel(path):
    with ZipFile(path) as wheel:
        metadata, = (n for n in wheel.namelist() if n.count("/") == 1 and n.endswith(".dist-info/METADATA"))
        prefix = metadata.rsplit("/", 1)[0] + "/licenses/"
        headers = BytesParser().parsebytes(wheel.read(metadata))
        if headers.get("Name") == "kaldi-rust-mfa":
            vendor = "kaldi_rust_mfa/_vendor/"
            if not wheel.read(vendor + "montreal_forced_aligner-3.4.4.dist-info/licenses/LICENSE"):
                raise ValueError(f"{path}: missing MFA license")
            if "macosx" in path.name:
                if not wheel.read(vendor + "pynini-2.1.7.dist-info/licenses/LICENSE"):
                    raise ValueError(f"{path}: missing Pynini license")
                if ("OpenFst-COPYING" not in headers.get_all("License-File", []) or
                        wheel.read(prefix + "OpenFst-COPYING") != (LICENSES / "OpenFst-COPYING.txt").read_bytes()):
                    raise ValueError(f"{path}: missing or changed OpenFst notice")
            print(f"{path.name}: verified bundled runtime notices")
            return
        if headers.get("License-Expression") != "Apache-2.0":
            raise ValueError(f"{path}: expected Apache-2.0 in License-Expression")
        declared = set(headers.get_all("License-File", []))
        sources = [ROOT / "LICENSE"] + [p for p in LICENSES.iterdir() if p.suffix in {".txt", ".html"}]
        for source in sorted(sources):
            name = source.relative_to(ROOT).as_posix()
            if name not in declared or wheel.read(prefix + name) != source.read_bytes():
                raise ValueError(f"{path}: missing or changed license file {name}")
        if any(n.startswith("kaldi_rust/_mfa_vendor/") for n in wheel.namelist()):
            source = ROOT / "tools/license_texts/MFA-native-notices.txt"
            if source.name not in declared or wheel.read(prefix + source.name) != source.read_bytes():
                raise ValueError(f"{path}: missing native binding notices")
        for name in declared:
            if not wheel.read(prefix + name):
                raise ValueError(f"{path}: empty license file {name}")
        print(f"{path.name}: {len(sources)} byte-identical license files declared in METADATA")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--write", action="store_true", help="regenerate checked-in notices")
    actions.add_argument("--check", action="store_true", help="check notices against this Cargo.lock and rustc")
    actions.add_argument("--wheel", type=Path, help="verify the packaged copies against licenses/")
    args = parser.parse_args()
    if args.wheel:
        check_wheel(args.wheel)
        return
    for name, data in generated().items():
        path = LICENSES / name
        if args.write:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            sys.exit(f"{path.name} is out of date; regenerate with --write")
    print("Dependency notices generated." if args.write else "Dependency notices match Cargo.lock and rustc.")


if __name__ == "__main__":
    main()
