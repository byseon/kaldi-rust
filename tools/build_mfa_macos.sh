#!/usr/bin/env bash
# Build one shared OpenFst tree, then one Pynini runtime per CPython ABI.
set -euo pipefail
if [[ $# -lt 2 || ${1:-} == --help ]]; then
    echo "Usage: $0 NEW_BUILD_DIRECTORY WHEEL_DIRECTORY [3.11 3.12 3.13]"
    [[ ${1:-} == --help ]] && exit 0
    exit 2
fi
[[ $(uname -sm) == 'Darwin arm64' ]] || { echo 'Requires Apple Silicon macOS' >&2; exit 1; }
repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$1"
build=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
shift 2
if [[ $# == 0 ]]; then set -- 3.11 3.12 3.13; fi
for v in "$@"; do
    case "$v" in 3.11|3.12|3.13) ;; *) echo "Unsupported CPython $v" >&2; exit 2 ;; esac
done
cd "$build"
prefix="$build/prefix"
export MACOSX_DEPLOYMENT_TARGET=14.0
# The upstream server returns HTTP 403 to some GitHub-hosted macOS runners.
curl -fL --retry 3 -o openfst.tar.gz https://distfiles.macports.org/openfst/openfst-1.8.4.tar.gz ||
    curl -fL --retry 3 -o openfst.tar.gz https://www.openfst.org/twiki/pub/FST/FstDownload/openfst-1.8.4.tar.gz
echo 'a8ebbb6f3d92d07e671500587472518cfc87cb79b9a654a5a8abb2d0eb298016  openfst.tar.gz' | shasum -a 256 -c -
tar xf openfst.tar.gz
(
    cd openfst-1.8.4
    CXXFLAGS='-O2 -g0 -std=c++17' ./configure --prefix="$prefix" --enable-grm \
        --disable-static --enable-shared --disable-dependency-tracking
    make -C src/include install
    for dir in src/lib src/script src/extensions/far src/extensions/pdt src/extensions/mpdt; do
        make -C "$dir" -j"${BUILD_JOBS:-4}" install-libLTLIBRARIES
    done
)
for v in "$@"; do
    uv venv --python "$v" "env-$v"
    uv pip install --python "env-$v/bin/python" wheel setuptools setuptools_scm Cython delocate
    (
        source "env-$v/bin/activate"
        version=$(PYTHONPATH="$repo/tools" python -c 'from build_mfa_wheel import ROOT, tomllib; print(tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"].replace("-alpha.", "a"))')
        PYTHONPATH="$repo/tools" python - <<'PY'
from pathlib import Path
from build_mfa_wheel import download
download(Path.cwd(), "pynini", "2.1.7", "fc06cc02adcbd4b14eb94ae9f2a0949d110612d2d4ee3a7ac5dc97b45fff8e33")
PY
        mkdir "src-$v"
        tar xf pynini-2.1.7.tar.gz -C "src-$v" --strip-components=1
        (
            cd "src-$v"
            export CPLUS_INCLUDE_PATH="$prefix/include" LIBRARY_PATH="$prefix/lib"
            export CXXFLAGS='-std=c++17 -g0 -Wno-deprecated-declarations'
            export LDFLAGS="-mmacosx-version-min=14.0 -L$prefix/lib"
            python setup.py bdist_wheel --plat-name macosx_14_0_arm64
        )
        python "$repo/tools/build_mfa_wheel.py" --core "$out"/kaldi_rust-"$version"-cp310-abi3-macosx_11_0_arm64.whl --pynini "src-$v"/dist/*.whl \
            --notice openfst-1.8.4/COPYING --output "raw-$v"
        delocate-wheel --require-archs arm64 --sanitize-rpaths --require-target-macos-version 26.0 \
            -w "$out" "raw-$v"/*.whl
    )
done
