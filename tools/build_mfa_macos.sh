#!/usr/bin/env bash
# Build the CPython 3.12 Apple Silicon kaldi-rust wheel including MFA.
set -euo pipefail
if [[ $# != 3 || $1 == --help ]]; then
    echo "Usage: $0 NEW_BUILD_DIRECTORY WHEEL_DIRECTORY CORE_ABI3_WHEEL"
    [[ ${1:-} == --help ]] && exit 0
    exit 2
fi
[[ $(uname -sm) == 'Darwin arm64' ]] || { echo 'Requires Apple Silicon macOS' >&2; exit 1; }
repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$1"
build=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
core=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
cd "$build"
revision=e02e35f0254bb033fab73d1df99fc34123e31d56
ks="$build/kaldi"
prefix="$build/prefix"
export MACOSX_DEPLOYMENT_TARGET=26.0
jobs=${BUILD_JOBS:-4}
uv venv --python 3.12 env
uv pip install --python env/bin/python build wheel setuptools setuptools_scm 'pybind11==2.13.6' cmake ninja Cython delocate
export PATH="$build/env/bin:$PATH"
mkdir wheels
fetch() {
    curl --fail --location --retry 3 --output "$1" "$2"
    echo "$3  $1" | shasum -a 256 -c -
}
fetch openfst.tar.gz https://www.openfst.org/twiki/pub/FST/FstDownload/openfst-1.8.4.tar.gz a8ebbb6f3d92d07e671500587472518cfc87cb79b9a654a5a8abb2d0eb298016
fetch portaudio.tgz https://files.portaudio.com/archives/pa_stable_v190700_20210406.tgz 47efbf42c77c19a05d22e627d42873e991ec0c1357219c0d74ce6a2948cb2def
python - <<'PY'
import hashlib, json, urllib.request
from pathlib import Path
items = [('pynini', '2.1.7', 'sdist', 'fc06cc02adcbd4b14eb94ae9f2a0949d110612d2d4ee3a7ac5dc97b45fff8e33'),
         ('kalpy-kaldi', '0.10.6', 'sdist', '3b8ab8b7a0d1bad3dbd1a6d1cf937a0fe9196bb4a5918a81bbf45f9d7c9e9cc8'),
         ('montreal-forced-aligner', '3.4.4', 'bdist_wheel', 'aa0f153faa6ab48286fdc780844a3430febcd369ea14c71d6c89b045459f8e4d')]
for name, version, kind, digest in items:
    with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json') as r:
        item, = [f for f in json.load(r)['urls'] if f['packagetype'] == kind and f['digests']['sha256'] == digest]
    with urllib.request.urlopen(item['url']) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'incorrect SHA-256 for {name}')
    (Path('wheels' if kind == 'bdist_wheel' else '.') / item['filename']).write_bytes(data)
PY
git init -q "$ks"
git -C "$ks" fetch --depth 1 https://github.com/kaldi-asr/kaldi.git "$revision"
git -C "$ks" checkout -q --detach "$revision"
for archive in openfst.tar.gz portaudio.tgz pynini-2.1.7.tar.gz kalpy_kaldi-0.10.6.tar.gz; do tar -xf "$archive"; done
(cd openfst-1.8.4 && CXXFLAGS='-O2 -g0 -std=c++17' ./configure --prefix="$prefix" --enable-grm --disable-static --enable-shared --disable-dependency-tracking && make -j"$jobs" && make install)
(cd portaudio && ./configure --prefix="$ks/tools/portaudio/install" --disable-shared --enable-static && make -j"$jobs" && make install)
cp portaudio/src/common/pa_ringbuffer.h "$ks/tools/portaudio/install/include/"
(cd "$ks/src" && ./configure --shared --use-cuda=no --fst-root="$prefix" --fst-version=1.8.4)
# Kalpy exposes two legacy components whose objects Kaldi's default nnet2 Makefile omits.
python - <<'PY'
from pathlib import Path
p=Path('kaldi/src/nnet2/Makefile'); p.write_text(p.read_text().replace('OBJFILES = ', 'OBJFILES = shrink-nnet.o combine-nnet-a.o ', 1))
p=Path('kaldi/src/kaldi.mk'); p.write_text(p.read_text().replace('-Werror', ''))
PY
make -C "$ks/src" -j"$jobs" base matrix util tree gmm hmm transform feat fstext lat decoder cudamatrix chain ivector online online2 nnet nnet2 nnet3 rnnlm kws lm
ln -s "$ks/src" "$prefix/include/kaldi"
for lib in "$ks"/src/lib/libkaldi*.dylib; do ln -s "$lib" "$prefix/lib/"; done
export CPLUS_INCLUDE_PATH="$prefix/include" LIBRARY_PATH="$prefix/lib" DYLD_LIBRARY_PATH="$prefix/lib"
(cd pynini-2.1.7 && CXXFLAGS='-std=c++17 -g0 -Wno-deprecated-declarations' python -m build --no-isolation --wheel --outdir "$build/wheels")
python "$repo/tools/build_mfa_wheel.py" pynini-header pynini-2.1.7/extensions/_pywrapfst.cpp "$prefix/include/_pywrapfst.h"
export KALDI_ROOT="$prefix" CMAKE_PREFIX_PATH="$(python -m pybind11 --cmakedir)" CMAKE_BUILD_PARALLEL_LEVEL="$jobs"
export CMAKE_ARGS='-DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF'
(cd kalpy_kaldi-0.10.6 && python -m build --no-isolation --wheel --outdir "$build/wheels")
python "$repo/tools/build_mfa_wheel.py" wheel --core "$core" --mfa wheels/montreal*.whl --kalpy wheels/kalpy*.whl --pynini wheels/pynini*.whl \
    --output combined --platform macosx_26_0_arm64 \
    --notice "$ks/COPYING" --notice openfst-1.8.4/COPYING --notice portaudio/LICENSE.txt
delocate-wheel --require-archs arm64 --sanitize-rpaths --require-target-macos-version 26.0 -w "$out" combined/*.whl
