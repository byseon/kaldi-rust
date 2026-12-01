# Source and distribution licenses

Kaldi's contributors license the toolkit under Apache 2.0, with file-specific notices and third-party exceptions. The repository includes the pinned `COPYING` byte for byte, the corresponding source-file attributions for the port, and OpenFst's copyright notice from the 1.8.4 reference distribution. The Rust FFT identifies Microsoft Corporation, Go Vivace and Henrique S. Malvar. Kaldi's original notice also explains the JAMA public-domain material and its included OpenFst material. [Pinned Kaldi COPYING](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/COPYING) · [Port attributions](../licenses/Kaldi-port-notices.txt) · [OpenFst notice](../licenses/OpenFst-COPYING.txt)

The project's original code is licensed under Apache 2.0. Cargo and Python package metadata declare the SPDX identifier `Apache-2.0`. The source repository and wheel include the [project license](../LICENSE). The third-party licenses continue to apply to the respective material. Apache 2.0 section 4 describes distribution of its license, marking changed files, retaining attribution and reproducing applicable NOTICE text. [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

## What ships in the wheel

| Component | Terms and scope |
| --- | --- |
| Rust MFCC / GMM / graph and related implementations | Corresponding Kaldi and OpenFst attributions are under `licenses/`. Explicit adaptations of split-radix FFT, mel/DCT operations, compressed matrices, weighted determinization and FST minimization identify their source in the Rust module. |
| Direct Cargo dependencies | The locked `kaldi-fbank` and `nalgebra` packages declare Apache-2.0. PyO3, rustfst and tempfile offer MIT or Apache-2.0. The kaldi-fbank project credits kaldi-native-fbank and Kaldi. |
| Transitive dependencies and standard library | The wheel includes permission texts, package versions and attribution from the locked Cargo packages, including build-only and target-specific entries. Examples of additional terms are Unicode-3.0 in unicode-ident and the LLVM exception in target-lexicon. Rust's standard-library copyright report comes from the release compiler. |
| MFA-enabled platform wheel | Upstream MFA 3.4.4, Kalpy 0.10.6 and Pynini 2.1.7 retain their distribution licenses in the bundled packages. The wheel includes Kaldi, OpenFst, PortAudio and pybind11 notices with additional source-specific terms for the distributed native code. |
| Recipe scripts, speech, dictionaries and models | Upstream recipes run from a separate checkout. Corpus downloads, dictionaries and acoustic models are obtained separately and have their own terms. |

The dependency inventory includes full notice texts and supplementary permissions that occur only in crate sources, including PyO3's buffer implementation and memoffset. The wheel's `.dist-info/METADATA` exposes each packaged notice through `License-File`. [Cargo dependency notices](../licenses/Rust-dependencies.txt) · [Rust standard-library report](../licenses/Rust-Std-COPYRIGHT.html) · [kaldi-fbank](https://github.com/ryaningli/kaldi-fbank)

## File and data exceptions

- The original Mikolov RNNLM implementation is BSD 3-Clause and Kaldi's modifications are Apache 2.0. The upstream libc++-derived file buffer offers MIT or the University of Illinois Open Source License. The MFA-enabled wheel reproduces their terms and attributions with the native libraries. [Bundled notices](../tools/license_texts/MFA-native-notices.txt)
- The Fisher/Callhome Spanish `spron.pl` is GPLv3 and relies on LDC-licensed rule files. This launcher invokes scripts in the user's upstream tree. Carrying a new recipe or data helper into a release requires checking its own notice and required assets. [Upstream script and terms](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/fisher_callhome_spanish/s5/local/spron.pl)
- OpenSLR lists mini LibriSpeech audio as CC BY 4.0, the accompanying SLR11 language resources as public domain and Zeroth-Korean as CC BY 4.0. AISHELL-2 describes a noncommercial research/education restriction for its iOS data. Include the applicable attribution and terms when redistributing these assets. [Mini LibriSpeech](https://www.openslr.org/31/) · [SLR11](https://www.openslr.org/11/) · [Zeroth-Korean](https://www.openslr.org/40/) · [AISHELL-2 terms](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/aishell2/README.md)

## Reproduce the package check

Use the release Rust toolchain, including its `rust-docs` component. Populate Cargo's cache with the locked dependencies. Regenerate the two Rust notice files when changing the lockfile or release toolchain, and review any new package-specific source notices. The wheel check compares the declared notice files with the repository copies byte for byte.

```sh
cargo fetch --locked
python3 tools/third_party_notices.py --write
python3 tools/third_party_notices.py --check
maturin build --release --locked --out dist
python3 tools/third_party_notices.py --wheel /path/to/the-built.whl
```
