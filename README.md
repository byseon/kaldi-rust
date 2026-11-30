# kaldi-rust

A Rust port of the [Kaldi speech recognition toolkit](https://github.com/kaldi-asr/kaldi) for developers and linguists who want to install it with uv or pip. The project targets compatibility with Kaldi training, inference, existing models, and command-line recipes. This repository is at its first implementation milestone.

## Try the first wheel

The extension reads and writes standalone, uncompressed Kaldi binary matrices in float32 (`FM`) and float64 (`DM`) on little-endian systems. Pass a file path and rectangular rows of numbers. Reading returns a list of rows. Text matrices, compressed matrices, and `ark:` / `scp:` tables are future work.

From a checkout, use a Rust toolchain and uv to build the wheel once, then install it into a Python environment.

```sh
uv build --wheel
uv venv
uv pip install dist/*.whl
uv run --no-sync python -m unittest discover -s tests
```

The resulting wheel can also be installed directly with `uv pip install /path/to/package.whl` or `python -m pip install /path/to/package.whl` on a matching platform. Only the source build requires a Rust compiler. Published PyPI wheels and a supported platform matrix are release milestones.

```python
from kaldi_rust import read_matrix, write_matrix

write_matrix("features.mat", [[1.0, 2.0], [3.0, 4.0]])
features = read_matrix("features.mat")
write_matrix("features-double.mat", features, double_precision=True)
```

On Apple Silicon, this wheel was tested with CPython 3.13 and 3.14. Cross-reading five matrix shapes in each precision with the C++ package `kaldi-native-io` 1.23.2 produced identical values and bytes, including empty matrices. [C++ reference package](https://github.com/csukuangfj/kaldi_native_io)

## Compatibility milestones

The initial upstream reference is [Kaldi at e02e35f](https://github.com/kaldi-asr/kaldi/tree/e02e35f0254bb033fab73d1df99fc34123e31d56). Compatibility is measured at the file, command, and workflow levels. For each command, compare accepted inputs and options, output artifacts, exit status, and numerical results against that reference.

| Area | Evidence needed |
| --- | --- |
| I/O and features | Exchange binary and text objects, keyed archives, SCP offsets, and compressed features in both directions with upstream. Compare MFCC, filterbank, CMVN, and delta outputs on fixed audio. |
| Classical training and decoding | Run a small reproducible recipe from audio and transcripts through monophone and context-dependent GMM-HMM training, speaker adaptation, graph construction, decoding, and forced alignment. Exchange acoustic models, trees, alignments, graphs, and lattices with upstream at intermediate stages. |
| Remaining toolkit | Inventory the executables and options in the pinned tree. Cover remaining model families, including neural-network and chain training, online and batch decoding, language modeling, speaker workflows, and CPU/GPU behavior. Record unsupported commands and numerical tolerances. |
| Python and distribution | Test wheels in clean supported environments without system Kaldi, Conda, or a compiler. Exercise MFA's actual Kalpy calls and selected ESPnet recipes. Test joint installation and representative workflows for pinned versions of both applications. |

The long-term installation target is one uv or pip invocation. MFA currently uses the `kalpy` and `_kalpy` interfaces to Kaldi, and ESPnet2 makes Kaldi optional. The current wheel exposes only `kaldi_rust` matrix I/O. [Kalpy](https://github.com/MontrealCorpusTools/kalpy) · [ESPnet installation](https://github.com/espnet/espnet/blob/master/doc/installation.md)

## Related implementations

A November 2026 search of public GitHub repositories, crates.io, and PyPI identified several projects with narrower scopes than full Kaldi compatibility.

- [utter](https://github.com/pyscape/utter) implements streaming recognition with Vosk/Kaldi models in Rust and ships Python bindings.
- [kaldi-fbank](https://github.com/ryaningli/kaldi-fbank) implements Kaldi-compatible filterbank features in Rust. [rustfst](https://github.com/garvys-org/rustfst) implements weighted finite-state transducer operations in Rust.
- [kaldi-hmm-gmm](https://github.com/csukuangfj/kaldi-hmm-gmm) exposes C++ HMM-GMM training and decoding to Python and provides a potential reference for future comparisons.

## Speech recognition experiments

The second project goal is to use the port to train and evaluate ASR on utterances that switch between Korean and English, returning word and phone intervals. Evaluate transcript recognition, phone and word boundaries on known transcripts, and the full pipeline on recognized transcripts separately. Use human-annotated boundaries for alignment accuracy and upstream Kaldi output for implementation parity.
