# kaldi-rust

kaldi-rust brings Kaldi speech recognition, training and alignment tools to Python through a compiled Rust wheel. It is intended for people who want to run speech recipes with uv or pip. On CPU, the port trains GMM acoustic models, builds word-search graphs, recognizes speech and produces word and phone intervals. It also provides a basic chain TDNN trainer using lattice-free maximum mutual information (LF-MMI).

Start with the [runnable mini LibriSpeech recipe](egs/mini_librispeech/README.md). The [command inventory](docs/kaldi-commands.md) lists each missing Kaldi program. The [recipe catalog](docs/recipes.md) describes tested workflows. The [license guide](docs/licensing.md) explains modification and redistribution terms and the notices included in released artifacts.

## Install with uv

From a checkout on Apple Silicon macOS, install the prebuilt wheel in a fresh Python environment.

```sh
uv venv --python 3.12
uv pip install ./dist/kaldi_rust-0.1.0a5-cp310-abi3-macosx_11_0_arm64.whl
uv run --no-sync compute-mfcc-feats --help
```

For command-line use only, a matching prebuilt wheel can also be installed into uv's isolated tool environment. The following command uses Apple Silicon macOS.

```sh
uv tool install --python 3.12 ./dist/kaldi_rust-0.1.0a5-cp310-abi3-macosx_11_0_arm64.whl
kaldi-rust-train-chain --help
```

To rebuild from source, install a Rust toolchain and run `uv build --wheel`. The wheel contains the Rust extension and Kaldi-style executable entry points. A matching prebuilt wheel installs with uv or pip without a compiler, a Kaldi installation or Conda. The development builds exercised here use Apple Silicon and CPython. Publishing tested wheels on PyPI for multiple operating systems remains a release milestone.

## Train a chain TDNN on CPU

Activate the environment containing the wheel. For an existing mini LibriSpeech `s5` experiment with features and monophone alignments, use the chain driver.

```sh
. .venv/bin/activate
./egs/mini_librispeech/chain/run.sh /path/to/s5 exp/chain_tdnn
```

From a pinned upstream source checkout and a download cache, the full driver prepares the data and alignments with the Rust wheel and then trains the network.

```sh
./egs/mini_librispeech/run.sh /path/to/kaldi-source /path/to/corpus /path/to/new-experiment
```

The default recipe trained on 500 real utterances over two epochs. The frame-averaged LF-MMI increased from −1.402817 to −0.588534 after reloading the Kaldi-readable raw network. The [chain guide](egs/mini_librispeech/chain/README.md) covers settings, supported example formats and a short eight-recording run. The [benchmark](docs/mini-librispeech.md) distinguishes this basic architecture from upstream stage 9.

## What runs today

The wheel has run the original mini-LibriSpeech recipe through monophone, delta-triphone, LDA+MLLT and speaker-adaptive GMM training on CPU. Monophone, triphone and LDA+MLLT alignments each cover all 1,519 training utterances. The Rust graph tools compile a pronunciation lexicon and ARPA trigram into a word-search HCLG for the wheel's trained models. The acceptance runner guards the Kaldi command names so an installed C++ executable cannot silently supply a missing Rust command. See the [CPU results and reproduction commands](docs/mini-librispeech.md).

| Function | Implemented surface |
| --- | --- |
| Feature extraction and storage | MFCCs, compressed and uncompressed binary feature archives, SCP offsets, per-speaker CMVN, normalization and delta features. |
| Language models and graphs | ARPA backoff grammars, constant ARPA compilation, lexicon disambiguation, transcript-to-HMM training graph compilation, HCLG word-search graph construction and FST stochasticity checks. |
| Chain TDNN training | LF-MMI numerator and denominator forward–backward, phone n-gram estimation, denominator and normalization FSTs, frame and minibatch training, and text/binary raw networks for the single-input affine/ReLU/affine topology. |
| Acoustic model training | Monophone initialization, phonetic clustering and decision trees, Gaussian mixture splitting, transition and acoustic re-estimation, context-dependent alignment conversion, spliced features, LDA, MLLT and fMLLR. |
| Alignment and recognition | Transcript-constrained Viterbi alignment, word and phone CTM intervals, GMM word recognition using the graph’s pronunciation lexicon and language model, word lattices, language-model rescoring and word-error scoring. |

The original YesNo driver also trained and decoded with the wheel on 8 kHz audio. The catalog includes the exact split, scoring and invoked commands. [YesNo and other upstream drivers](docs/recipes.md)

Online recognition, general nnet3 networks, full upstream chain recipes and many other Kaldi commands still need implementation and testing. The native CPU reference and wheel results are reported separately in the benchmark.

With a prepared static lexicon and grammar, the Python API builds the word-search graph in memory. Its inputs and output use Kaldi and OpenFst binary formats.

```python
from pathlib import Path
from kaldi_rust import build_hclg

lang = Path("data/lang_test_tgsmall")
model = Path("exp/tri1")
graph = build_hclg(
    (lang / "L_disambig.fst").read_bytes(),
    (lang / "G.fst").read_bytes(),
    (model / "tree").read_bytes(),
    (model / "final.mdl").read_bytes(),
    list(map(int, (lang / "phones/disambig.int").read_text().split())),
)
Path("HCLG.fst").write_bytes(graph)
```

With a fixed English triphone GMM, the Rust-built graph matched the 486,109,477-byte C++ graph byte for byte. Starting from the audio, both recognizers independently produced identical word sequences and word and phone timestamps for all 8,423 LibriSpeech recordings tested. Of these, the 2,864 dev-other recordings were held aside until the wheel and graphs were fixed. [Waveform comparison and full counts](docs/mini-librispeech.md#compare-both-recognizers-from-raw-audio)

## Compatibility milestones

The initial upstream reference is [Kaldi at e02e35f](https://github.com/kaldi-asr/kaldi/tree/e02e35f0254bb033fab73d1df99fc34123e31d56). Compatibility is measured at the file, command, and workflow levels. For each command, compare accepted inputs and options, output artifacts, exit status, and numerical results against that reference.

| Area | Evidence needed |
| --- | --- |
| I/O and features | Exchange binary and text objects, keyed archives, SCP offsets, and compressed features in both directions with upstream. Compare MFCC, filterbank, CMVN, and delta outputs on fixed audio. |
| Classical training and decoding | Run a small reproducible recipe from audio and transcripts through monophone and context-dependent GMM-HMM training, speaker adaptation, graph construction, decoding, and forced alignment. Exchange acoustic models, trees, alignments, graphs, and lattices with upstream at intermediate stages. |
| Remaining toolkit | Inventory the executables and options in the pinned tree. Cover remaining model families, including additional nnet3 architectures and full upstream chain training, online and batch decoding, language modeling, speaker workflows, and CPU/GPU behavior. Record unsupported commands and numerical tolerances. |
| Python and distribution | Test wheels in clean supported environments without system Kaldi, Conda, or a compiler. Exercise MFA's actual Kalpy calls and selected ESPnet recipes. Test joint installation and representative workflows for pinned versions of both applications. |

### MFA compatibility

MFA 3.4.4 can now run its corpus workflow with Rust GMM or basic chain TDNN scoring. The `mfa` extra for the Apple Silicon CPython 3.12 wheel installs the Python dependencies. On first use, the project alignment command prepares genuine Kalpy and Pynini bindings from pinned conda-forge archives. This uses uv and does not require a Conda installation. MFA handles tokenization, the pronunciation lexicon, the corpus database and TextGrid export. Rust compiles the fixed-transcript graphs and performs the acoustic alignment.

```sh
uvx --python 3.12 --from './dist/kaldi_rust-0.1.0a5-cp310-abi3-macosx_11_0_arm64.whl[mfa]' \
  kaldi-rust-mfa-corpus-align --chain-model /path/to/chain/final.raw \
  recordings/ english.dict matching-mono.zip textgrids/ --acoustic_scale 1.0
```

Each recording needs a transcript. The ZIP supplies the transition model, tree and phone IDs used to train the network. Omit `--chain-model` for GMM scoring. See the [MFA installation, model export and verified examples](docs/mfa.md).

ESPnet2 makes Kaldi optional. Joint installation and execution with ESPnet remain a separate integration target. [ESPnet installation](https://github.com/espnet/espnet/blob/master/doc/installation.md)

## Related implementations

A November 2026 search of public GitHub repositories, crates.io, and PyPI identified several projects with narrower scopes than full Kaldi compatibility.

- [utter](https://github.com/pyscape/utter) implements streaming recognition with Vosk/Kaldi models in Rust and ships Python bindings.
- [kaldi-fbank](https://github.com/ryaningli/kaldi-fbank) implements Kaldi-compatible filterbank features in Rust. [rustfst](https://github.com/garvys-org/rustfst) implements weighted finite-state transducer operations in Rust.
- [kaldi-hmm-gmm](https://github.com/csukuangfj/kaldi-hmm-gmm) exposes C++ HMM-GMM training and decoding to Python and provides a potential reference for future comparisons.

## Speech recognition experiments

The second project goal is to use the port to train and evaluate ASR on utterances that switch between Korean and English, returning word and phone intervals. Evaluate transcript recognition, phone and word boundaries on known transcripts, and the full pipeline on recognized transcripts separately. Use human-annotated boundaries for alignment accuracy and upstream Kaldi output for implementation parity.


## License

Original kaldi-rust code is licensed under Apache 2.0. Kaldi, OpenFst and other third-party contributions retain their applicable licenses and notices. The wheel includes the project license and third-party notices. [Apache 2.0 license](LICENSE) · [Distribution and attributions](docs/licensing.md)
