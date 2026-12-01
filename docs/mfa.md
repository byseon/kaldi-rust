# Montreal Forced Aligner

The wheel aligns one recording or an MFA corpus with a diagonal GMM or a matching chain TDNN. MFA 3.4.4 normalizes transcripts and loads the acoustic model. MFA and Kalpy build the pronunciation lexicon FST and map transcript tokens to word IDs. Rust compiles each fixed transcript and the lexicon into a transition-ID graph, scores acoustic frames and selects the alignment path. Kalpy converts the chosen transitions and words to intervals. Both commands export Praat TextGrids.

## Runtime

On native Apple Silicon macOS, the `mfa` extra and runtime launcher work with a CPython 3.12 uv environment. The first launch downloads ten pinned conda-forge binary archives (28.6 MB in total) and checks each SHA-256. No Conda installation, C++ compiler or existing Kaldi tree is needed.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install '/path/to/kaldi_rust-0.1.0a5-1-cp310-abi3-macosx_11_0_arm64.whl[mfa]'
kaldi-rust-mfa-runtime -- mfa version
kaldi-rust-mfa-align --help
```

For a temporary uv tool environment, use the same wheel with `uvx`.

```sh
uvx --python 3.12 --from '/path/to/kaldi_rust-0.1.0a5-1-cp310-abi3-macosx_11_0_arm64.whl[mfa]' \
  kaldi-rust-mfa-corpus-align corpus english.dict mini-mono.zip grids
```

The two project alignment commands prepare the private runtime on first use when Kalpy or Pynini is missing. Stock `mfa` commands use `kaldi-rust-mfa-runtime -- mfa …`. `python -m kaldi_rust.mfa_model` needs only the Rust wheel. The launcher makes the private bindings importable by the child process and puts the active Python environment’s command directory first on `PATH`. All eleven Kaldi/OpenFst commands that MFA checks at startup come from the Rust wheel, including `compute-and-process-kaldi-pitch-feats`, `lattice-oracle` and `fstcompile`. The native prefix contains shared libraries, Python bindings and notices.

The launcher caches downloads under `~/Library/Caches/kaldi-rust/mfa/packages` and publishes the verified runtime as a versioned directory under `runtimes`. Run `kaldi-rust-mfa-runtime` with no arguments to print that directory. It contains the artifact manifest, upstream licenses and package metadata under `notices/`. To reproduce the installation offline, copy the ten original `.conda` files into a local directory and use `kaldi-rust-mfa-runtime --offline --cache ./packages --runtime-dir ./runtime -- mfa version`. Together the packages supply Kalpy 0.10.6, Pynini 2.1.7, Kaldi 5.5.1172 CPU, OpenFst 1.8.4, libc++, OpenBLAS, CBLAS, LAPACK and the GCC/Fortran runtime. Each exact build, checksum and license is recorded in the wheel. [Package manifest](../python/kaldi_rust/mfa_runtime_lock.py)

On other platforms, use the wheel with an existing working MFA 3.4.4 Python runtime that includes Kalpy and Pynini. MFA imports the native `_kalpy` extension at startup. Kalpy 0.10.6 publishes a source distribution on PyPI, and Pynini 2.1.7's CPython 3.12 wheel targets Linux x86-64. [MFA installation](https://montreal-forced-aligner.readthedocs.io/en/latest/installation.html) · [Kalpy 0.10.6 files](https://pypi.org/project/kalpy-kaldi/0.10.6/#files) · [Pynini 2.1.7 files](https://pypi.org/project/pynini/2.1.7/#files)

## Stock MFA with a Rust-trained model

Use the `exp/mono` directory produced by the mini LibriSpeech training recipe. The export command preserves `final.mdl`, `tree` and `phones.txt` and adds MFA metadata for its 39-dimensional MFCC+deltas configuration. The pronunciation dictionary must use the model's stressed ARPAbet symbols, with the word and pronunciation separated by a tab. Stock `mfa align` discovers recordings and their corresponding `.lab` transcripts in the corpus directory.

```sh
python -m kaldi_rust.mfa_model /path/to/s5/exp/mono mini-mono.zip
kaldi-rust-mfa-runtime -- mfa align ./corpus ./english.dict ./mini-mono.zip ./stock-grids --single_speaker
```

Stock MFA uses Kalpy's GMM decoder in this command. The Rust contribution is model training and export. MFA and Kalpy execute the corpus workflow and produce the TextGrids. The original phone symbol IDs matter because position-dependent variants can be numbered differently by different lexicon builders. [MFA 3.4.4 alignment worker](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner/blob/v3.4.4/montreal_forced_aligner/alignment/multiprocessing.py)

## Single-recording Rust decoding

```sh
kaldi-rust-mfa-align recording.wav transcript.lab english.dict mini-mono.zip gmm.TextGrid
kaldi-rust-mfa-align recording.wav transcript.lab english.dict mini-mono.zip chain.TextGrid \
  --chain-model /path/to/chain/final.raw
```

In GMM mode, Kalpy extracts and transforms features according to the MFA acoustic archive. The command uses the speaker-independent alignment model (`final.alimdl` if supplied) and Rust computes the Gaussian likelihoods and the best path. The command also accepts an extracted MFA acoustic model directory.

With `--chain-model`, provide the **same transition-model pdf mapping, tree and phone inventory used to train the network**. Equal pdf counts alone cannot establish that the pdf indices mean the same thing. The command supports this repository's frame-subsampling-1, 13-input mini LibriSpeech CPU network. Rust computes MFCCs, mean and variance normalization, TDNN scores and the transcript-constrained Viterbi path. The frame shift is 10 ms. By default it computes CMVN over the recording. Use `--cmvn-stats speaker.cmvn` to supply a standalone Kaldi CMVN matrix accumulated over the speaker. The returned word IDs come from the winning graph arcs. [Training recipe](../egs/mini_librispeech/chain/README.md)

## Corpus Rust decoding

```sh
kaldi-rust-mfa-corpus-align ./corpus english.dict mini-mono.zip ./gmm-grids
kaldi-rust-mfa-corpus-align ./corpus english.dict mini-mono.zip ./chain-grids \
  --chain-model /path/to/chain/final.raw
```

The corpus command runs the installed MFA `align` workflow with a process-local Rust scoring worker. MFA manages corpus loading, lexical FST construction, the SQLite database and exports. Rust expands the lexicon and the fixed transcript into the context-dependent HMM graph. `--num_jobs` selects the number of threaded jobs. In chain mode the worker reads the original audio for each utterance, applies its channel and segment boundaries, builds speaker CMVN statistics and computes the 13-input network's frame scores. The selected MFA model and network must share transition and pdf IDs. The command isolates the GMM work directory and keys chain work directories by the network file's SHA-256. Stock MFA keeps its own work directory.

## Real-speech check

On macOS 26.6.2 arm64, a fresh uv CPython 3.12.12 environment installed the `0.1.0a5` wheel with the `mfa` extra. The launcher fetched the pinned packages into an empty home with the initial `PATH` restricted to `/usr/bin:/bin`. Stock `mfa version` returned `3.4.4`. Offline launches then reproduced the stock GMM and single-recording chain TextGrids byte for byte. A second offline installation from the same package cache ran the Rust corpus worker on all 202 frames and produced the same GMM TextGrid as stock MFA.

The library-only runtime was also tested with `PATH` containing only the wheel environment’s `bin`, `/usr/bin` and `/bin`. MFA’s `check_third_party()` accepted all eleven wheel commands. With that same path, stock MFA, the Rust corpus GMM and the Rust corpus chain worker each aligned both recordings below. All six TextGrids matched their respective reference runs byte for byte.

The held-out LibriSpeech `dev-clean-2` recording `1272-135031-0012` lasts 2.04 s. Its transcript is “Where is my brother now”. The table shows non-silence word intervals in seconds. Each GMM column had identical boundaries from stock `mfa align` and the single-recording Rust decoder. The chain column used the repository's 127-pdf TDNN trained on 1,519 utterances, with recording-level CMVN. [Official English ARPA v3.0.0 acoustic archive](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_us_arpa-v3.0.0)

| Word | Rust-trained monophone GMM | Official English ARPA GMM | Rust chain TDNN |
| --- | --- | --- | --- |
| where | 0.56–0.89 | 0.52–0.86 | 0.53–0.90 |
| is | 0.89–1.02 | 0.86–1.01 | 0.90–1.02 |
| my | 1.02–1.11 | 1.01–1.12 | 1.02–1.12 |
| brother | 1.11–1.43 | 1.12–1.42 | 1.12–1.42 |
| now | 1.43–1.85 | 1.42–1.89 | 1.42–1.84 |

The single-recording exporter includes the lexicon's `<eps>` intervals for leading and trailing silence. Stock corpus export uses blank intervals there. The measured boundaries cover this recording and model configuration.

A separate direct `uvx --python 3.12 --from '...whl[mfa]' kaldi-rust-mfa-corpus-align` run started with a new home and empty caches. uv downloaded CPython and installed 61 packages. The command prepared the private runtime and aligned two recordings of the same speaker, `1272-135031-0012` and `1272-135031-0014`. Their durations were 2.04 and 1.74 s. The Rust corpus GMM matched all eight stock word intervals. The corpus chain worker decoded 202 and 172 frames. All eight chain word intervals matched the single-recording decoder when supplied with the same speaker CMVN statistics independently computed from the two source recordings.

Fixed-transcript mode uses the Rust training-graph compiler on both the single-recording and corpus paths. MFA's optional interjection and cutoff-word verification graphs require a different input graph. The stock `mfa align` comparison uses its original Kalpy graph compiler and decoder.

On both held-out recordings, the Rust corpus GMM also produced byte-identical TextGrids to stock MFA with the official English US ARPA acoustic archive. The weighted transition-ID input graphs produced by the two compilers agreed in an OpenFst equivalence check (tolerance 0.001) for the two transcripts under both the monophone and ARPA models.

The installed release wheel also trained a new chain TDNN with `kaldi-rust-train-chain` on 16 mini LibriSpeech training utterances (14,614 frames per epoch, two CPU epochs). The reloaded model improved from −1.294888 to −0.876279 LF-MMI per frame. Packaging that training run's own monophone model and tree and passing the new `final.raw` to the corpus command produced TextGrids for both held-out recordings (202 and 172 frames).
