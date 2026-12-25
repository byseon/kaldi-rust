# Changelog

Add user-visible changes under **Unreleased**. Each version links to its files on PyPI.
Dates for a5 through a10 are the first PyPI upload in UTC. Later entries use the UTC preparation date.

## Unreleased

## 0.1.0a10 - 2026-12-25

- Reduced memory used by monolingual alignment. Rust scores features in tiles and stores compact predecessors for reachable states.
- Specialized scoring for models with 40 input features and retained the generic path for other dimensions. The public alignment API and concurrency settings are unchanged.
- On the repeated 30.6 s English example, median latency fell from 191.61 to 136.97 ms and process peak RSS from 1,601 to 614 MiB on an M4 Pro. [Measurement details](https://github.com/byseon/kaldi-rust/blob/main/docs/performance.md)

[PyPI](https://pypi.org/project/kaldi-rust/0.1.0a10/) · [Implementation #22](https://github.com/byseon/kaldi-rust/pull/22) · [Release #23](https://github.com/byseon/kaldi-rust/pull/23)

## 0.1.0a9 - 2026-12-23

- Added a reusable Python `Aligner` for monolingual recordings. Requests share model weights and keep separate decoding state.
- Added parallel acoustic scoring for exact alignment, with separate controls for active recordings and threads per recording.

[PyPI](https://pypi.org/project/kaldi-rust/0.1.0a9/) · [Implementation #20](https://github.com/byseon/kaldi-rust/pull/20) · [Release #21](https://github.com/byseon/kaldi-rust/pull/21)

## 0.1.0a8 - 2026-12-23

- Added optional English ARPAbet pronunciation generation through the `g2p-english` extra and `g2p_en` engine.
- Added optional trimming of quiet margins when estimating cepstral normalization statistics.

[PyPI](https://pypi.org/project/kaldi-rust/0.1.0a8/) · [English G2P #17](https://github.com/byseon/kaldi-rust/pull/17) · [Release #19](https://github.com/byseon/kaldi-rust/pull/19)

## 0.1.0a7 - 2026-12-22

- Expanded the MFA extra to CPython 3.11–3.13 on Apple Silicon macOS 26+ and Linux x86_64 with glibc 2.28+. Official MFA owns `mfa`. Run the Rust backend with `rust-mfa align`. Use a fresh environment when upgrading from a6.
- Added language-specific pronunciation engines, IPA output, pronunciation scores, Kaldi GOP and reference/ASR transcript alignment.

[PyPI](https://pypi.org/project/kaldi-rust/0.1.0a7/) · [Platform support #15](https://github.com/byseon/kaldi-rust/pull/15) · [CLI split #16](https://github.com/byseon/kaldi-rust/pull/16)

## 0.1.0a6 - 2026-12-01

- Added CPU chain2 training and decoding on mini LibriSpeech, multilingual batch alignment and per-language MFA G2P.
- Shipped a CPython 3.12 Apple Silicon wheel with the MFA 3.4.4 runtime alongside macOS and Linux core wheels.

[PyPI](https://pypi.org/project/kaldi-rust/0.1.0a6/) · [Release #5](https://github.com/byseon/kaldi-rust/pull/5)

## 0.1.0a5 - 2026-12-01

- Published core wheels for Apple Silicon and Linux x86_64. Added GPU chain TDNN training and documented CUDA training on a Tesla T4.
- Expanded the Kaldi command inventory from 84 to 121 names.

[PyPI](https://pypi.org/project/kaldi-rust/0.1.0a5/) · [Publication setup](https://github.com/byseon/kaldi-rust/commit/b758a72)

## Early development

These versions appear in Cargo history. The public PyPI file index starts at a5.

- [0.1.0a4](https://github.com/byseon/kaldi-rust/commit/0fc6484) added CPU chain TDNN training.
- [0.1.0a3](https://github.com/byseon/kaldi-rust/commit/21fa758) added pronunciation lexicon compilation and waveform parity checks.
- [0.1.0a2](https://github.com/byseon/kaldi-rust/commit/66f4956) added GMM training and word-search graphs.
- [0.1.0a1](https://github.com/byseon/kaldi-rust/commit/561bae3) introduced binary matrix I/O.
