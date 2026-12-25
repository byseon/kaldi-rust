# Documentation

- [Changelog](../CHANGELOG.md) covers public versions and early development.
- [Deployment](deployment.md) covers model reuse, request limits, scaling and shutdown.
- [Performance](performance.md) includes measurements and a reproducible benchmark.
- [Publishing](../.github/PUBLISHING.md) describes release preparation and recovery.

- [Recipe catalog](recipes.md) lists corpus/version paths, upstream entry points and backend coverage.
- [mini LibriSpeech](mini-librispeech.md) records commands, measured outputs and which implementation ran each stage.
- [Licensing and distribution](licensing.md) covers the pinned Kaldi license, file-specific terms, package notices and dataset licenses.
- [Basic Rust chain recipe](../egs/mini_librispeech/chain/README.md) explains input artifacts, the LF-MMI objective and both training entry points.

- [Kaldi commands](kaldi-commands.md) lists installed and missing programs by upstream directory.
- [Montreal Forced Aligner](mfa.md) explains how to install `kaldi-rust[mfa]` and choose between official `mfa align` and `rust-mfa align`.
- [Six-layer chain2 TDNN](../egs/mini_librispeech/chain2/README.md) runs the full mini LibriSpeech CPU training and development decoding recipe.
