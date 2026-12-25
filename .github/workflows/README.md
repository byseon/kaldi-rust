# PyPI publishing

A merge changing `dist/SHA256SUMS` on `main` starts `publish-pypi.yml`.
Complete the [release checklist](../PUBLISHING.md) before merging.
The workflow also supports manual dispatch on `main` for recovery. The workflow checks the files in `dist/SHA256SUMS` against the version in Cargo.toml and uploads those files. PyPI grants a short-lived upload credential to this workflow through the GitHub environment named `pypi`. [PyPI project](https://pypi.org/project/kaldi-rust/)

`build-linux-wheel.yml` builds the core ABI3 wheel on a manylinux_2_28 x86_64 runner. It installs the artifact in a fresh uv environment and runs the chain, decoder and training-device tests. Use the resulting wheel and its reported SHA-256 in the release manifest.

For 0.1.0a10 the workflow publishes five wheels under the existing `kaldi-rust`
project. Three macOS wheels include Pynini. The Linux install check verifies
both official `mfa` and `rust-mfa` after installing the extra.
