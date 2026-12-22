# PyPI publishing

Run `publish-pypi.yml` on `main` after verifying the training run, development WER and release wheels. The workflow checks the files in `dist/SHA256SUMS` against the version in Cargo.toml and uploads those files. PyPI grants a short-lived upload credential to this workflow through the GitHub environment named `pypi`. [PyPI project](https://pypi.org/project/kaldi-rust/)

`build-linux-wheel.yml` builds the core ABI3 wheel on a manylinux_2_28 x86_64 runner. It installs the artifact in a fresh uv environment and runs the chain, decoder and training-device tests. Use the resulting wheel and its reported SHA-256 in the release manifest.

For 0.1.0a7, configure both PyPI projects (`kaldi-rust-mfa` and `kaldi-rust`) to trust
`byseon/kaldi-rust`, workflow `publish-pypi.yml`, environment `pypi`. The workflow
publishes four runtime wheels, verifies their public SHA-256 hashes, then uploads
the two core wheels. The install check requests the MFA extra from public PyPI.
