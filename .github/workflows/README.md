# PyPI publishing

Run `publish-pypi.yml` on `main` after verifying the training run, development WER and release wheels. The workflow checks the files in `dist/SHA256SUMS` against the version in Cargo.toml and uploads those files. PyPI grants a short-lived upload credential to this workflow through the GitHub environment named `pypi`. [PyPI project](https://pypi.org/project/kaldi-rust/)
