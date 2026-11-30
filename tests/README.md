# Tests

Install the wheel in an active environment, then run `python -m unittest discover -s tests` from the repository root. Tests cover binary formats, graphs, training, decoding and console entry points. The basic chain recipe test constructs its own aligned feature data and reloads the trained raw model. Optional native comparisons use `KALDI_RUST_NATIVE_BIN` and, where documented, `KALDI_RUST_MINI_LIBRISPEECH`. See the [reproduction guide](../docs/mini-librispeech.md).
