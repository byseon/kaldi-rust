# Recipe and verification tools

[Release preparation](../.github/PUBLISHING.md) uses `release.py` to update version references, verify wheels and extract GitHub release notes. [Alignment benchmarking](../docs/performance.md) uses `benchmark_alignment.py`.

`kaldi_recipe.py` lists or selects drivers from the pinned Kaldi tree. `run_mini_librispeech.py` prepares a private recipe tree, guards backend commands and records outputs. Run the basic Rust chain experiment through [egs/mini_librispeech](../egs/mini_librispeech/README.md). `check_cpu_chain.py` and `run_cpu_tdnn.py` run the original C++ chain implementation for comparison. `compare_chain_tdnn.py` compares objectives and updated parameters from matched initial models. `check_chain_objective.py` exercises numerator and denominator calculations against the native library. Other comparison tools verify specific Kaldi artifacts or independent waveform decoding. See [benchmark commands](../docs/mini-librispeech.md), the [catalog](../docs/recipes.md) and the [license-check instructions](../docs/licensing.md).

For the six-layer chain2 TDNN, start with the [mini LibriSpeech CPU recipe](../egs/mini_librispeech/chain2/README.md). It calls `prepare_chain2_training_examples.sh` to build the training examples, `train_chain2_cpu.py` to run the scheduled training jobs and decode, and `score_chain2_dev.py` to score the development lattices.

`build_mfa_macos.sh` adds Pynini and OpenFst to Apple Silicon kaldi-rust wheels for CPython 3.11–3.13. [MFA platform and build requirements](../docs/mfa.md)

To check phone substitutions against human annotations, use a local copy of [SpeechOcean762](https://github.com/jimbozhang/speechocean762/tree/613968e3b0b789fc33936fb5eba1973176ba7d11) and a uv project with `kaldi-rust[mfa]==0.1.0a10`. The probe calls `rust-mfa multilingual` by default. Run the command below from your uv project, with the repository path adjusted as needed.

```sh
uv run python /path/to/kaldi-rust/tools/check_speechocean_gop.py \
  /path/to/speechocean762 /path/to/english_us_arpa.zip scores.json
```

The probe selects the first eligible utterance from each of 20 distinct speakers in the official test split, in utterance ID order. It compares the first annotated single-phone substitution with a phone given full marks in the same recording, preferring the same canonical base phone for the control. It aligns the canonical transcript and scores 39 ARPAbet base phones at each probe interval using one stress form per vowel. The annotated substitution is used only for selection and evaluation. The JSON report includes individual predictions and separate summary counts for substitutions and controls. Deletions and unknown or multi-phone substitutions are outside this probe.
