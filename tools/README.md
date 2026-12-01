# Recipe and verification tools

`kaldi_recipe.py` lists or selects drivers from the pinned Kaldi tree. `run_mini_librispeech.py` prepares a private recipe tree, guards backend commands and records outputs. Run the basic Rust chain experiment through [egs/mini_librispeech](../egs/mini_librispeech/README.md). `check_cpu_chain.py` and `run_cpu_tdnn.py` run the original C++ chain implementation for comparison. `compare_chain_tdnn.py` compares objectives and updated parameters from matched initial models. `check_chain_objective.py` exercises numerator and denominator calculations against the native library. Other comparison tools verify specific Kaldi artifacts or independent waveform decoding. See [benchmark commands](../docs/mini-librispeech.md), the [catalog](../docs/recipes.md) and the [license-check instructions](../docs/licensing.md).

For the six-layer chain2 TDNN, start with the [mini LibriSpeech CPU recipe](../egs/mini_librispeech/chain2/README.md). It calls `prepare_chain2_training_examples.sh` to build the training examples, `train_chain2_cpu.py` to run the scheduled training jobs and decode, and `score_chain2_dev.py` to score the development lattices.

`build_mfa_macos.sh` builds the MFA runtime libraries and combines them with a core Rust wheel. [MFA platform and build requirements](../docs/mfa.md)
