# Chain training examples

The Rust functions behind `nnet3-chain-get-egs`, `nnet3-chain-copy-egs`, `nnet3-chain-shuffle-egs` and `nnet3-chain-merge-egs` read and write Kaldi's `NnetChainExample` archives. The chunk generator selects spans, slices time-aligned supervision, carries the feature context and i-vector input, and applies the normalization FST. Merging reindexes several sequences into one minibatch. `precondition.rs` computes the feature statistics used before the first trainable layer.

See [the mini LibriSpeech chain2 run](../../egs/mini_librispeech/chain2/README.md) for the complete invocation.
