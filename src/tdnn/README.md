# TDNN model I/O and minibatches

`raw.rs` reads and writes Kaldi nnet3 raw network parameters for the supported spliced affine/ReLU/affine topology. `minibatch.rs` accumulates the gradients of indexed chain examples for one parameter update. The parent `tdnn.rs` implements the network and exposes the corresponding Python API. Use the [chain training guide](../../egs/mini_librispeech/chain/README.md) for model and example requirements.

`nnet3-compute` scores feature tables with edge replication, frame subsampling, acoustic scaling and optional exponentiation. With `--use-priors=true` it reads a combined acoustic model and subtracts log priors before scaling. `nnet3-copy` and `nnet3-average` preserve the network configuration and ReLU statistics across text and binary serialization.

`am.rs` handles context and priors for `nnet3-am-init`, `nnet3-am-copy` and `nnet3-am-adjust-priors`. Initialization accepts an existing transition model or a binary context-dependency tree with a text HMM topology. `--set-raw-nnet` replaces the embedded network and clears existing priors when the output dimension changes. `--raw=true` extracts a standalone network.

`nnet3-info` reports the network configuration, parameter count, affine weight norms and ReLU statistics. `nnet3-am-info` also reports the acoustic output dimension and prior distribution summary.
