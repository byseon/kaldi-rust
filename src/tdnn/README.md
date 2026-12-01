# TDNN model I/O and minibatches

`raw.rs` reads and writes Kaldi nnet3 raw network parameters for the supported spliced affine/ReLU/affine topology. `minibatch.rs` accumulates the gradients of indexed chain examples for one parameter update. The parent `tdnn.rs` implements the network and exposes the corresponding Python API. Use the [chain training guide](../../egs/mini_librispeech/chain/README.md) for model and example requirements.

`nnet3-compute` scores feature tables with edge replication, frame subsampling, acoustic scaling and optional exponentiation. With `--use-priors=true` it reads a combined acoustic model and subtracts log priors before scaling. `nnet3-copy` and `nnet3-average` preserve the network configuration and ReLU statistics across text and binary serialization.

`am.rs` handles context and priors for `nnet3-am-init`, `nnet3-am-copy` and `nnet3-am-adjust-priors`. Initialization accepts an existing transition model or a binary context-dependency tree with a text HMM topology. `--set-raw-nnet` replaces the embedded network and clears existing priors when the output dimension changes. `--raw=true` extracts a standalone network.

`nnet3-info` reports the network configuration, parameter count, affine weight norms and ReLU statistics. `nnet3-am-info` also reports the acoustic output dimension and prior distribution summary.

## Stacked networks and decoding

The binary feed-forward reader supports fixed affine, affine, natural-gradient affine, rectified linear, block RMS normalization and log-softmax components. Descriptors can concatenate preceding nodes, apply time offsets and select the chunk's i-vector. `nnet3-compute` accepts raw networks or combined models with priors. `nnet3-latgen-faster` and `nnet3-latgen-faster-parallel` accept combined acoustic models, fixed HCLG files or per-utterance vector FST tables. Online i-vectors use the midpoint of each output chunk. Both decoders write raw or compact Kaldi lattices and optional word and transition-ID tables.

The stacked trainer accepts `--optimizer=natural-gradient` and `--optimizer=sgd`. Both use the LF-MMI derivative, the optional auxiliary xent output, per-frame derivative weights, affine L2 regularization, and component and whole-model max-change limits. An explicit learning rate retains each component’s rate factor. Training examples can include a separate i-vector for every sequence in a minibatch.

The natural-gradient trainer preconditions both sides of each Kaldi natural-gradient affine update. It reads the component’s rank, history, update period, and smoothing factor. It updates ReLU statistics and applies stochastic self-repair. The Rust computation scheduler and Kaldi’s compiled scheduler consume different random draws, so the same seed can produce different repair masks. The plain SGD option uses the ordinary gradient and keeps the original nonlinearity statistics.

`tools/train_chain2_cpu.py` runs the six-iteration mini LibriSpeech schedule on a prepared chain2 recipe. It selects the best job on iteration zero, averages the subsequent jobs, combines the final three models, and decodes dev-clean-2 against the supplied HCLG. Its output directory contains the per-job raw models, input hashes, individual logs, compact lattices, word hypotheses, frame alignments and strict WER.
