# TDNN model I/O and minibatches

`raw.rs` reads and writes Kaldi nnet3 raw network parameters for the supported spliced affine/ReLU/affine topology. `minibatch.rs` accumulates the gradients of indexed chain examples for one parameter update. The parent `tdnn.rs` implements the network and exposes the corresponding Python API. Use the [chain training guide](../../egs/mini_librispeech/chain/README.md) for model and example requirements.
