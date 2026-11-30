# Rust library

`lib.rs` registers the Python extension. The speech pipeline spans feature extraction (`feat.rs`), acoustic and transition models (`gmm.rs`, `training.rs`), graph construction (`hclg.rs`), decoding and alignment. Chain training uses `chain_phone_lm.rs` and `chain_graph.rs` for phone language models and HMM graphs, `chain_objective.rs` for sequence probabilities and posteriors, and `tdnn.rs` for forward propagation, SGD and raw-model I/O. Run `cargo test --locked` for Rust unit tests. The [Python package](../python/kaldi_rust/README.md) drives the command-line recipe.
