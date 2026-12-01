# i-vector extractor

The extractor accumulates Gaussian posterior statistics over speaker frames and estimates 100-dimensional i-vectors in the mini LibriSpeech recipe. `io.rs` handles the Kaldi extractor and accumulator formats, `stats.rs` implements training statistics, and `online.rs` produces incremental speaker vectors at the requested period. [Command entry points](../../python/kaldi_rust/ivector_cli.py)
