# Diagonal GMM scoring

`decoder_score.rs` evaluates acoustic pdf likelihoods in the precision and reduction order used by the reference decoder. The parent `gmm.rs` handles model I/O and Gaussian parameters. See the [waveform comparison](../../docs/mini-librispeech.md#compare-both-recognizers-from-raw-audio) for independent decoder measurements.
