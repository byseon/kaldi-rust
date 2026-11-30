# MFCC internals

`fft.rs` computes the real split-radix spectrum. `cepstrum.rs` applies the mel filters and cepstral transform. The parent `feat.rs` handles framing, windowing, dither and public bindings. Feature tests exercise both numeric outputs and the wheel's command-line behavior.
