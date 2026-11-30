# Kaldi pitch features

`resample.rs` implements the windowed-sinc interpolation used for the waveform and the normalized cross-correlation lag grid. `process.rs` converts the raw normalized correlation and pitch tracks into voicing, normalized log-pitch and delta-pitch features. [pitch.rs](../pitch.rs) tracks the pitch path.

The raw and processed outputs matched pinned single-threaded CPU Kaldi byte for byte on 4,044 frames at default settings and 4,056 frames at alternate settings. A multithreaded OpenBLAS reference chose an adjacent F0 on one of the 4,044 default frames (a 0.604 Hz difference). The Rust frontend uses a deterministic accumulation order.
