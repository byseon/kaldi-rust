# Feature archive codec

`codec.rs` reads and writes Kaldi dense and compressed feature matrix payloads. The parent `feature_archive.rs` exposes matrix and CMVN operations to Python. The chain example reader reuses this codec for the acoustic inputs embedded in an example.
