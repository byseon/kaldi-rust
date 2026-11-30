# Approximate subset lookup

`buckets.rs` implements subset lookup used by the Kaldi graph determinizer in `../determinize_star.rs`. Its Rust regression test exercises bucket growth and choice among near-equal subsets. Run `cargo test buckets`. End-to-end graph comparisons are recorded in the [benchmark](../../docs/mini-librispeech.md).
