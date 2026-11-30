//! The triangular mel bank and the single-precision matrix products in
//! Kaldi's feat/mel-computations.cc and matrix/matrix-functions.cc.
//!
//! Rust adaptation of those Apache-2.0 feature and matrix routines.
//! Copyright 2009-2011 Phonexia s.r.o., Karel Vesely, Microsoft Corporation, Go Vivace Inc.,
//! Jan Silovsky, Yanmin Qian, Saarland University, and Johns Hopkins University (author: Daniel Povey).
//! See licenses/Kaldi-COPYING.txt.
use std::f64::consts::PI;

pub(super) struct MelBank {
    bands: Vec<(usize, Vec<f32>)>,
}

impl MelBank {
    pub(super) fn new(
        count: usize,
        fft_size: usize,
        sample_rate: f32,
        high_frequency: f32,
    ) -> Self {
        let mel = kaldi_fbank::mel_scale;
        let low = mel(20.);
        let step = (mel(high_frequency) - low) / (count + 1) as f32;
        let edges: Vec<_> = (0..count + 2)
            .map(|i| (i as f32).mul_add(step, low))
            .collect();
        let width = sample_rate / fft_size as f32;
        let freq: Vec<_> = (0..fft_size / 2).map(|i| mel(i as f32 * width)).collect();
        let bands = edges
            .windows(3)
            .map(|edge| {
                let start = freq.partition_point(|f| *f <= edge[0]);
                let end = freq.partition_point(|f| *f < edge[2]);
                let weights = freq[start..end]
                    .iter()
                    .map(|&f| {
                        if f <= edge[1] {
                            (f - edge[0]) / (edge[1] - edge[0])
                        } else {
                            (edge[2] - f) / (edge[2] - edge[1])
                        }
                    })
                    .collect();
                (start, weights)
            })
            .collect();
        Self { bands }
    }

    pub(super) fn compute(&self, spectrum: &[f32], result: &mut [f32]) {
        for ((start, weights), out) in self.bands.iter().zip(result) {
            *out = weights
                .iter()
                .zip(&spectrum[*start..])
                .fold(0., |sum, (&w, &x)| w.mul_add(x, sum));
        }
    }
}

pub(super) fn dct_row(index: usize, count: usize) -> Vec<f32> {
    let scale = ((if index == 0 { 1. } else { 2. }) / count as f64).sqrt() as f32;
    (0..count)
        .map(|n| {
            let angle = PI / count as f64 * (n as f64 + 0.5) * index as f64;
            (f64::from(scale) * angle.cos()) as f32
        })
        .collect()
}

/// Group the DCT products into the same lanes as the OpenBLAS ARM64 SGEMV
/// used by our reference build. Kaldi applies each row in single precision.
pub(crate) fn project(row: &[f32], values: &[f32]) -> f32 {
    let mut sums = [0f32; 16];
    let mut i = 0;
    while i + 32 <= row.len() {
        for j in 0..32 {
            sums[j % 16] = row[i + j].mul_add(values[i + j], sums[j % 16]);
        }
        i += 32;
    }
    for j in 0..8 {
        sums[j] += sums[j + 8];
    }
    while i + 8 <= row.len() {
        for j in 0..8 {
            sums[j] = row[i + j].mul_add(values[i + j], sums[j]);
        }
        i += 8;
    }
    let even = (sums[0] + sums[2]) + (sums[4] + sums[6]);
    let odd = (sums[1] + sums[3]) + (sums[5] + sums[7]);
    row[i..]
        .iter()
        .zip(&values[i..])
        .fold(even + odd, |sum, (&a, &b)| a.mul_add(b, sum))
}

/// Raw frame energy uses Kaldi's single-precision VecVec (SDOT).
pub(super) fn energy(values: &[f32]) -> f32 {
    dot(values, values)
}

/// Single-precision input dot product using the SDOT reduction order.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0f32; 32];
    let bulk = a.len() / 64 * 64;
    for offset in (0..bulk).step_by(64) {
        for i in 0..64 {
            lanes[i % 32] = a[offset + i].mul_add(b[offset + i], lanes[i % 32]);
        }
    }
    let mut sums = [0f32; 4];
    for i in 0..4 {
        sums[i] = ((lanes[i] + lanes[4 + i]) + (lanes[8 + i] + lanes[12 + i]))
            + ((lanes[16 + i] + lanes[20 + i]) + (lanes[24 + i] + lanes[28 + i]));
    }
    let sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    a[bulk..]
        .iter()
        .zip(&b[bulk..])
        .fold(sum, |total, (&x, &y)| x.mul_add(y, total))
}
