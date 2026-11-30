//! Raised-cosine windowed sinc kernels from Kaldi feat/resample.cc.
use crate::feat::cepstrum::{dot, project};
use std::f64::consts::{PI, TAU};

fn filter(t: f32, cutoff: f32, zeros: i32) -> f32 {
    let (t, fc, z) = (f64::from(t), f64::from(cutoff), f64::from(zeros));
    if t.abs() >= z / (2.0 * fc) {
        return 0.0;
    }
    let taper = (0.5 * (1.0 + (TAU * fc / z * t).cos())) as f32;
    let sinc = if t == 0.0 {
        2.0 * fc
    } else {
        (TAU * fc * t).sin() / (PI * t)
    };
    taper * sinc as f32
}

pub(super) struct Downsample {
    input_step: usize,
    rate: usize,
    output_rate: usize,
    width: f64,
    kernels: Vec<(isize, Vec<f32>)>,
}

impl Downsample {
    pub(super) fn new(rate: usize, output_rate: usize, cutoff: f32, zeros: i32) -> Self {
        let (mut a, mut b) = (rate, output_rate);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let width = f64::from(zeros) / (2.0 * f64::from(cutoff));
        let kernels = (0..output_rate / a)
            .map(|i| {
                let t = i as f64 / output_rate as f64;
                let first = ((t - width) * rate as f64).ceil() as isize;
                let last = ((t + width) * rate as f64).floor() as isize;
                let weights = (first..=last)
                    .map(|j| {
                        filter((j as f64 / rate as f64 - t) as f32, cutoff, zeros) / rate as f32
                    })
                    .collect();
                (first, weights)
            })
            .collect();
        Self {
            input_step: rate / a,
            rate,
            output_rate,
            width,
            kernels,
        }
    }

    pub(super) fn apply(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        let length = (samples.len() * self.output_rate).div_ceil(self.rate);
        let ticks_per_in = self.kernels.len();
        let width_ticks =
            ((self.width as f32) * (self.rate * ticks_per_in) as f32).floor() as usize;
        let nonfinal = (samples.len() * ticks_per_in)
            .saturating_sub(width_ticks)
            .div_ceil(self.input_step);
        let data = (0..length)
            .map(|i| {
                let (offset, weights) = &self.kernels[i % self.kernels.len()];
                let first = offset + ((i / self.kernels.len()) * self.input_step) as isize;
                let skip = (-first).max(0) as usize;
                let start = first.max(0) as usize;
                let count = weights
                    .len()
                    .saturating_sub(skip)
                    .min(samples.len().saturating_sub(start));
                if count == 0 {
                    0.0
                } else {
                    dot(&samples[start..start + count], &weights[skip..skip + count])
                }
            })
            .collect();
        (data, nonfinal)
    }
}

pub(super) struct LagKernel {
    first: usize,
    weights: Vec<f32>,
}

impl LagKernel {
    pub(super) fn new(lag: f32, rate: f32, first_lag: usize, num_lags: usize, zeros: i32) -> Self {
        let center = lag - first_lag as f32 / rate;
        let width = zeros as f32 / rate;
        let first = ((center - width) * rate).ceil().max(0.0) as usize;
        let last = (((center + width) * rate).floor() as usize).min(num_lags - 1);
        let weights = (first..=last)
            .map(|i| filter(center - i as f32 / rate, rate * 0.5, zeros) / rate)
            .collect();
        Self { first, weights }
    }

    pub(super) fn apply(&self, values: &[f32]) -> f32 {
        project(
            &values[self.first..self.first + self.weights.len()],
            &self.weights,
        )
    }
}
