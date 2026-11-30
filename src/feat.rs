pub(crate) mod cepstrum;
mod fft;

use crate::kaldi_random::Random;
use kaldi_fbank::{FeatureWindowFunction, FrameExtractionOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::f64::consts::PI;

/// One process-local frame seed sequence and reusable analysis workspace per WAV table.
#[pyclass]
struct _MfccExtractor {
    dither: f32,
    use_energy: bool,
    seeds: Random,
    frame_len: usize,
    frame_shift: usize,
    preemphasis: f32,
    window: FeatureWindowFunction,
    frame: Vec<f32>,
    fft: fft::RealFft,
    filters: cepstrum::MelBank,
    log_mel: Vec<f32>,
    dct: Vec<Vec<f32>>,
    lifter: Vec<f32>,
}

#[pymethods]
impl _MfccExtractor {
    #[new]
    #[pyo3(signature = (use_energy=false, dither=1.0, high_resolution=false, seed=0, sample_rate=16000))]
    fn new(
        use_energy: bool,
        dither: f32,
        high_resolution: bool,
        seed: u32,
        sample_rate: u32,
    ) -> PyResult<Self> {
        if !dither.is_finite() || dither < 0.0 {
            return Err(PyValueError::new_err(
                "dither must be finite and nonnegative",
            ));
        }
        if !matches!(sample_rate, 8000 | 16000) || (high_resolution && sample_rate != 16000) {
            return Err(PyValueError::new_err(
                "expected 8000 or 16000 Hz mono audio (16000 for high resolution)",
            ));
        }
        let opts = FrameExtractionOptions {
            samp_freq: sample_rate as f32,
            ..Default::default()
        };
        let frame_len = opts.window_size() as usize;
        let frame_shift = opts.window_shift() as usize;
        let fft_size = opts.padded_window_size() as usize;
        let window = FeatureWindowFunction::from_frame_opts(&opts);
        let frame = vec![0.; fft_size];
        let (num_bins, num_ceps, high_hz) = if high_resolution {
            (40, 40, 7600.)
        } else {
            (23, 13, opts.samp_freq / 2.)
        };
        let fft = fft::RealFft::new(fft_size);
        let filters = cepstrum::MelBank::new(num_bins, fft_size, opts.samp_freq, high_hz);
        let log_mel = vec![0.; num_bins];
        let dct: Vec<_> = (0..num_ceps)
            .map(|c| cepstrum::dct_row(c, num_bins))
            .collect();
        let lifter: Vec<_> = (0..num_ceps)
            .map(|c| (1. + 11. * (PI * c as f64 / 22.).sin()) as f32)
            .collect();
        Ok(Self {
            dither,
            use_energy,
            seeds: Random(seed.wrapping_add(1)),
            frame_len,
            frame_shift,
            preemphasis: opts.preemph_coeff,
            window,
            frame,
            fft,
            filters,
            log_mel,
            dct,
            lifter,
        })
    }
    fn compute(&mut self, py: Python<'_>, samples: Vec<f32>) -> PyResult<Vec<Vec<f32>>> {
        py.detach(|| {
            if samples.iter().any(|x| !x.is_finite()) {
                return Err(PyValueError::new_err("samples must be finite"));
            }
            Ok(samples
                .windows(self.frame_len)
                .step_by(self.frame_shift)
                .map(|wave| {
                    self.frame[..self.frame_len].copy_from_slice(wave);
                    self.frame[self.frame_len..].fill(0.0);
                    let data = &mut self.frame[..self.frame_len];
                    if self.dither != 0. {
                        // Kaldi's RandomState takes one seed from the process RNG for
                        // every overlapping frame and advances only its local rand_r
                        // state for the two draws per Box-Muller sample.
                        let mut local = Random(self.seeds.next() as u32 + 27437);
                        for sample in data.iter_mut() {
                            *sample = local.gaussian().mul_add(self.dither, *sample);
                        }
                    }
                    let mean = data.iter().sum::<f32>() / self.frame_len as f32;
                    for x in data.iter_mut() {
                        *x -= mean;
                    }
                    let raw_energy = self
                        .use_energy
                        .then(|| cepstrum::energy(data).max(f32::EPSILON).ln());
                    // Kaldi's pre-emphasis and its single sample of left padding both
                    // use the original, DC-centered samples in this frame.
                    for i in (1..self.frame_len).rev() {
                        data[i] = (-self.preemphasis).mul_add(data[i - 1], data[i]);
                    }
                    data[0] = (-self.preemphasis).mul_add(data[0], data[0]);
                    self.window.apply(data);
                    self.fft.compute(&mut self.frame);
                    fft::power_spectrum(&mut self.frame);
                    self.filters.compute(&self.frame, &mut self.log_mel);
                    for value in &mut self.log_mel {
                        *value = value.max(f32::EPSILON).ln();
                    }
                    let mut cepstra: Vec<f32> = self
                        .dct
                        .iter()
                        .zip(&self.lifter)
                        .map(|(row, weight)| cepstrum::project(row, &self.log_mel) * weight)
                        .collect();
                    if let Some(energy) = raw_energy {
                        cepstra[0] = energy;
                    }
                    cepstra
                })
                .collect())
        })
    }
}

/// Compute MFCCs for 8 kHz YesNo or 16 kHz mini LibriSpeech mono audio.
///
/// Pass samples in signed 16-bit PCM amplitude units. Multiply normalized
/// floating-point audio by 32768 first. Each complete 25 ms frame produces 13
/// coefficients every 10 ms. The high_resolution preset produces 40 coefficients
/// and sets the upper mel cutoff to 7600 Hz. use_energy replaces C0 with raw
/// log energy. Dither is Gaussian noise in PCM units with a repeatable seed.
/// Seed zero starts a fresh native CLI stream for this utterance. Set dither=0
/// to disable the added noise.
#[pyfunction(signature = (samples, sample_rate=16000, *, use_energy=false, dither=1.0, high_resolution=false, seed=0))]
fn compute_mfcc(
    py: Python<'_>,
    samples: Vec<f32>,
    sample_rate: u32,
    use_energy: bool,
    dither: f32,
    high_resolution: bool,
    seed: u32,
) -> PyResult<Vec<Vec<f32>>> {
    _MfccExtractor::new(use_energy, dither, high_resolution, seed, sample_rate)?
        .compute(py, samples)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<_MfccExtractor>()?;
    module.add_function(wrap_pyfunction!(compute_mfcc, module)?)
}
