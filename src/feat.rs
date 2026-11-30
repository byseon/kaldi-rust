use kaldi_fbank::{
    inner_product, process_window, FbankComputer, FbankOptions, FeatureWindowFunction, KaldiRand,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::f64::consts::PI;

fn mfcc(
    samples: &[f32],
    dither: f32,
    use_energy: bool,
    high_resolution: bool,
    seed: u32,
) -> Vec<Vec<f32>> {
    let mut opts = FbankOptions::default();
    opts.frame_opts.dither = dither;
    let num_ceps = if high_resolution { 40 } else { 13 };
    if high_resolution {
        opts.mel_opts.num_bins = 40;
        opts.mel_opts.high_freq = -400.0;
    }
    let num_bins = opts.mel_opts.num_bins as usize;
    let mut frame_opts = opts.frame_opts.clone();
    let frame_len = frame_opts.window_size() as usize;
    let frame_shift = frame_opts.window_shift() as usize;
    let window_function = FeatureWindowFunction::from_frame_opts(&frame_opts);
    let mut frame = vec![0.0; frame_opts.padded_window_size() as usize];
    let mut fbank = FbankComputer::new(opts);
    let mut log_mel = vec![0.0; num_bins];

    // Kaldi's orthonormal DCT-II and sinusoidal lifter (cepstral-lifter=22).
    let mut dct = Vec::with_capacity(num_ceps);
    let mut lifter = Vec::with_capacity(num_ceps);
    for c in 0..num_ceps {
        let scale = ((if c == 0 { 1.0 } else { 2.0 }) / num_bins as f64).sqrt();
        let row: Vec<f32> = (0..num_bins)
            .map(|b| (scale * (PI * c as f64 * (b as f64 + 0.5) / num_bins as f64).cos()) as f32)
            .collect();
        dct.push(row);
        lifter.push((1.0 + 11.0 * (PI * c as f64 / 22.0).sin()) as f32);
    }

    let mut seeds = KaldiRand::new(seed);
    samples
        .windows(frame_len)
        .step_by(frame_shift)
        .map(|wave| {
            frame[..frame_len].copy_from_slice(wave);
            frame[frame_len..].fill(0.0);
            // A fresh noise realization for each overlapping frame.
            frame_opts.dither_seed = seeds.rand();
            let mut raw_energy = 0.0;
            process_window(
                &frame_opts,
                &window_function,
                &mut frame,
                use_energy.then_some(&mut raw_energy),
            );
            fbank.compute(raw_energy, 1.0, &mut frame, &mut log_mel);
            let mut cepstra: Vec<f32> = dct
                .iter()
                .zip(&lifter)
                .map(|(row, weight)| inner_product(row, &log_mel) * weight)
                .collect();
            if use_energy {
                cepstra[0] = raw_energy;
            }
            cepstra
        })
        .collect()
}

/// Compute MFCCs for 16 kHz mono audio with the mini LibriSpeech s5 settings.
///
/// Pass samples in signed 16-bit PCM amplitude units. Multiply normalized
/// floating-point audio by 32768 first. Each complete 25 ms frame produces 13
/// coefficients every 10 ms. The high_resolution preset produces 40 coefficients
/// and sets the upper mel cutoff to 7600 Hz. use_energy replaces C0 with raw
/// log energy. Dither is Gaussian noise in PCM units with a repeatable seed.
/// Set dither=0 for deterministic comparisons with other implementations.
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
    if sample_rate != 16000 {
        return Err(PyValueError::new_err("expected 16000 Hz mono audio"));
    }
    if !dither.is_finite() || dither < 0.0 {
        return Err(PyValueError::new_err(
            "dither must be finite and nonnegative",
        ));
    }
    py.detach(|| {
        if samples.iter().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("samples must be finite"));
        }
        Ok(mfcc(&samples, dither, use_energy, high_resolution, seed))
    })
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(compute_mfcc, module)?)
}
