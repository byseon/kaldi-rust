//! Offline Kaldi pitch extraction and post-processing, adapted from
//! feat/pitch-functions.cc and feat/resample.cc under Apache-2.0.
//! Copyright 2013 Pegah Ghahremani; 2014 IMSL, PKU-HKUST (Wei Shi),
//! Yanqing Sun, Junjie Wang, Daniel Povey, Korbinian Riedhammer and Xin Lei.
mod process;
mod resample;
use crate::feat::cepstrum::dot;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use resample::{Downsample, LagKernel};

#[derive(FromPyObject)]
struct Options {
    sample_frequency: f32,
    resample_frequency: f32,
    frame_length: f32,
    frame_shift: f32,
    preemphasis_coefficient: f32,
    min_f0: f32,
    max_f0: f32,
    soft_min_f0: f32,
    penalty_factor: f32,
    lowpass_cutoff: f32,
    delta_pitch: f32,
    nccf_ballast: f32,
    lowpass_filter_width: i32,
    upsample_filter_width: i32,
    snip_edges: bool,
    recompute_frame: usize,
}

#[pyclass]
struct _PitchExtractor {
    opts: Options,
    resample: Downsample,
    lags: Vec<f32>,
    kernels: Vec<LagKernel>,
    first_lag: usize,
    last_lag: usize,
    window: usize,
    shift: usize,
    movement: f32,
}

// Kaldi first walks to a local minimum, then alternates backward and
// forward passes to tighten the monotone predecessor bounds. Its strict
// comparisons select specific backpointers when float costs tie.
fn predecessors(prev: &[f32], penalty: f32, next: &mut [f32], back: &mut [u32]) {
    let n = prev.len();
    let cost = |i: usize, j: usize| {
        let diff = i.abs_diff(j) as f32;
        (diff * diff).mul_add(penalty, prev[j])
    };
    let mut bounds = vec![(0, n - 1); n];
    let mut last = 0;
    for i in 0..n {
        let mut best = last;
        let mut low = cost(i, best);
        for j in last + 1..n {
            let c = cost(i, j);
            if c >= low {
                break;
            }
            low = c;
            best = j;
        }
        next[i] = low;
        back[i] = best as u32;
        bounds[i].0 = best;
        last = best;
    }
    for pass in 0..n {
        let reverse = pass % 2 == 0;
        last = if reverse { n - 1 } else { 0 };
        let mut changed = false;
        for k in 0..n {
            let i = if reverse { n - 1 - k } else { k };
            let initial = back[i] as usize;
            let (lo, hi) = bounds[i];
            let (lo, hi) = if reverse {
                (lo, hi.min(last))
            } else {
                (lo.max(last), hi)
            };
            if lo == hi {
                last = lo;
                continue;
            }
            if (reverse && initial == hi) || (!reverse && initial == lo) {
                last = initial;
                continue;
            }
            let mut best = initial;
            let mut low = next[i];
            let count = hi.saturating_sub(lo + 1);
            for offset in 0..count {
                let j = if reverse { hi - offset } else { lo + offset };
                let c = cost(i, j);
                if c < low {
                    low = c;
                    best = j;
                } else if (reverse && best > j) || (!reverse && best < j) {
                    break;
                }
            }
            if reverse {
                bounds[i].1 = best;
            } else {
                bounds[i].0 = best;
            }
            if best != initial {
                next[i] = low;
                back[i] = best as u32;
                changed = true;
            }
            last = best;
        }
        if !changed {
            break;
        }
    }
}

fn energy(wave: &[f32]) -> (f64, f64) {
    (
        f64::from(dot(wave, wave)),
        f64::from(wave.iter().copied().sum::<f32>()),
    )
}

fn variance((squares, sum): (f64, f64), count: usize) -> f64 {
    if count == 0 {
        return 0.0;
    }
    squares / count as f64 - (sum / count as f64).powi(2)
}

#[pymethods]
impl _PitchExtractor {
    #[new]
    fn new(opts: Options) -> PyResult<Self> {
        let freq = opts.resample_frequency;
        if ![
            opts.sample_frequency,
            freq,
            opts.min_f0,
            opts.max_f0,
            opts.lowpass_cutoff,
            opts.delta_pitch,
            opts.frame_length,
            opts.frame_shift,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.0)
            || opts.min_f0 > opts.max_f0
            || opts.soft_min_f0 < 0.0
            || opts.soft_min_f0 > opts.min_f0
            || opts.lowpass_filter_width < 1
            || opts.upsample_filter_width < 1
            || opts.lowpass_cutoff * 2.0 > freq.min(opts.sample_frequency)
            || opts.nccf_ballast < 0.0
            || opts.penalty_factor < 0.0
            || opts.sample_frequency.fract() != 0.0
            || freq.fract() != 0.0
        {
            return Err(PyValueError::new_err(
                "invalid pitch extraction configuration",
            ));
        }
        let half = f64::from(opts.upsample_filter_width) / (2.0 * f64::from(freq));
        let first = (f64::from(freq) * (1.0 / f64::from(opts.max_f0) - half)).ceil();
        let last = (f64::from(freq) * (1.0 / f64::from(opts.min_f0) + half)).floor();
        let window = ((freq * opts.frame_length) as f64 / 1000.0) as usize;
        let shift = ((freq * opts.frame_shift) as f64 / 1000.0) as usize;
        if first < 0.0 || last < first || window == 0 || shift == 0 {
            return Err(PyValueError::new_err(
                "pitch lag or frame range is empty or negative",
            ));
        }
        let (first_lag, last_lag) = (first as usize, last as usize);
        let mut lags = Vec::new();
        let mut lag = opts.max_f0.recip();
        while lag <= opts.min_f0.recip() {
            lags.push(lag);
            let next = (f64::from(lag) * (1.0 + f64::from(opts.delta_pitch))) as f32;
            if next <= lag {
                return Err(PyValueError::new_err("delta-pitch is below lag resolution"));
            }
            lag = next;
        }
        let kernels = lags
            .iter()
            .map(|&lag| {
                LagKernel::new(
                    lag,
                    freq,
                    first_lag,
                    last_lag - first_lag + 1,
                    opts.upsample_filter_width,
                )
            })
            .collect();
        let resample = Downsample::new(
            opts.sample_frequency as usize,
            freq as usize,
            opts.lowpass_cutoff,
            opts.lowpass_filter_width,
        );
        let movement = f64::from(opts.delta_pitch).ln_1p().powi(2) as f32 * opts.penalty_factor;
        Ok(Self {
            opts,
            resample,
            lags,
            kernels,
            first_lag,
            last_lag,
            window,
            shift,
            movement,
        })
    }

    fn compute(&self, py: Python<'_>, samples: Vec<f32>) -> Vec<[f32; 2]> {
        py.detach(|| self.extract(&samples))
    }
}

impl _PitchExtractor {
    fn num_frames(&self, samples: usize, final_chunk: bool) -> usize {
        let length = self.window + if final_chunk { 0 } else { self.last_lag };
        if samples < length {
            return 0;
        }
        if self.opts.snip_edges {
            (samples - length) / self.shift + 1
        } else {
            let available = if final_chunk {
                samples
            } else {
                samples - length / 2
            };
            (available as f32 / self.shift as f32 + 0.5) as usize
        }
    }

    fn extract(&self, samples: &[f32]) -> Vec<[f32; 2]> {
        let (wave, nonfinal) = self.resample.apply(samples);
        let frames = self.num_frames(wave.len(), true);
        if frames == 0 {
            return vec![];
        }
        let early_frames = self.num_frames(nonfinal, false);
        let before = energy(&wave[..nonfinal]);
        let tail = energy(&wave[nonfinal..]);
        let early_var = variance(before, nonfinal);
        let full_var = variance((before.0 + tail.0, before.1 + tail.1), wave.len());
        let recalc = early_frames < self.opts.recompute_frame
            && (early_var as f32 - full_var as f32).abs()
                > 0.01 * (early_var.abs() + full_var.abs()) as f32;
        let ballast = |variance: f64| {
            ((variance * self.window as f64).powi(2) * f64::from(self.opts.nccf_ballast)) as f32
        };
        let states = self.lags.len();
        let full_window = self.window + self.last_lag;
        let mut costs = vec![0.0; states];
        let mut next = vec![0.0; states];
        let mut path = Vec::with_capacity(frames);
        let mut frame = vec![0.0; full_window];
        let mut pitch = vec![0.0; self.last_lag - self.first_lag + 1];
        let mut pov = pitch.clone();
        for t in 0..frames {
            let start = if self.opts.snip_edges {
                (t * self.shift) as isize
            } else {
                (t * self.shift + self.shift / 2) as isize - (full_window / 2) as isize
            };
            frame.fill(0.0);
            let source = start.max(0) as usize;
            let pad = (-start).max(0) as usize;
            let len = (full_window - pad).min(wave.len() - source);
            let slice = &mut frame[pad..pad + len];
            slice.copy_from_slice(&wave[source..source + len]);
            if self.opts.preemphasis_coefficient != 0.0 && len != 0 {
                let a = self.opts.preemphasis_coefficient;
                for i in (1..len).rev() {
                    slice[i] = (-a).mul_add(slice[i - 1], slice[i]);
                }
                slice[0] *= 1.0 - a;
            }
            let mean = frame[..self.window].iter().sum::<f32>() / self.window as f32;
            for x in &mut frame {
                *x -= mean;
            }
            let head = &frame[..self.window];
            let e1 = dot(head, head);
            let var = if t < early_frames {
                early_var
            } else {
                full_var
            };
            let bal = ballast(var);
            let mut norm_sum = 0.0;
            for (i, lag) in (self.first_lag..=self.last_lag).enumerate() {
                let other = &frame[lag..lag + self.window];
                let e2 = dot(other, other);
                let cross = dot(head, other);
                let norm = e1 * e2;
                norm_sum += norm;
                let raw_denom = norm.sqrt();
                let denom = (norm + bal).sqrt();
                pitch[i] = if denom == 0.0 { 0.0 } else { cross / denom };
                pov[i] = if raw_denom == 0.0 {
                    0.0
                } else {
                    cross / raw_denom
                };
            }
            let correction = if recalc && t < early_frames && t < self.opts.recompute_frame {
                let mean_norm = norm_sum / pitch.len() as f32;
                let old = (var as f32 * self.window as f32).powi(2) * self.opts.nccf_ballast;
                let new = (full_var as f32 * self.window as f32).powi(2) * self.opts.nccf_ballast;
                if mean_norm + new == 0.0 {
                    1.0
                } else {
                    ((mean_norm + old) / (mean_norm + new)).sqrt()
                }
            } else {
                1.0
            };
            let mut back = vec![0; states];
            predecessors(&costs, self.movement, &mut next, &mut back);
            let mut voicing = Vec::with_capacity(states);
            for (i, kernel) in self.kernels.iter().enumerate() {
                let corr = kernel.apply(&pitch) * correction;
                voicing.push(kernel.apply(&pov));
                next[i] += (self.lags[i] * corr).mul_add(self.opts.soft_min_f0, 1.0 - corr);
            }
            let min = next.iter().copied().fold(f32::INFINITY, f32::min);
            for x in &mut next {
                *x -= min;
            }
            std::mem::swap(&mut costs, &mut next);
            path.push((back, voicing));
        }
        let mut state = costs.iter().position(|&v| v == 0.0).unwrap_or(0);
        let mut out = vec![[0.0; 2]; frames];
        for (row, (back, voicing)) in out.iter_mut().rev().zip(path.iter().rev()) {
            *row = [voicing[state], self.lags[state].recip()];
            state = back[state] as usize;
        }
        out
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<_PitchExtractor>()?;
    m.add_class::<process::_PitchProcessor>()
}
