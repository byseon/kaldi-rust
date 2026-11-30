//! Final-pass pitch processing from Kaldi feat/pitch-functions.cc.
use crate::kaldi_random::Random;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[derive(FromPyObject)]
pub(super) struct ProcessOptions {
    pitch_scale: f32,
    pov_scale: f32,
    pov_offset: f32,
    delta_pitch_scale: f32,
    delta_pitch_noise_stddev: f32,
    normalization_left_context: usize,
    normalization_right_context: usize,
    delta_window: usize,
    delay: usize,
    add_pov_feature: bool,
    add_normalized_log_pitch: bool,
    add_delta_pitch: bool,
    add_raw_log_pitch: bool,
}

#[pyclass]
pub(super) struct _PitchProcessor {
    opts: ProcessOptions,
    random: Random,
}

fn pov(n: f32) -> f32 {
    let n = f64::from(n.abs().min(1.0));
    let r = (-5.2 + 5.4 * (7.5 * (n - 1.0)).exp() + 4.8 * n - 2.0 * (-10.0 * n).exp()
        + 4.2 * (20.0 * (n - 1.0)).exp()) as f32;
    (1.0 / (1.0 + (-f64::from(r)).exp())) as f32
}

#[pymethods]
impl _PitchProcessor {
    #[new]
    fn new(opts: ProcessOptions, seed: u32) -> PyResult<Self> {
        if !(opts.add_pov_feature
            || opts.add_normalized_log_pitch
            || opts.add_delta_pitch
            || opts.add_raw_log_pitch)
            || !(1..1000).contains(&opts.delta_window)
        {
            return Err(PyValueError::new_err(
                "choose at least one pitch feature and a valid delta window",
            ));
        }
        Ok(Self {
            opts,
            random: Random(seed),
        })
    }

    fn process(&mut self, py: Python<'_>, raw: Vec<[f32; 2]>) -> PyResult<Vec<Vec<f32>>> {
        if raw
            .iter()
            .any(|v| !v[0].is_finite() || !v[1].is_finite() || v[1] <= 0.0)
        {
            return Err(PyValueError::new_err("invalid input NCCF or pitch"));
        }
        py.detach(|| {
            let o = &self.opts;
            let n = raw.len();
            if n == 0 {
                return Ok(vec![]);
            }
            let pitch: Vec<_> = raw.iter().map(|v| v[1].ln()).collect();
            let mut sums = vec![(0.0f64, 0.0f64); n + 1];
            for (i, v) in raw.iter().enumerate() {
                let p = pov(v[0]);
                sums[i + 1] = (
                    sums[i].0 + f64::from(p),
                    sums[i].1 + f64::from(p * pitch[i]),
                );
            }
            let win = o.delta_window as i32;
            let inv_norm = 1.0 / (-win..=win).map(|i| (i * i) as f32).sum::<f32>();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let mut frame = Vec::new();
                if o.add_pov_feature {
                    let nccf = f64::from(raw[i][0].clamp(-1.0, 1.0));
                    let warped = ((1.0001 - nccf).powf(0.15) - 1.0) as f32;
                    frame.push(o.pov_scale.mul_add(warped, o.pov_offset));
                }
                if o.add_normalized_log_pitch {
                    let begin = sums[i.saturating_sub(o.normalization_left_context)];
                    let end = sums[i
                        .saturating_add(o.normalization_right_context)
                        .saturating_add(1)
                        .min(n)];
                    let mean = ((end.1 - begin.1) / (end.0 - begin.0)) as f32;
                    frame.push((pitch[i] - mean) * o.pitch_scale);
                }
                if o.add_delta_pitch {
                    let delta = (-win..=win).filter(|&j| j != 0).fold(0.0, |sum, j| {
                        let source = (i as i64 + i64::from(j)).clamp(0, n as i64 - 1) as usize;
                        (j as f32 * inv_norm).mul_add(pitch[source], sum)
                    });
                    let noise = self.random.gaussian() * o.delta_pitch_noise_stddev;
                    frame.push((delta + noise) * o.delta_pitch_scale);
                }
                if o.add_raw_log_pitch {
                    frame.push(pitch[i]);
                }
                out.push(frame);
            }
            if o.delay > 0 {
                let mut delayed = vec![out[0].clone(); o.delay];
                delayed.append(&mut out);
                out = delayed;
            }
            Ok(out)
        })
    }
}
