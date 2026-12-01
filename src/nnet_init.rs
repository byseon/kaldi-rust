//! Initialization and Kaldi serialization of the feed-forward components in mini LibriSpeech chain2.
//! Adapted from Kaldi nnet3/nnet-simple-component.cc. See licenses/Kaldi-COPYING.txt.
use crate::kaldi_random::Random;
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use std::{collections::HashMap, fmt::Display, path::Path, str::FromStr};

struct Writer {
    data: Vec<u8>,
    binary: bool,
}
impl Writer {
    fn text(&mut self, s: &str) {
        self.data.extend_from_slice(s.as_bytes());
    }
    fn token(&mut self, s: &str) {
        self.text(s);
        self.data.push(b' ');
    }
    fn int(&mut self, v: i32) {
        if self.binary {
            self.data.push(4);
            self.data.extend(v.to_le_bytes());
        } else {
            self.token(&v.to_string());
        }
    }
    fn scalar(&mut self, v: f32) {
        if self.binary {
            self.data.push(4);
            self.data.extend(v.to_le_bytes());
        } else {
            self.token(&v.to_string());
        }
    }
    fn zero_count(&mut self, name: &str) {
        self.token(name);
        if self.binary {
            self.data.push(8);
            self.data.extend(0f64.to_le_bytes());
        } else {
            self.token("0");
        }
    }
    fn flag(&mut self, b: bool) {
        self.text(if b { "T" } else { "F" });
        if !self.binary {
            self.text(" ");
        }
    }
    fn array(&mut self, cols: usize, data: &[f32], matrix: bool) {
        if self.binary {
            self.token(if matrix { "FM" } else { "FV" });
            if matrix {
                self.int((data.len() / cols) as i32);
            }
            self.int(cols as i32);
            for v in data {
                self.data.extend(v.to_le_bytes());
            }
        } else {
            self.text("[ ");
            if cols != 0 {
                for row in data.chunks(cols) {
                    for v in row {
                        self.token(&v.to_string());
                    }
                    if matrix {
                        self.text("\n");
                    }
                }
            }
            self.text("] ");
        }
    }
}

fn number<T: FromStr>(opts: &mut HashMap<String, String>, key: &str, fallback: T) -> PyResult<T>
where
    T::Err: Display,
{
    opts.remove(key)
        .map_or(Ok(fallback), |s| s.parse().map_err(invalid))
}
fn dimension(opts: &mut HashMap<String, String>, key: &str) -> PyResult<usize> {
    let d = number(opts, key, 0i32)?;
    if d <= 0 {
        return Err(invalid(format!("expected positive {key}")));
    }
    Ok(d as usize)
}
fn gaussian(
    rows: usize,
    cols: usize,
    sigma: f32,
    mean: f32,
    seed: &mut Random,
) -> PyResult<Vec<f32>> {
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| invalid("parameter count overflow"))?;
    if sigma < 0. || !sigma.is_finite() || !mean.is_finite() {
        return Err(invalid("invalid Gaussian parameters"));
    }
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(invalid)?;
    let mut rng = Random((seed.next() as u32).wrapping_add(27437));
    for _ in 0..rows {
        for _ in 0..cols / 2 {
            let radius = (-2. * rng.uniform().ln()).sqrt();
            let angle = (std::f64::consts::TAU * f64::from(rng.uniform())) as f32;
            values.push(radius * angle.cos() * sigma + mean);
            values.push(radius * angle.sin() * sigma + mean);
        }
        if cols % 2 == 1 {
            values.push(rng.gaussian() * sigma + mean);
        }
    }
    Ok(values)
}

fn affine(
    kind: &str,
    opts: &mut HashMap<String, String>,
    rng: &mut Random,
    out: &mut Writer,
) -> PyResult<()> {
    let fixed = kind == "FixedAffineComponent";
    let (rows, cols, params, bias) = if let Some(path) = opts.remove("matrix") {
        let mat = crate::matrix::read(Path::new(&path))?;
        let rows = mat.len();
        let cols = mat
            .first()
            .and_then(|r| r.len().checked_sub(1))
            .filter(|n| *n > 0)
            .ok_or_else(|| invalid("empty affine matrix"))?;
        if number(opts, "input-dim", cols)? != cols || number(opts, "output-dim", rows)? != rows {
            return Err(invalid("affine matrix dimensions differ from config"));
        }
        let params = mat
            .iter()
            .flat_map(|r| r[..cols].iter().map(|v| *v as f32))
            .collect();
        let bias = mat.iter().map(|r| r[cols] as f32).collect();
        (rows, cols, params, bias)
    } else {
        let cols = dimension(opts, "input-dim")?;
        let rows = dimension(opts, "output-dim")?;
        if fixed {
            let data = gaussian(rows, cols + 1, 1., 0., rng)?;
            (
                rows,
                cols,
                data.chunks_exact(cols + 1)
                    .flat_map(|r| r[..cols].iter().copied())
                    .collect(),
                data.chunks_exact(cols + 1).map(|r| r[cols]).collect(),
            )
        } else {
            let sigma = number(opts, "param-stddev", 1. / (cols as f32).sqrt())?;
            let bs = number(opts, "bias-stddev", 1.)?;
            let bm = number(opts, "bias-mean", 0.)?;
            (
                rows,
                cols,
                gaussian(rows, cols, sigma, 0., rng)?,
                gaussian(1, rows, bs, bm, rng)?,
            )
        }
    };
    if !fixed {
        for (key, tag, default) in [
            ("learning-rate-factor", "<LearningRateFactor>", 1.),
            ("max-change", "<MaxChange>", 0.),
            ("l2-regularize", "<L2Regularize>", 0.),
            ("learning-rate", "<LearningRate>", 0.001),
        ] {
            let value = number(opts, key, default)?;
            if !f32::is_finite(value) || value < 0. {
                return Err(invalid(format!("invalid {key}")));
            }
            if value != default || key == "learning-rate" {
                out.token(tag);
                out.scalar(value);
            }
        }
    }
    out.token("<LinearParams>");
    out.array(cols, &params, true);
    out.token("<BiasParams>");
    out.array(rows, &bias, false);
    if kind == "NaturalGradientAffineComponent" {
        for (key, tag, default) in [
            ("rank-in", "<RankIn>", (cols.div_ceil(2)).min(20) as i32),
            ("rank-out", "<RankOut>", (rows.div_ceil(2)).min(80) as i32),
        ] {
            let v = number(opts, key, default)?;
            out.token(tag);
            out.int(if v < 0 { default } else { v });
        }
        let orth = number(opts, "orthonormal-constraint", 0.)?;
        if orth != 0. {
            out.token("<OrthonormalConstraint>");
            out.scalar(orth);
        }
        out.token("<UpdatePeriod>");
        out.int(number(opts, "update-period", 4)?);
        for (key, tag, default) in [
            ("num-samples-history", "<NumSamplesHistory>", 2000.),
            ("alpha", "<Alpha>", 4.),
        ] {
            out.token(tag);
            out.scalar(number(opts, key, default)?);
        }
    }
    Ok(())
}

#[pyfunction]
pub(crate) fn init_nnet_component<'py>(
    py: Python<'py>,
    kind: &str,
    mut opts: HashMap<String, String>,
    seed: u32,
    binary: bool,
) -> PyResult<(Bound<'py, PyBytes>, u32)> {
    let mut out = Writer {
        data: Vec::new(),
        binary,
    };
    let mut rng = Random(seed);
    out.token(&format!("<{kind}>"));
    match kind {
        "AffineComponent" | "NaturalGradientAffineComponent" | "FixedAffineComponent" => {
            affine(kind, &mut opts, &mut rng, &mut out)?
        }
        "NormalizeComponent" | "RectifiedLinearComponent" | "LogSoftmaxComponent" => {
            let dim = dimension(&mut opts, "dim")?;
            let block = number(&mut opts, "block-dim", dim)?;
            if block == 0 || !dim.is_multiple_of(block) {
                return Err(invalid("invalid block-dim"));
            }
            let norm = kind == "NormalizeComponent";
            out.token(if norm { "<InputDim>" } else { "<Dim>" });
            out.int(dim as i32);
            if block != dim {
                out.token("<BlockDim>");
                out.int(block as i32);
            }
            if norm {
                out.token("<TargetRms>");
                out.scalar(number(&mut opts, "target-rms", 1.)?);
                out.token("<AddLogStddev>");
                out.flag(number(&mut opts, "add-log-stddev", false)?);
            } else {
                for name in ["<ValueAvg>", "<DerivAvg>"] {
                    out.token(name);
                    out.array(0, &[], false);
                }
                out.zero_count("<Count>");
                out.token("<OderivRms>");
                out.array(0, &[], false);
                for name in [
                    "<OderivCount>",
                    "<NumDimsSelfRepaired>",
                    "<NumDimsProcessed>",
                ] {
                    out.zero_count(name);
                }
                for (key, tag) in [
                    ("self-repair-lower-threshold", "<SelfRepairLowerThreshold>"),
                    ("self-repair-upper-threshold", "<SelfRepairUpperThreshold>"),
                    ("self-repair-scale", "<SelfRepairScale>"),
                ] {
                    if opts.contains_key(key) {
                        out.token(tag);
                        out.scalar(number(&mut opts, key, 0.)?);
                    }
                }
            }
        }
        _ => return Err(invalid(format!("unsupported nnet3 component type {kind}"))),
    }
    if !opts.is_empty() {
        return Err(invalid(format!(
            "unsupported {kind} settings: {:?}",
            opts.keys()
        )));
    }
    out.token(&format!("</{kind}>"));
    Ok((PyBytes::new(py, &out.data), rng.0))
}
