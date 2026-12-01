//! Standalone diagonal UBM training from Kaldi's gmmbin/gmm-global-* and
//! gmm-gselect. Copyright 2009–2011 Microsoft Corporation, 2012–2014
//! Johns Hopkins University (Daniel Povey). Apache-2.0.
mod stats_io;

use super::{put_float, put_size, BinaryModel, DiagGmm, DiagGmmStats};
use crate::feature_archive::codec::decode;
use crate::kaldi_random::Random;
use nalgebra::{DMatrix, DMatrixView};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::HashSet;

fn invalid(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

#[pyfunction]
fn _read_global_gmm(bytes: &[u8]) -> PyResult<DiagGmm> {
    if let Some(data) = bytes.strip_prefix(b"\0B") {
        let mut r = BinaryModel(data);
        let model = r.mixture()?;
        if !r.0.is_empty() {
            return Err(invalid("trailing data in diagonal UBM"));
        }
        Ok(model)
    } else {
        DiagGmm::from_text(std::str::from_utf8(bytes).map_err(invalid)?)
    }
}

#[pyfunction]
fn _write_global_gmm(model: &DiagGmm, binary: bool) -> PyResult<Vec<u8>> {
    if !binary {
        return model.to_text().map(String::into_bytes);
    }
    let mut out = b"\0B<DiagGMM> <WEIGHTS> FV ".to_vec();
    put_size(&mut out, model.num_gaussians())?;
    for c in &model.components {
        put_float(&mut out, c.weight)?;
    }
    for (tag, linear) in [
        (b"<MEANS_INVVARS> FM ".as_slice(), true),
        (b"<INV_VARS> FM ", false),
    ] {
        out.extend(tag);
        put_size(&mut out, model.num_gaussians())?;
        put_size(&mut out, model.dim())?;
        for c in &model.components {
            for (&m, &v) in c.mean.iter().zip(&c.variance) {
                put_float(&mut out, (if linear { m } else { 1. }) / v)?;
            }
        }
    }
    out.extend(b"</DiagGMM> ");
    Ok(out)
}

// Mini-batches keep the posterior matrix bounded while expressing scoring
// and both moment updates as dense matrix multiplications.
struct Parameters {
    linear: DMatrix<f32>,
    precision: DMatrix<f32>,
    constants: Vec<f32>,
}

impl Parameters {
    fn new(gmm: &DiagGmm) -> Self {
        let k = gmm.num_gaussians();
        let dim = gmm.dim();
        let linear = DMatrix::from_fn(k, dim, |i, d| {
            (gmm.components[i].mean[d] / gmm.components[i].variance[d]) as f32
        });
        let precision =
            DMatrix::from_fn(k, dim, |i, d| (1. / gmm.components[i].variance[d]) as f32);
        let constants = gmm
            .components
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let offset = (-0.5 * std::f64::consts::TAU.ln() * dim as f64) as f32;
                (0..dim).fold((c.weight as f32).ln() + offset, |acc, d| {
                    let h = f64::from(linear[(i, d)]);
                    let p = precision[(i, d)];
                    (f64::from(acc) + 0.5 * f64::from(p.ln()) - 0.5 * h * h / f64::from(p)) as f32
                })
            })
            .collect();
        Self {
            linear,
            precision,
            constants,
        }
    }

    fn batch_stats(&self, frames: &[f32]) -> PyResult<DiagGmmStats> {
        let (k, dim) = self.linear.shape();
        let mut stats = DiagGmmStats::zeros(k, dim);
        let mut first = DMatrix::<f64>::zeros(k, dim);
        let mut second = DMatrix::<f64>::zeros(k, dim);
        for data in frames.chunks(256 * dim) {
            let n = data.len() / dim;
            let x = DMatrixView::from_slice(data, dim, n);
            let mut probs = &self.linear * x;
            probs.gemm(-0.5, &self.precision, &x.map(|v| v * v), 1.);
            for mut col in probs.column_iter_mut() {
                for (v, c) in col.iter_mut().zip(&self.constants) {
                    *v += c;
                }
                let best = col.max();
                let mass: f64 = col
                    .iter_mut()
                    .map(|v| {
                        *v = (*v - best).exp();
                        f64::from(*v)
                    })
                    .sum();
                if !(mass > 0. && mass.is_finite()) {
                    return Err(invalid("invalid frame likelihood"));
                }
                let scale = (mass as f32).recip();
                for (v, occ) in col.iter_mut().zip(&mut stats.occupancy) {
                    *v *= scale;
                    *occ += f64::from(*v);
                }
                stats.total_log_likelihood += f64::from(best) + mass.ln();
            }
            let post = probs.cast::<f64>();
            let features = x.transpose().cast::<f64>();
            first.gemm(1., &post, &features, 1.);
            second.gemm(1., &post, &features.map(|v| v * v), 1.);
        }
        for i in 0..k {
            for d in 0..dim {
                stats.first_moments[i][d] = first[(i, d)];
                stats.second_moments[i][d] = second[(i, d)];
            }
        }
        stats.checked()
    }
}

pub(super) fn split(
    model: &DiagGmm,
    target: usize,
    factor: f32,
    rng: &mut Random,
) -> PyResult<DiagGmm> {
    model.split_means(target, |mean, variance| {
        let p = variance.recip() as f32;
        let h = (mean * f64::from(p)) as f32;
        let noise = rng.gaussian() * p.sqrt();
        (
            f64::from((-factor).mul_add(noise, h)) / f64::from(p),
            f64::from(factor.mul_add(noise, h)) / f64::from(p),
        )
    })
}

#[pyclass]
struct _UbmFrameSample {
    limit: usize,
    rng: Random,
    seen: usize,
    dim: usize,
    values: Vec<f32>,
}

#[pymethods]
impl _UbmFrameSample {
    #[new]
    fn new(limit: usize, seed: u32) -> PyResult<Self> {
        if limit == 0 {
            return Err(invalid("num-frames must be positive"));
        }
        Ok(Self {
            limit,
            rng: Random(seed),
            seen: 0,
            dim: 0,
            values: vec![],
        })
    }
    fn add(&mut self, object: &[u8]) -> PyResult<()> {
        let m = decode(object).map_err(invalid)?;
        if m.rows == 0 {
            return Ok(());
        }
        if self.dim != 0 && self.dim != m.cols {
            return Err(invalid("inconsistent feature dimension"));
        }
        self.dim = m.cols;
        for row in m.data.chunks_exact(self.dim) {
            if row.iter().any(|x| !(*x as f32).is_finite()) {
                return Err(invalid("non-finite feature"));
            }
            self.seen += 1;
            if self.seen <= self.limit {
                self.values.extend(row.iter().map(|v| *v as f32));
            } else if (self.rng.next() as f32)
                < (2147483648.0_f32 * (self.limit as f32 / self.seen as f32))
            {
                let index = if self.limit == 1 {
                    0
                } else {
                    self.rng.next() % self.limit
                };
                for (out, v) in self.values[index * self.dim..].iter_mut().zip(row) {
                    *out = *v as f32;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn train(
        &mut self,
        py: Python<'_>,
        target: usize,
        initial: usize,
        iterations: usize,
        threads: usize,
        min_var: f64,
        min_weight: f64,
        min_occ: f64,
        remove: bool,
    ) -> PyResult<DiagGmm> {
        let n = self.seen.min(self.limit);
        let dim = self.dim;
        let initial = if initial == 0 || initial > target {
            target
        } else {
            initial
        };
        if target == 0 || n / 10 < initial || iterations < 2 || threads == 0 {
            return Err(invalid("UBM requires positive Gaussian and thread counts, at least 2 iterations and 10 frames per initial Gaussian"));
        }
        py.detach(|| {
            let mut mu = vec![0.; dim];
            let mut variance = vec![0.; dim];
            let inv = 1. / n as f64;
            for row in self.values.chunks_exact(dim) {
                for (d, &x) in row.iter().enumerate() {
                    let x = f64::from(x);
                    mu[d] += x * inv;
                    variance[d] += x * x * inv;
                }
            }
            for (v, m) in variance.iter_mut().zip(mu) {
                *v -= m * m;
            }
            let mut used = HashSet::new();
            let mut means = vec![];
            while means.len() < initial {
                let i = self.rng.next() % n;
                if used.insert(i) {
                    means.push(
                        self.values[i * dim..(i + 1) * dim]
                            .iter()
                            .copied()
                            .map(f64::from)
                            .collect(),
                    );
                }
            }
            let mut gmm = DiagGmm::new(
                vec![1. / initial as f64; initial],
                means,
                vec![variance; initial],
            )?;
            let inc = (target - initial) / (iterations / 2);
            let mut current = initial;
            let workers = threads
                .min(std::thread::available_parallelism().map_or(1, |n| n.get()))
                .min(n);
            for _ in 0..iterations {
                let params = Parameters::new(&gmm);
                let mut stats = DiagGmmStats::zeros(gmm.num_gaussians(), dim);
                std::thread::scope(|scope| -> PyResult<()> {
                    let jobs: Vec<_> = self
                        .values
                        .chunks(n.div_ceil(workers) * dim)
                        .map(|rows| scope.spawn(|| params.batch_stats(rows)))
                        .collect();
                    for job in jobs {
                        stats = stats
                            .merge(&job.join().map_err(|_| invalid("UBM worker panicked"))??)?;
                    }
                    Ok(())
                })?;
                gmm = gmm.estimate(&stats, min_var, min_weight, min_occ, remove)?;
                let next = target.min(current + inc);
                if next > gmm.num_gaussians() {
                    gmm = split(&gmm, next, 0.1, &mut self.rng)?;
                    current = next;
                }
            }
            Ok(gmm)
        })
    }
}

fn choices<'a>(
    selected: Option<&'a [Vec<usize>]>,
    t: usize,
    all: &'a [usize],
) -> PyResult<&'a [usize]> {
    let ids = selected.map_or(all, |s| &s[t]);
    if ids.is_empty() || ids.iter().any(|&i| i >= all.len()) {
        return Err(invalid("invalid Gaussian selection"));
    }
    Ok(ids)
}

#[pyfunction]
#[pyo3(signature = (model, features, n, preselect=None))]
fn _gaussian_selection(
    model: &DiagGmm,
    features: &[u8],
    n: usize,
    preselect: Option<Vec<Vec<usize>>>,
) -> PyResult<(Vec<Vec<usize>>, f64)> {
    let m = decode(features).map_err(invalid)?;
    if n == 0 || m.cols != model.dim() || preselect.as_ref().is_some_and(|s| s.len() != m.rows) {
        return Err(invalid("invalid feature/selection shape"));
    }
    let all: Vec<_> = (0..model.num_gaussians()).collect();
    let mut result = vec![];
    let mut total = 0.;
    for (t, frame) in m.data.chunks_exact(m.cols).enumerate() {
        let ids = choices(preselect.as_deref(), t, &all)?;
        let mut scores: Vec<_> = ids
            .iter()
            .map(|&i| (model.components[i].log_likelihood(frame) as f32, i))
            .collect();
        let order = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1));
        if n < scores.len() {
            scores.select_nth_unstable_by(n, order);
            scores.truncate(n);
        }
        scores.sort_unstable_by(order);
        let best = scores[0].0;
        total += f64::from(best)
            + scores
                .iter()
                .map(|(s, _)| f64::from((*s - best).exp()))
                .sum::<f64>()
                .ln();
        result.push(scores.into_iter().map(|(_, i)| i).collect());
    }
    Ok((result, total))
}

#[pyclass]
struct _GlobalGmmStats {
    stats: DiagGmmStats,
}

#[pymethods]
impl _GlobalGmmStats {
    #[new]
    fn new(gmm: &DiagGmm) -> Self {
        Self {
            stats: DiagGmmStats::zeros(gmm.num_gaussians(), gmm.dim()),
        }
    }

    #[pyo3(signature = (model, features, selected=None, weights=None))]
    fn accumulate(
        &mut self,
        model: &DiagGmm,
        features: &[u8],
        selected: Option<Vec<Vec<usize>>>,
        weights: Option<Vec<f32>>,
    ) -> PyResult<bool> {
        let m = decode(features).map_err(invalid)?;
        if selected.as_ref().is_some_and(|s| s.len() != m.rows)
            || weights.as_ref().is_some_and(|w| w.len() != m.rows)
        {
            return Ok(false);
        }
        if m.rows == 0 {
            return Ok(true);
        }
        if m.cols != model.dim() || self.stats.shape() != (model.num_gaussians(), model.dim()) {
            return Err(invalid("invalid feature or UBM shape"));
        }
        let all: Vec<_> = (0..model.num_gaussians()).collect();
        for (t, row) in m.data.chunks_exact(m.cols).enumerate() {
            let weight = weights.as_ref().map_or(1., |w| w[t]);
            if weight == 0. {
                continue;
            }
            let ids = choices(selected.as_deref(), t, &all)?;
            let mut scores: Vec<_> = ids
                .iter()
                .map(|&i| model.components[i].log_likelihood(row) as f32)
                .collect();
            let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mass: f64 = scores
                .iter_mut()
                .map(|s| {
                    *s = (*s - best).exp();
                    f64::from(*s)
                })
                .sum();
            if !mass.is_finite() || mass == 0. {
                return Err(invalid("non-finite Gaussian likelihood"));
            }
            let scale = (mass as f32).recip();
            for (&i, score) in ids.iter().zip(scores) {
                let gamma = f64::from(score * scale * weight);
                self.stats.occupancy[i] += gamma;
                for (d, &x) in row.iter().enumerate() {
                    self.stats.first_moments[i][d] += gamma * x;
                    self.stats.second_moments[i][d] += gamma * x * x;
                }
            }
        }
        Ok(true)
    }
    #[staticmethod]
    fn read(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            stats: stats_io::read(data)?,
        })
    }
    fn bytes(&self, binary: bool) -> PyResult<Vec<u8>> {
        stats_io::write(&self.stats, binary)
    }
    fn merge(&mut self, other: &Self) -> PyResult<()> {
        self.stats = self.stats.merge(&other.stats)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn estimate(
        &self,
        gmm: &DiagGmm,
        min_var: f64,
        min_weight: f64,
        min_occ: f64,
        remove: bool,
        mix_up: usize,
        factor: f32,
    ) -> PyResult<DiagGmm> {
        let model = gmm.estimate(&self.stats, min_var, min_weight, min_occ, remove)?;
        if mix_up == 0 {
            Ok(model)
        } else {
            split(&model, mix_up, factor, &mut Random(1))
        }
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<_UbmFrameSample>()?;
    module.add_class::<_GlobalGmmStats>()?;
    module.add_function(wrap_pyfunction!(_read_global_gmm, module)?)?;
    module.add_function(wrap_pyfunction!(_write_global_gmm, module)?)?;
    module.add_function(wrap_pyfunction!(_gaussian_selection, module)?)
}
