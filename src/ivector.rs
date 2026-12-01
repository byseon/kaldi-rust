//! Fixed-weight i-vector extractor used by Kaldi's online/nnet2 recipes.
//! Ported from ivector/ivector-extractor.cc, hmm/posterior.cc, and
//! online2/online-ivector-feature.cc. Copyright 2013–2014 Daniel Povey,
//! 2015 David Snyder. FullGmm conversion adapted from Kaldi gmm/full-gmm.cc,
//! copyright 2009–2011 Jan Silovsky, Saarland University (Arnab Ghoshal),
//! Microsoft Corporation, 2012 Arnab Ghoshal, and 2012–2013 Johns Hopkins
//! University (Daniel Povey). Apache-2.0. See licenses/Kaldi-COPYING.txt.
mod io;
mod online;
mod stats;

use crate::feature_archive::codec::decode;
use crate::gmm::{DecoderFrame, DiagGmm};
use crate::kaldi_random::Random;
use io::{Reader, Writer};
use nalgebra::{DMatrix, DVector};
use pyo3::{exceptions::PyValueError, prelude::*};
type Mat = DMatrix<f64>;
type VecD = DVector<f64>;
type Posterior = Vec<Vec<(usize, f32)>>;
fn bad(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}
fn empty() -> Mat {
    Mat::zeros(0, 0)
}
fn sym(m: Mat) -> Mat {
    (&m + m.transpose()) * 0.5
}

#[pyfunction]
fn _full_gmm_bytes(gmm: &DiagGmm, binary: bool) -> PyResult<Vec<u8>> {
    let mut w = Writer::new(binary);
    let weights = VecD::from_vec(gmm.weights());
    let params: Vec<_> = gmm.parameters().collect();
    let d = gmm.dim();
    let h = Mat::from_fn(params.len(), d, |i, j| params[i].0[j] / params[i].1[j]);
    let constants = VecD::from_iterator(
        params.len(),
        params.iter().enumerate().map(|(i, (mean, var))| {
            weights[i].ln()
                - 0.5
                    * (d as f64 * std::f64::consts::TAU.ln()
                        + var
                            .iter()
                            .zip(*mean)
                            .map(|(v, m)| v.ln() + m * m / v)
                            .sum::<f64>())
        }),
    );
    w.tag("<FullGMM>");
    w.tag("<GCONSTS>");
    w.vec(&constants, true)?;
    w.tag("<WEIGHTS>");
    w.vec(&weights, true)?;
    w.tag("<MEANS_INVCOVARS>");
    w.mat(&h, true)?;
    w.tag("<INV_COVARS>");
    for (_, var) in params {
        w.sym(
            &Mat::from_diagonal(&VecD::from_iterator(d, var.iter().map(|v| v.recip()))),
            true,
        )?;
    }
    w.tag("</FullGMM>");
    Ok(w.data)
}

fn top_post(scores: &[f32], n: usize, floor: f32) -> PyResult<Vec<(usize, f32)>> {
    if n == 0 || !(0. ..1.).contains(&floor) {
        return Err(bad("invalid posterior pruning options"));
    }
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let cutoff = best + floor.ln();
    let mut post: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(_, s)| floor == 0. || **s > cutoff)
        .map(|(i, s)| (i, (*s - best).exp()))
        .collect();
    let cmp = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if post.len() > n {
        post.select_nth_unstable_by(n, cmp);
        post.truncate(n);
    }
    post.sort_unstable_by(cmp);
    let mut mass = post.iter().map(|e| e.1).sum::<f32>();
    let threshold = floor * mass;
    while post.len() > 1 && post.last().unwrap().1 < threshold {
        mass -= post.pop().unwrap().1;
    }
    if !mass.is_finite() || mass <= 0. {
        return Err(bad("non-finite Gaussian posterior"));
    }
    let scale = mass.recip();
    for item in &mut post {
        item.1 *= scale;
    }
    Ok(post)
}

#[pyfunction]
fn _ubm_posteriors(model: &DiagGmm, data: &[u8], n: usize, min_post: f32) -> PyResult<Posterior> {
    let m = decode(data).map_err(bad)?;
    let mut frame = DecoderFrame::default();
    let mut scores = Vec::new();
    m.data
        .chunks(m.cols.max(1))
        .map(|row| {
            frame.set(row)?;
            model.decoder_score(&frame, &mut scores, 0.)?;
            top_post(&scores, n, min_post)
        })
        .collect()
}

#[pyclass]
struct _IvectorExtractor {
    weights: VecD,
    m: Vec<Mat>,
    inv: Vec<Mat>,
    offset: f64,
    linear: Vec<Mat>,
    quad: Vec<Mat>,
}

impl _IvectorExtractor {
    fn build(weights: VecD, m: Vec<Mat>, inv: Vec<Mat>, offset: f64) -> PyResult<Self> {
        if m.is_empty() || m.len() != weights.len() || m.len() != inv.len() || !offset.is_finite() {
            return Err(bad("invalid extractor component count or offset"));
        }
        let (d, s) = m[0].shape();
        if s == 0
            || d == 0
            || m.iter().any(|v| v.shape() != (d, s))
            || inv.iter().any(|v| v.shape() != (d, d))
            || m.iter()
                .chain(&inv)
                .flat_map(|a| a.iter())
                .any(|v| !v.is_finite())
            || weights.iter().any(|w| !w.is_finite() || *w < 0.)
        {
            return Err(bad("invalid extractor parameters"));
        }
        let linear: Vec<_> = m.iter().zip(&inv).map(|(m, p)| p * m).collect();
        let quad = m
            .iter()
            .zip(&linear)
            .map(|(m, p)| m.transpose() * p)
            .collect();
        Ok(Self {
            weights,
            m,
            inv,
            offset,
            linear,
            quad,
        })
    }
}

#[pymethods]
impl _IvectorExtractor {
    #[staticmethod]
    fn initialize(data: &[u8], dim: usize) -> PyResult<Self> {
        if dim == 0 {
            return Err(bad("ivector-dim must be positive"));
        }
        let mut r = Reader::new(data)?;
        r.expect("<FullGMM>")?;
        r.expect("<GCONSTS>")?;
        let _ = r.vec()?;
        r.expect("<WEIGHTS>")?;
        let weights = r.vec()?;
        r.expect("<MEANS_INVCOVARS>")?;
        let h = r.mat()?;
        if h.nrows() != weights.len() || h.ncols() == 0 {
            return Err(bad("invalid full GMM dimensions"));
        }
        r.expect("<INV_COVARS>")?;
        let mut m = vec![];
        let mut inv = vec![];
        let mut seed = Random(1);
        for i in 0..weights.len() {
            let p = r.sym()?;
            if p.shape() != (h.ncols(), h.ncols()) {
                return Err(bad("invalid covariance shape"));
            }
            let chol = p
                .clone()
                .cholesky()
                .ok_or_else(|| bad("UBM precision is not positive definite"))?;
            let mean = chol.solve(&h.row(i).transpose()) / 100.;
            let mut random = Random(seed.next() as u32 + 27437);
            let mut mat = Mat::zeros(h.ncols(), dim);
            for d in 0..mat.nrows() {
                for col in (0..dim).step_by(2) {
                    let radius = (-2. * random.uniform().ln()).sqrt();
                    let angle = (std::f64::consts::TAU * f64::from(random.uniform())) as f32;
                    mat[(d, col)] = f64::from(radius * angle.cos());
                    if col + 1 < dim {
                        mat[(d, col + 1)] = f64::from(radius * angle.sin());
                    }
                }
            }
            mat.set_column(0, &mean);
            m.push(mat);
            inv.push(p);
        }
        r.expect("</FullGMM>")?;
        r.finish()?;
        Self::build(weights, m, inv, 100.)
    }
    #[staticmethod]
    fn read(data: &[u8]) -> PyResult<Self> {
        let mut r = Reader::new(data)?;
        r.expect("<IvectorExtractor>")?;
        r.expect("<w>")?;
        if !r.mat()?.is_empty() {
            return Err(bad("online extraction requires fixed mixture weights"));
        }
        r.expect("<w_vec>")?;
        let weights = r.vec()?;
        r.expect("<M>")?;
        let k = r.size()?;
        if k != weights.len() {
            return Err(bad("invalid extractor mixture count"));
        }
        let m = (0..k).map(|_| r.mat()).collect::<PyResult<_>>()?;
        r.expect("<SigmaInv>")?;
        let inv = (0..k).map(|_| r.sym()).collect::<PyResult<_>>()?;
        r.expect("<IvectorOffset>")?;
        let offset = r.scalar()?;
        r.expect("</IvectorExtractor>")?;
        r.finish()?;
        Self::build(weights, m, inv, offset)
    }
    fn bytes(&self, binary: bool) -> PyResult<Vec<u8>> {
        let mut w = Writer::new(binary);
        w.tag("<IvectorExtractor>");
        w.tag("<w>");
        w.mat(&empty(), false)?;
        w.tag("<w_vec>");
        w.vec(&self.weights, false)?;
        w.tag("<M>");
        w.size(self.m.len())?;
        for m in &self.m {
            w.mat(m, false)?;
        }
        w.tag("<SigmaInv>");
        for p in &self.inv {
            w.sym(p, false)?;
        }
        w.tag("<IvectorOffset>");
        w.scalar(self.offset);
        w.tag("</IvectorExtractor>");
        Ok(w.data)
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_full_gmm_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(_ubm_posteriors, module)?)?;
    module.add_class::<_IvectorExtractor>()?;
    module.add_class::<stats::_IvectorStats>()?;
    module.add_class::<online::_OnlineIvectorStats>()
}
