//! Causal, period-indexed i-vectors with Kaldi's warm-started conjugate-gradient solve.
//! Conjugate gradient follows matrix/optimization.cc, copyright 2012
//! Johns Hopkins University (Daniel Povey), Apache-2.0.
use super::{bad, stats::AddScaled, top_post, Mat, VecD, _IvectorExtractor};
use crate::{
    feature_archive::codec::decode,
    gmm::{DecoderFrame, DiagGmm},
};
use pyo3::prelude::*;

fn conjugate_gradient(q: &Mat, b: &VecD, x: &mut VecD) -> PyResult<()> {
    let mut r = q * &*x - b;
    let mut p = -&r;
    let mut norm = r.norm_squared();
    let initial = norm;
    let mut recompute = norm;
    for _ in 0..15.min(b.len() + 5) {
        if norm <= f64::MIN_POSITIVE {
            break;
        }
        let ap = q * &p;
        let alpha = -p.dot(&r) / p.dot(&ap);
        if !alpha.is_finite() {
            break;
        }
        x.axpy(alpha, &p, 1.);
        r.axpy(alpha, &ap, 1.);
        let mut next = r.norm_squared();
        if next < 0.0001 * recompute || next > 10000. * recompute {
            r = q * &*x - b;
            next = r.norm_squared();
            recompute = next;
        }
        p *= next / norm;
        p -= &r;
        norm = next;
    }
    if norm > initial + 1e-10 * b.norm_squared() {
        *x = q
            .clone()
            .cholesky()
            .ok_or_else(|| bad("invalid online i-vector precision"))?
            .solve(b);
    }
    Ok(())
}

#[pyclass]
pub(super) struct _OnlineIvectorStats {
    a: VecD,
    q: Mat,
    count: f64,
}

#[pymethods]
impl _OnlineIvectorStats {
    #[new]
    fn new(model: &_IvectorExtractor) -> Self {
        let s = model.m[0].ncols();
        Self {
            a: VecD::zeros(s),
            q: Mat::zeros(s, s),
            count: 0.,
        }
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(model,gmm,scoring,features,period,num_select,min_post,scale,max_count,remembered,repeat,greedy,weights=None))]
    fn extract(
        &mut self,
        model: &_IvectorExtractor,
        gmm: &DiagGmm,
        scoring: &[u8],
        features: &[u8],
        period: usize,
        num_select: usize,
        min_post: f32,
        scale: f32,
        max_count: f64,
        remembered: usize,
        repeat: bool,
        greedy: bool,
        weights: Option<Vec<f32>>,
    ) -> PyResult<Vec<Vec<f32>>> {
        let score = decode(scoring).map_err(bad)?;
        let feats = decode(features).map_err(bad)?;
        let (d, s) = model.m[0].shape();
        if feats.rows == 0 {
            return Ok(vec![]);
        }
        if period == 0
            || score.rows != feats.rows
            || score.cols != gmm.dim()
            || feats.cols != d
            || gmm.num_gaussians() != model.m.len()
            || self.a.len() != s
            || num_select == 0
            || !(0. ..1.).contains(&min_post)
            || scale <= 0.
            || max_count < 0.
            || weights.as_ref().is_some_and(|w| {
                w.len() != feats.rows || w.iter().any(|v| !v.is_finite() || *v < 0.)
            })
        {
            return Err(bad("invalid online i-vector dimensions or options"));
        }
        let mut current = VecD::zeros(s);
        current[0] = model.offset;
        let mut out = vec![];
        let mut frame = DecoderFrame::default();
        let mut scores = vec![];
        let mut latest = vec![];
        let limit = if repeat || greedy {
            feats.rows
        } else {
            (feats.rows - 1) / period * period + 1
        };
        for t in 0..limit {
            let weight = weights.as_ref().map_or(1., |v| v[t]);
            if weight != 0. {
                frame.set(&score.data[t * score.cols..(t + 1) * score.cols])?;
                gmm.decoder_score(&frame, &mut scores, 0.)?;
                let f = VecD::from_iterator(
                    d,
                    feats.data[t * d..(t + 1) * d]
                        .iter()
                        .map(|&x| f64::from(x as f32)),
                );
                for (i, post) in top_post(&scores, num_select, (min_post / weight).min(0.99))? {
                    let w = f64::from(post * (scale * weight));
                    self.count += w;
                    self.q.axpy_matrix(w, &model.quad[i]);
                    self.a.axpy(w, &(model.linear[i].transpose() * &f), 1.);
                }
            }
            if t % period == 0 {
                let prior = if max_count > 0. {
                    (self.count / max_count).max(1.)
                } else {
                    1.
                };
                let mut rhs = self.a.clone();
                rhs[0] += prior * model.offset;
                let mut precision = self.q.clone();
                for i in 0..s {
                    precision[(i, i)] += prior;
                }
                if self.count > 0. {
                    conjugate_gradient(&precision, &rhs, &mut current)?;
                }
                latest = current.iter().map(|&x| x as f32).collect::<Vec<_>>();
                latest[0] = (f64::from(latest[0]) - model.offset) as f32;
            }
            if repeat || t % period == 0 {
                out.push(latest.clone());
            }
        }
        let max_frames = remembered as f64 * f64::from(scale);
        if self.count > max_frames {
            let fraction = max_frames / self.count;
            self.q *= fraction;
            self.a *= fraction;
            self.count = max_frames;
        }
        Ok(out)
    }
}
