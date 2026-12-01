//! Scaled probability-domain forward/backward for Kaldi's bounded acoustic
//! scores. This avoids a log-sum-exp per denominator arc and frame.
use super::{Arc, WeightedGraph};

pub(super) struct ProbabilityGraph {
    by_pdf: Vec<Vec<Arc>>,
    initial: Vec<f64>,
    leak: f64,
}

impl ProbabilityGraph {
    pub(super) fn new(g: &WeightedGraph) -> Option<Self> {
        let mut by_pdf = Vec::with_capacity(g.by_pdf.len());
        for arcs in &g.by_pdf {
            let mut converted = Vec::with_capacity(arcs.len());
            for arc in arcs {
                let weight = arc.weight.exp();
                // The general log-domain implementation also handles extreme
                // transition weights that cannot be represented as probabilities.
                if !weight.is_finite() || weight == 0. {
                    return None;
                }
                converted.push(Arc {
                    src: arc.src,
                    dst: arc.dst,
                    weight,
                });
            }
            by_pdf.push(converted);
        }
        Some(Self {
            by_pdf,
            initial: g.initial.iter().map(|x| x.exp()).collect(),
            leak: g.log_leak.exp(),
        })
    }

    pub(super) fn compute(&self, scores: &[f64], frames: usize) -> Option<(f64, Vec<f64>)> {
        let states = self.initial.len();
        let pdfs = self.by_pdf.len();
        let mut alpha = vec![0.; (frames.checked_add(1)?).checked_mul(states)?];
        let mut scales = Vec::with_capacity(frames);
        let mut acoustic: Vec<f64> = scores.iter().map(|s| s.exp()).collect();
        alpha[..states].copy_from_slice(&self.initial);
        let restart = self.leak * self.initial.iter().sum::<f64>();
        for (a, &p) in alpha[..states].iter_mut().zip(&self.initial) {
            *a += restart * p;
        }
        let mut log_z = 0.;
        for (t, prob) in acoustic.chunks_exact(pdfs).enumerate() {
            let (hist, next) = alpha.split_at_mut((t + 1) * states);
            let prev = &hist[t * states..];
            let next = &mut next[..states];
            for (&p, arcs) in prob.iter().zip(&self.by_pdf) {
                for a in arcs {
                    next[a.dst] += (a.weight * p) * prev[a.src];
                }
            }
            let scale = next.iter().sum::<f64>();
            if !scale.is_normal() {
                return None;
            }
            let inv = 1. / scale;
            for (a, &p) in next.iter_mut().zip(&self.initial) {
                *a = *a * inv + self.leak * p;
            }
            log_z += scale.ln();
            scales.push(inv);
        }
        let residual = alpha[frames * states..].iter().sum::<f64>();
        if !residual.is_normal() {
            return None;
        }
        log_z += residual.ln();
        let mut beta = vec![1. / residual; states];
        let mut prev_beta = vec![0.; states];
        for t in (0..frames).rev() {
            let restart = self.leak
                * self
                    .initial
                    .iter()
                    .zip(&beta)
                    .map(|(p, b)| p * b)
                    .sum::<f64>();
            for b in &mut beta {
                *b = (*b + restart) * scales[t];
            }
            prev_beta.fill(0.);
            let prev = &alpha[t * states..(t + 1) * states];
            for (p, arcs) in acoustic[t * pdfs..(t + 1) * pdfs]
                .iter_mut()
                .zip(&self.by_pdf)
            {
                let mut posterior = 0.;
                for a in arcs {
                    let b = (a.weight * *p) * beta[a.dst];
                    prev_beta[a.src] += b;
                    posterior += prev[a.src] * b;
                }
                *p = posterior;
            }
            std::mem::swap(&mut beta, &mut prev_beta);
        }
        if log_z.is_finite() && acoustic.iter().all(|x| x.is_finite()) {
            Some((log_z, acoustic))
        } else {
            None
        }
    }
}
