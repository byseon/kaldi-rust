//! Kaldi RectifiedLinearComponent activation statistics and self-repair.
use super::super::raw::ReluStats;
use super::DMatrix;
use crate::kaldi_random::Random;

pub(super) struct Nonlinearity {
    pub(super) stats: ReluStats,
    pub(super) fields: Vec<(usize, usize)>,
    pub(super) scale: f64,
    pub(super) lower: f64,
    pub(super) upper: f64,
    pub(super) store: bool,
    pub(super) store_back: bool,
    repair: Vec<f32>,
}
impl Default for Nonlinearity {
    fn default() -> Self {
        Self {
            stats: ReluStats::default(),
            fields: Vec::new(),
            scale: 0.,
            lower: 0.05,
            upper: 0.95,
            store: false,
            store_back: false,
            repair: Vec::new(),
        }
    }
}
impl Nonlinearity {
    pub(super) fn observe(&mut self, x: &DMatrix<f32>) {
        if !self.store {
            return;
        }
        self.stats.value_sum.resize(x.nrows(), 0.);
        self.stats.deriv_sum.resize(x.nrows(), 0.);
        self.stats.count += x.ncols() as f64;
        for frame in x.as_slice().chunks_exact(x.nrows()) {
            for ((&v, sum), active) in frame
                .iter()
                .zip(&mut self.stats.value_sum)
                .zip(&mut self.stats.deriv_sum)
            {
                *sum += f64::from(v);
                *active += f64::from(v > 0.);
            }
        }
    }
    pub(super) fn prepare_backprop(&mut self, rng: &mut Random) {
        self.repair.clear();
        if self.scale != 0. && self.stats.count != 0. && rng.uniform() <= 0.5 {
            let count = self.stats.count;
            for &on in &self.stats.deriv_sum {
                let correction = if on <= count * self.lower {
                    2. * self.scale
                } else if on > count * self.upper {
                    -2. * self.scale
                } else {
                    0.
                };
                self.repair.push(correction as f32);
            }
            self.stats.processed += self.repair.len() as f64;
            self.stats.repaired += self.repair.iter().filter(|x| **x != 0.).count() as f64;
        }
        self.store_back = !rng.next().is_multiple_of(4) || self.stats.oderiv_count == 0.;
    }
    pub(super) fn backward(
        &self,
        dy: &mut DMatrix<f32>,
        y: &DMatrix<f32>,
        squares: &mut Vec<f64>,
        rows: &mut usize,
    ) {
        if self.store_back {
            squares.resize(dy.nrows(), 0.);
            *rows += dy.ncols();
        }
        let dims = dy.nrows();
        for (grad, output) in dy
            .as_mut_slice()
            .chunks_exact_mut(dims)
            .zip(y.as_slice().chunks_exact(dims))
        {
            for d in 0..dims {
                let g = grad[d];
                if self.store_back {
                    squares[d] += f64::from(g * g);
                }
                grad[d] = if output[d] > 0. { g } else { 0. };
                if !self.repair.is_empty() {
                    grad[d] += self.repair[d];
                }
            }
        }
    }
}
