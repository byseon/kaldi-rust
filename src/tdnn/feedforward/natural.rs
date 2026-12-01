//! Kaldi OnlineNaturalGradient, expressed in terms of minibatch scatter.
//! Accumulating R X X' by sequence avoids retaining all activation matrices.
use super::{dense, DMatrix};
use nalgebra::DVector;

const EPSILON: f64 = 1e-10;
const DELTA: f64 = 5e-4;

pub(super) struct State {
    pub(super) basis: DMatrix<f32>,
    eigenvalues: DVector<f64>,
    residual: f64,
    history: f64,
    alpha: f64,
    period: usize,
    step: usize,
}

pub(super) fn product(a: &DMatrix<f32>, at: bool, b: &DMatrix<f32>, bt: bool) -> DMatrix<f32> {
    let mut c = DMatrix::zeros(
        if at { a.ncols() } else { a.nrows() },
        if bt { b.nrows() } else { b.ncols() },
    );
    dense::multiply(a, at, b, bt, &mut c, 0.);
    c
}

impl State {
    pub(super) fn new(dim: usize, rank: usize, period: usize, history: f64, alpha: f64) -> Self {
        let rank = rank.min(dim - 1);
        let basis = DMatrix::from_fn(rank, dim, |row, col| {
            if col % rank != row {
                0.
            } else {
                let n = (dim - row).div_ceil(rank);
                (if col == row { 1.1 } else { 1. }) / (n as f32 + 0.21).sqrt()
            }
        });
        Self {
            basis,
            eigenvalues: DVector::from_element(rank, EPSILON),
            residual: EPSILON,
            history,
            alpha,
            period,
            step: 0,
        }
    }
    fn updating(&self) -> bool {
        self.step <= 10 || (self.step - 10).is_multiple_of(self.period)
    }

    fn update(&mut self, moments: &Moments, projected_scatter: &DMatrix<f32>) {
        let (rank, dim) = self.basis.shape();
        let n = moments.samples as f64;
        let eta = (1. - (-n / self.history).exp()).min(0.9);
        // Y = eta R S + (1 - eta) (D + rho I) R, with S = X X' / n.
        let y = DMatrix::<f64>::from_fn(rank, dim, |r, c| {
            eta / n * f64::from(projected_scatter[(r, c)])
                + (1. - eta) * (self.eigenvalues[r] + self.residual) * f64::from(self.basis[(r, c)])
        });
        // The eigensolver uses a relative convergence tolerance. Scale even tiny
        // Fisher matrices into a unit range before diagonalizing.
        let mut z = &y * y.transpose();
        let z_scale = z.amax().max(f64::MIN_POSITIVE);
        z /= z_scale;
        let mut eig = z.symmetric_eigen();
        eig.eigenvalues *= z_scale;
        let mut order: Vec<_> = (0..rank).collect();
        order.sort_unstable_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
        let floor = self.residual * (1. - eta);
        let roots = DVector::from_iterator(
            rank,
            order
                .iter()
                .map(|&i| eig.eigenvalues[i].max(floor * floor).sqrt()),
        );
        let u = DMatrix::from_fn(rank, rank, |r, c| {
            eig.eigenvectors[(c, order[r])] / roots[r]
        });
        let mut next = u * y;
        // Re-orthogonalize directions affected by the singular-value floor.
        for r in 0..rank {
            let norm = next.row(r).norm_squared();
            if (norm - 1.).abs() > 1e-4 || roots[r] < roots[0] * 1e-3 {
                if norm < 1e-12 {
                    next.row_mut(r).copy_from(&self.basis.row(r).map(f64::from));
                }
                for _ in 0..2 {
                    for j in 0..r {
                        let dot = next.row(r).dot(&next.row(j));
                        for k in 0..dim {
                            next[(r, k)] -= dot * next[(j, k)];
                        }
                    }
                }
                let norm = next.row(r).norm();
                if norm > 1e-15 {
                    next.row_mut(r).scale_mut(1. / norm);
                }
            }
        }
        let trace = eta * moments.trace / n
            + (1. - eta) * (dim as f64 * self.residual + self.eigenvalues.sum());
        let rho = (trace - roots.sum()) / (dim - rank) as f64;
        let lower = EPSILON.max(DELTA * roots[0]);
        self.residual = rho.max(lower);
        self.eigenvalues = roots.map(|v| (v - rho).max(lower));
        self.basis = next.cast::<f32>();
    }

    pub(super) fn finish(&mut self, moments: Moments) -> Transform {
        let (rank, dim) = self.basis.shape();
        if rank == 0 || moments.trace == 0. {
            // Zero-output initialization gives the hidden layers a zero first
            // derivative matrix. Kaldi still advances its preconditioner here.
            // T = (1 - eta) F, so the eigenspace is unchanged.
            if rank != 0 && self.updating() {
                let decay = (-(moments.samples as f64) / self.history).exp().max(0.1);
                let floor = EPSILON.max(DELTA * decay * (self.residual + self.eigenvalues.max()));
                self.residual = (decay * self.residual).max(floor);
                self.eigenvalues.apply(|d| *d = (*d * decay).max(floor));
            }
            self.step += 1;
            return Transform {
                w: DMatrix::zeros(0, dim),
                scale: 1.,
            };
        }
        let projected = |r: &DMatrix<f32>| product(r, false, &moments.scatter, false);
        if self.step == 0 {
            for _ in 0..if moments.samples <= rank { 1 } else { 3 } {
                self.update(&moments, &projected(&self.basis));
            }
        }
        let rs = if self.step == 0 {
            projected(&self.basis)
        } else {
            moments.projected.clone()
        };
        let beta =
            self.residual * (1. + self.alpha) + self.alpha * self.eigenvalues.sum() / dim as f64;
        let mut w = self.basis.clone();
        let mut norm = moments.trace;
        for r in 0..rank {
            let e = 1. / (1. + beta / self.eigenvalues[r]);
            let h2 = if self.step == 0 {
                rs.row(r).dot(&self.basis.row(r)) as f64
            } else {
                moments.projected_norm[r]
            };
            norm += (e * e - 2. * e) * h2;
            w.row_mut(r).scale_mut(e.sqrt() as f32);
        }
        let scale = if moments.trace > 0. && norm > 0. {
            (moments.trace / norm).sqrt() as f32
        } else {
            1.
        };
        if self.updating() {
            self.update(&moments, &rs);
        }
        self.step += 1;
        Transform { w, scale }
    }
}

pub(super) struct Moments {
    scatter: DMatrix<f32>,
    projected: DMatrix<f32>,
    projected_norm: Vec<f64>,
    samples: usize,
    trace: f64,
}
impl Moments {
    pub(super) fn new(s: &State) -> Self {
        let (r, d) = s.basis.shape();
        Self {
            scatter: if s.step == 0 {
                DMatrix::zeros(d, d)
            } else {
                DMatrix::zeros(0, 0)
            },
            projected: if s.step != 0 && s.updating() {
                DMatrix::zeros(r, d)
            } else {
                DMatrix::zeros(0, 0)
            },
            projected_norm: vec![0.; r],
            samples: 0,
            trace: 0.,
        }
    }

    pub(super) fn add(&mut self, s: &State, x: &DMatrix<f32>) {
        self.samples += x.ncols();
        self.trace += f64::from(x.norm_squared());
        if s.basis.nrows() == 0 {
            return;
        }
        if s.step == 0 {
            dense::multiply(x, false, x, true, &mut self.scatter, 1.);
        } else {
            let h = product(&s.basis, false, x, false);
            for (row, energy) in h.row_iter().zip(&mut self.projected_norm) {
                *energy += f64::from(row.norm_squared());
            }
            if s.updating() {
                dense::multiply(&h, false, x, true, &mut self.projected, 1.);
            }
        }
    }
}
pub(super) struct Transform {
    w: DMatrix<f32>,
    scale: f32,
}
impl Transform {
    pub(super) fn apply(&self, g: &mut DMatrix<f32>, on_left: bool) {
        if self.w.nrows() == 0 {
            return;
        }
        let correction = if on_left {
            let h = product(&self.w, false, g, false);
            product(&self.w, true, &h, false)
        } else {
            let h = product(g, false, &self.w, true);
            product(&h, false, &self.w, false)
        };
        *g -= correction;
        *g *= self.scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_first_gradient_initializes_the_preconditioner() {
        let mut state = State::new(5, 2, 4, 2000., 4.);
        let initial_basis = state.basis.clone();
        let mut zeros = Moments::new(&state);
        zeros.add(&state, &DMatrix::zeros(5, 32));
        state.finish(zeros);
        assert_eq!(state.step, 1);
        assert_eq!(state.basis, initial_basis);
        assert_eq!(state.residual, EPSILON);
        let x = DMatrix::from_fn(5, 32, |i, t| ((i + 1) * (t + 2)) as f32 * 0.01);
        let mut moments = Moments::new(&state);
        moments.add(&state, &x);
        let transform = state.finish(moments);
        let w = &initial_basis * (1. / (2. + 7. * 4. / 5.) as f32).sqrt();
        assert!((transform.w - w).norm() < 1e-6);
    }

    #[test]
    fn split_minibatch_preserves_natural_directions_and_energy() {
        let mut whole = State::new(7, 3, 4, 120., 4.);
        let mut split = State::new(7, 3, 4, 120., 4.);
        for n in 0..15 {
            let x = DMatrix::from_fn(7, 23, |r, c| {
                (0.1 + ((r + 1) * (c + 2 + n)) as f32 * 0.03).sin()
            });
            let mut m = Moments::new(&whole);
            m.add(&whole, &x);
            let mut s = Moments::new(&split);
            s.add(&split, &x.columns(0, 9).into_owned());
            s.add(&split, &x.columns(9, 14).into_owned());
            let mut a = x.clone();
            let mut b = x.clone();
            whole.finish(m).apply(&mut a, true);
            split.finish(s).apply(&mut b, true);
            assert!((&a - &b).norm() / x.norm() < 1e-4);
            assert!((a.norm() / x.norm() - 1.).abs() < 1e-4);
            assert!((&a - &x).norm() / x.norm() > 0.01);
        }
    }
}
