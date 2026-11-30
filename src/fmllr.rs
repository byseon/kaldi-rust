//! Speaker-dependent affine feature transforms from diagonal GMM posteriors.
use crate::align_cli::_AlignmentModel;
use crate::feature_archive::codec;
use crate::gmm::DiagGmm;
use crate::train_graph_model::invalid;
use nalgebra::{DMatrix, DVector};
use pyo3::prelude::*;

type Matrix = Vec<Vec<f32>>;
type Gpost = Vec<Vec<(usize, Vec<f32>)>>;

#[derive(Clone, Copy, PartialEq)]
enum Update {
    Full,
    Diagonal,
    Offset,
    None,
}

#[pyclass(name = "_FmllrStats")]
pub(crate) struct FmllrStats {
    dim: usize,
    mode: Update,
    beta: f64,
    k: DMatrix<f64>,
    // Each row contains a lower triangle of G_i, packed in Kaldi order.
    g: DMatrix<f64>,
}

impl FmllrStats {
    fn packed(i: usize, j: usize) -> usize {
        let (i, j) = (i.max(j), i.min(j));
        i * (i + 1) / 2 + j
    }
    fn g_matrix(&self, row: usize) -> DMatrix<f64> {
        DMatrix::from_fn(self.dim + 1, self.dim + 1, |i, j| {
            self.g[(row, Self::packed(i, j))]
        })
    }
    fn gaussian_frame(pdf: &DiagGmm, weights: &[f32], a: &mut [f32], b: &mut [f32]) -> f32 {
        for ((mean, vars), &w) in pdf.parameters().zip(weights) {
            if w == 0. {
                continue;
            }
            for i in 0..a.len() {
                // Means * inverse variances are stored in float by a DiagGmm.
                a[i] = w.mul_add((mean[i] / vars[i]) as f32, a[i]);
                b[i] = w.mul_add(vars[i].recip() as f32, b[i]);
            }
        }
        weights.iter().sum()
    }

    fn accumulate_frames<F>(&mut self, matrix: codec::Matrix, mut weights: F) -> PyResult<()>
    where
        F: FnMut(usize, &[f64], &mut [f32], &mut [f32]) -> PyResult<f32>,
    {
        let d = self.dim;
        let width = d + 1;
        let packed = width * (width + 1) / 2;
        let mut k = DMatrix::zeros(d, width);
        let mut g = DMatrix::zeros(d, packed);
        let mut beta = 0.;
        let mut a = vec![0f32; d];
        let mut b = vec![0f32; d];
        let mut x = vec![0.; width];
        x[d] = 1.;
        // Group the sums of rank-one matrices into bounded dense products.
        // This keeps the full per-speaker update practical for long recordings.
        for (block, data) in matrix.data.chunks(128 * d).enumerate() {
            let m = data.len() / d;
            let mut by_precision = DMatrix::zeros(d, m);
            let mut outer = if self.mode == Update::Full {
                DMatrix::zeros(packed, m)
            } else {
                DMatrix::zeros(0, 0)
            };
            for (t, row) in data.chunks_exact(d).enumerate() {
                a.fill(0.);
                b.fill(0.);
                for i in 0..d {
                    x[i] = f64::from(row[i] as f32);
                }
                let count = weights(block * 128 + t, &x[..d], &mut a, &mut b)?;
                if count == 0. {
                    continue;
                }
                beta += f64::from(count);
                for (j, &v) in x.iter().enumerate() {
                    for i in 0..d {
                        k[(i, j)] += f64::from(a[i]) * v;
                    }
                }
                if self.mode == Update::Full {
                    for (i, &v) in b.iter().enumerate() {
                        by_precision[(i, t)] = f64::from(v);
                    }
                    let mut j = 0;
                    for (i, &xi) in x.iter().enumerate() {
                        for &xj in &x[..=i] {
                            outer[(j, t)] = xi * xj;
                            j += 1;
                        }
                    }
                } else {
                    for (i, &weight) in b.iter().enumerate() {
                        let xi = x[i] as f32;
                        g[(i, Self::packed(i, i))] += f64::from(weight * xi * xi);
                        g[(i, Self::packed(d, i))] += f64::from(weight) * x[i];
                        g[(i, Self::packed(d, d))] += f64::from(weight);
                    }
                }
            }
            if self.mode == Update::Full {
                g.gemm(1., &by_precision, &outer.transpose(), 1.);
            }
        }
        self.k += k;
        self.g += g;
        self.beta += beta;
        Ok(())
    }
    fn checked(
        &self,
        model: &_AlignmentModel,
        features: &[u8],
        frames: usize,
    ) -> PyResult<Option<codec::Matrix>> {
        let m = codec::decode(features).map_err(invalid)?;
        if m.rows != frames {
            return Ok(None);
        }
        if m.cols != self.dim
            || model.models[0].dim() != self.dim
            || m.data.iter().any(|&v| !(v as f32).is_finite())
        {
            return Err(invalid("invalid fMLLR feature dimension or value"));
        }
        Ok(Some(m))
    }
    fn objective(&self, w: &DMatrix<f64>) -> f64 {
        let d = self.dim;
        let mut obj = self.beta * w.view((0, 0), (d, d)).determinant().abs().ln()
            + self.k.component_mul(w).sum();
        for i in 0..d {
            let row = w.row(i).transpose();
            obj -= 0.5 * row.dot(&(self.g_matrix(i) * &row));
        }
        obj
    }
    fn full(&self, transform: &mut DMatrix<f64>, iterations: usize) -> PyResult<()> {
        let d = self.dim;
        let mut inverse = Vec::with_capacity(d);
        for i in 0..d {
            inverse.push(
                self.g_matrix(i)
                    .try_inverse()
                    .ok_or_else(|| invalid("singular fMLLR scatter matrix"))?,
            );
        }
        for _ in 0..iterations {
            let mut inv_linear = transform
                .view((0, 0), (d, d))
                .try_inverse()
                .ok_or_else(|| invalid("singular fMLLR transform"))?;
            for (i, g_inv) in inverse.iter().enumerate() {
                let mut cofactor = DVector::zeros(d + 1);
                cofactor.rows_mut(0, d).copy_from(&inv_linear.column(i));
                let p = g_inv * &cofactor;
                let e1 = p.dot(&cofactor);
                let k = self.k.row(i).transpose();
                let e2 = p.dot(&k);
                if e1 <= 0. {
                    return Err(invalid("non-positive curvature in fMLLR update"));
                }
                let disc = (e2 * e2 + 4. * e1 * self.beta).sqrt();
                let r1 = (-e2 + disc) / (2. * e1);
                let r2 = (-e2 - disc) / (2. * e1);
                let aux = |r: f64| self.beta * (r * e1 + e2).abs().ln() - 0.5 * r * r * e1;
                let r = if aux(r1) > aux(r2) { r1 } else { r2 };
                let new = g_inv * (k + cofactor * r);
                // Only one row of A changed. Update A^{-1} by Sherman-Morrison
                // for the next row and refactor it at the start of every sweep.
                let delta = new.rows(0, d).transpose() - transform.view((i, 0), (1, d));
                let right = delta * &inv_linear;
                let denom = 1. + right[i];
                let left = inv_linear.column(i).into_owned();
                transform.row_mut(i).copy_from(&new.transpose());
                if denom.abs() > 1e-12 {
                    inv_linear -= left * right / denom;
                } else {
                    inv_linear = transform
                        .view((0, 0), (d, d))
                        .try_inverse()
                        .ok_or_else(|| invalid("singular fMLLR update"))?;
                }
            }
        }
        Ok(())
    }
}

#[pymethods]
impl FmllrStats {
    #[new]
    #[pyo3(signature=(dim,update_type="full"))]
    fn new(dim: usize, update_type: &str) -> PyResult<Self> {
        let mode = match update_type {
            "full" => Update::Full,
            "diag" => Update::Diagonal,
            "offset" => Update::Offset,
            "none" => Update::None,
            _ => return Err(invalid("unknown fMLLR update type")),
        };
        let width = dim
            .checked_add(1)
            .ok_or_else(|| invalid("fMLLR dimension overflow"))?;
        let packed = width
            .checked_add(1)
            .and_then(|n| n.checked_mul(width))
            .map(|n| n / 2)
            .ok_or_else(|| invalid("fMLLR dimension overflow"))?;
        if dim == 0 || dim.checked_mul(packed).is_none() {
            return Err(invalid("invalid fMLLR dimension"));
        }
        Ok(Self {
            dim,
            mode,
            beta: 0.,
            k: DMatrix::zeros(dim, width),
            g: DMatrix::zeros(dim, packed),
        })
    }
    fn accumulate(
        &mut self,
        py: Python<'_>,
        model: &_AlignmentModel,
        features: &[u8],
        post: Vec<Vec<(usize, f32)>>,
    ) -> PyResult<bool> {
        py.detach(|| {
            let Some(m) = self.checked(model, features, post.len())? else {
                return Ok(false);
            };
            let mut resp = Vec::new();
            let mut weighted = Vec::new();
            let mut pdfs: Vec<(usize, f32)> = Vec::new();
            self.accumulate_frames(m, |i, row, a, b| {
                pdfs.clear();
                for &(tid, w) in &post[i] {
                    if !w.is_finite() {
                        return Err(invalid("invalid fMLLR posterior weight"));
                    }
                    let id = model
                        .transitions
                        .get(tid.wrapping_sub(1))
                        .ok_or_else(|| invalid("invalid fMLLR transition ID"))?
                        .pdf;
                    if let Some((_, old)) = pdfs.iter_mut().find(|(p, _)| *p == id) {
                        *old += w;
                    } else {
                        pdfs.push((id, w));
                    }
                }
                let mut count = 0.;
                for &(id, w) in pdfs.iter().rev() {
                    if w == 0. {
                        continue;
                    }
                    let pdf = &model.models[id];
                    pdf.score_frame(row, &mut resp)?;
                    weighted.clear();
                    weighted.extend(resp.iter().map(|&p| p as f32 * w));
                    count += Self::gaussian_frame(pdf, &weighted, a, b);
                }
                Ok(count)
            })?;
            Ok(true)
        })
    }
    fn accumulate_gpost(
        &mut self,
        py: Python<'_>,
        model: &_AlignmentModel,
        features: &[u8],
        post: Gpost,
    ) -> PyResult<bool> {
        py.detach(|| {
            let Some(m) = self.checked(model, features, post.len())? else {
                return Ok(false);
            };
            self.accumulate_frames(m, |i, _, a, b| {
                let mut count = 0.;
                for (id, weights) in &post[i] {
                    let pdf = model
                        .models
                        .get(*id)
                        .ok_or_else(|| invalid("invalid acoustic pdf in Gaussian posterior"))?;
                    if weights.len() != pdf.num_gaussians()
                        || weights.iter().any(|v| !v.is_finite())
                    {
                        return Err(invalid("invalid Gaussian posterior vector"));
                    }
                    count += Self::gaussian_frame(pdf, weights, a, b);
                }
                Ok(count)
            })?;
            Ok(true)
        })
    }
    #[pyo3(signature=(min_count=500.,num_iters=40))]
    fn estimate(
        &self,
        py: Python<'_>,
        min_count: f32,
        num_iters: usize,
    ) -> PyResult<(Matrix, f32, f32)> {
        py.detach(|| {
            if !min_count.is_finite() || min_count < 0. {
                return Err(invalid("invalid fMLLR minimum count"));
            }
            let d = self.dim;
            let mut w = DMatrix::identity(d, d + 1);
            let mut gain = 0.;
            if self.beta > f64::from(min_count) && self.mode != Update::None {
                let before = self.objective(&w) as f32;
                if self.mode == Update::Full {
                    self.full(&mut w, num_iters)?;
                } else {
                    for i in 0..d {
                        let dd = self.g[(i, Self::packed(d, d))];
                        let di = self.g[(i, Self::packed(d, i))];
                        if dd <= 0. {
                            return Err(invalid("zero Gaussian precision in fMLLR update"));
                        }
                        if self.mode == Update::Diagonal {
                            let a = di * di / dd - self.g[(i, Self::packed(i, i))];
                            let b = self.k[(i, i)] - di * self.k[(i, d)] / dd;
                            let scale = (-b - (b * b - 4. * a * self.beta).sqrt()) / (2. * a);
                            if !scale.is_finite() || scale <= 0. {
                                return Err(invalid("singular diagonal fMLLR update"));
                            }
                            w[(i, i)] = f64::from(scale as f32);
                        }
                        w[(i, d)] = f64::from(((self.k[(i, d)] - w[(i, i)] * di) / dd) as f32);
                    }
                }
                let after = self.objective(&w) as f32;
                gain = after - before;
                if !gain.is_finite() {
                    return Err(invalid("invalid fMLLR objective"));
                }
                if gain < 0. && gain.abs() > 0.001 * (after.abs() + before.abs()) {
                    w = DMatrix::identity(d, d + 1);
                    gain = 0.;
                }
            }
            Ok((
                (0..d)
                    .map(|i| (0..=d).map(|j| w[(i, j)] as f32).collect())
                    .collect(),
                gain,
                self.beta as f32,
            ))
        })
    }
}
