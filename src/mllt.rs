//! Global maximum-likelihood linear transform (semi-tied covariance) updates.
use crate::align_cli::_AlignmentModel;
use crate::feature_archive::codec;
use crate::gmm::{put_size, BinaryModel};
use crate::gpost::GpostComputer;
use crate::train_graph_model::invalid;
use nalgebra::DMatrix;
use pyo3::{prelude::*, types::PyBytes};

#[pyclass]
pub(crate) struct MlltStats {
    #[pyo3(get)]
    count: f64,
    posterior: GpostComputer,
    // Kaldi serializes one symmetric, lower-triangle-packed matrix per dimension.
    g: Vec<Vec<f64>>,
}

#[pymethods]
impl MlltStats {
    #[new]
    fn new(dim: usize, prune: f32) -> PyResult<Self> {
        if dim == 0 || !prune.is_finite() || prune < 0.0 {
            return Err(invalid(
                "invalid MLLT dimension or randomized pruning threshold",
            ));
        }
        let packed = dim
            .checked_add(1)
            .and_then(|d| d.checked_mul(dim))
            .ok_or_else(|| invalid("MLLT dimension overflows"))?
            / 2;
        let mut g = Vec::new();
        g.try_reserve_exact(dim).map_err(invalid)?;
        for _ in 0..dim {
            let mut row = Vec::new();
            row.try_reserve_exact(packed).map_err(invalid)?;
            row.resize(packed, 0.0);
            g.push(row);
        }
        Ok(Self {
            count: 0.,
            posterior: GpostComputer::new(prune)?,
            g,
        })
    }

    fn accumulate(
        &mut self,
        py: Python<'_>,
        model: &_AlignmentModel,
        features: &[u8],
        posteriors: Vec<Vec<(usize, f32)>>,
    ) -> PyResult<bool> {
        py.detach(|| {
            let mat = codec::decode(features).map_err(invalid)?;
            let d = self.g.len();
            if mat.rows != posteriors.len() {
                return Ok(false);
            }
            if mat.cols != d || model.models[0].dim() != d {
                return Err(invalid("MLLT feature/model dimension mismatch"));
            }
            let mut offsets = vec![0.; d];
            let mut outer = vec![0.; self.g[0].len()];
            for (row, posts) in mat.data.chunks_exact(d).zip(posteriors) {
                self.posterior
                    .visit_frame(model, row, &posts, |id, weights| {
                        for ((mean, variances), &post) in model.models[id].parameters().zip(weights)
                        {
                            if post == 0. {
                                continue;
                            }
                            for ((off, &m), &x) in offsets.iter_mut().zip(mean).zip(row) {
                                *off = f64::from(m as f32 - x as f32);
                            }
                            let mut packed = outer.as_mut_slice();
                            for (i, &offset) in offsets.iter().enumerate() {
                                let (head, tail) = packed.split_at_mut(i + 1);
                                for (out, x) in head.iter_mut().zip(&offsets) {
                                    *out = offset * x;
                                }
                                packed = tail;
                            }
                            for (g, &variance) in self.g.iter_mut().zip(variances) {
                                let alpha = f64::from(variance.recip() as f32 * post);
                                for (dest, &x) in g.iter_mut().zip(&outer) {
                                    *dest = alpha.mul_add(x, *dest);
                                }
                            }
                            self.count += f64::from(post);
                        }
                    })?;
            }
            Ok(true)
        })
    }

    fn bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut out = b"\0B<MlltAccs> \x08".to_vec();
        out.extend(self.count.to_le_bytes());
        put_size(&mut out, self.g.len())?;
        out.extend(b"<G> ");
        for g in &self.g {
            out.extend(b"DP ");
            put_size(&mut out, self.g.len())?;
            for v in g {
                out.extend(v.to_le_bytes());
            }
        }
        out.extend(b"</MlltAccs> ");
        Ok(PyBytes::new(py, &out))
    }

    #[staticmethod]
    fn read(data: &[u8]) -> PyResult<Self> {
        let mut r = BinaryModel(data);
        r.expect(b"\0B<MlltAccs> ")?;
        let count = r.scalar()?;
        let dim = r.size()?;
        r.expect(b"<G> ")?;
        let packed = dim
            .checked_mul(dim + 1)
            .ok_or_else(|| invalid("MLLT dimension overflow"))?
            / 2;
        if dim == 0
            || !count.is_finite()
            || packed
                .checked_mul(dim)
                .is_none_or(|size| size > r.0.len() / 4)
        {
            return Err(invalid("invalid MLLT statistics"));
        }
        let mut g = Vec::with_capacity(dim);
        for _ in 0..dim {
            let single = r.0.starts_with(b"FP ");
            r.expect(if single { b"FP " } else { b"DP " })?;
            if r.size()? != dim {
                return Err(invalid("MLLT packed matrix dimension mismatch"));
            }
            let row: Vec<f64> = if single {
                r.take(packed * 4)?
                    .chunks_exact(4)
                    .map(|v| f64::from(f32::from_le_bytes(v.try_into().unwrap())))
                    .collect()
            } else {
                r.take(packed * 8)?
                    .chunks_exact(8)
                    .map(|v| f64::from_le_bytes(v.try_into().unwrap()))
                    .collect()
            };
            if row.iter().any(|v| !v.is_finite()) {
                return Err(invalid("non-finite MLLT statistics"));
            }
            g.push(row);
        }
        r.expect(b"</MlltAccs> ")?;
        if !r.0.is_empty() {
            return Err(invalid("trailing bytes in MLLT statistics"));
        }
        Ok(Self {
            count,
            posterior: GpostComputer::new(0.)?,
            g,
        })
    }

    fn add(&mut self, other: &Self) -> PyResult<()> {
        if self.g.len() != other.g.len() {
            return Err(invalid("MLLT dimension mismatch"));
        }
        self.count += other.count;
        for (a, b) in self.g.iter_mut().zip(&other.g) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        Ok(())
    }

    fn estimate(&self, py: Python<'_>) -> PyResult<Vec<Vec<f32>>> {
        if self.count <= 0. {
            return Err(invalid("cannot estimate MLLT without positive count"));
        }
        py.detach(|| {
            let dim = self.g.len();
            let inverses = self
                .g
                .iter()
                .map(|packed| {
                    let g = DMatrix::from_fn(dim, dim, |r, c| {
                        let (lo, hi) = (r.min(c), r.max(c));
                        packed[hi * (hi + 1) / 2 + lo]
                    });
                    g.try_inverse()
                        .ok_or_else(|| invalid("singular MLLT statistics"))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let mut m = DMatrix::<f64>::identity(dim, dim);
            for _ in 0..200 {
                for (row, ginv) in inverses.iter().enumerate() {
                    let inv = m
                        .clone()
                        .try_inverse()
                        .ok_or_else(|| invalid("singular MLLT transform"))?;
                    let cofactor = inv.column(row);
                    let proposal = ginv * cofactor;
                    let scale = (self.count / cofactor.dot(&proposal)).sqrt();
                    if !scale.is_finite() {
                        return Err(invalid("invalid MLLT objective"));
                    }
                    m.row_mut(row).copy_from(&(proposal * scale).transpose());
                }
            }
            Ok(m.row_iter()
                .map(|row| row.iter().map(|&v| v as f32).collect())
                .collect())
        })
    }
}

/// Compose global linear and affine transforms in application order B then A.
#[pyfunction]
pub(crate) fn compose_transforms(
    mut a: Vec<Vec<f32>>,
    mut b: Vec<Vec<f32>>,
    b_is_affine: bool,
) -> PyResult<Vec<Vec<f32>>> {
    let n = crate::transforms::dimension(&a)?;
    let mut cols = crate::transforms::dimension(&b)?;
    if n == 0 || cols == 0 {
        return Err(invalid("expected two nonempty transforms"));
    }
    if n == b.len() + 1 {
        if !b_is_affine {
            for row in &mut b {
                row.push(0.0);
            }
            cols += 1;
        }
        let mut offset = vec![0.0; cols];
        offset[cols - 1] = 1.0;
        b.push(offset);
    } else if n != b.len() {
        return Err(invalid("mismatched transform dimensions"));
    }
    for row in &mut a {
        let mut output = vec![0.0_f32; cols];
        for (&x, input) in row.iter().zip(&b) {
            for (out, &v) in output.iter_mut().zip(input) {
                *out = x.mul_add(v, *out);
            }
        }
        *row = output;
    }
    Ok(a)
}
