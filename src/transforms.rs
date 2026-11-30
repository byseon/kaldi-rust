use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn dimension(rows: &[Vec<f32>]) -> PyResult<usize> {
    let dim = rows.first().map_or(0, Vec::len);
    if (!rows.is_empty() && dim == 0) || rows.iter().any(|r| r.len() != dim) {
        return Err(PyValueError::new_err(
            "expected a rectangular feature matrix",
        ));
    }
    Ok(dim)
}

/// Append derivative coefficients, repeating the first/last input frame at each edge.
#[pyfunction(signature = (features, *, order=2, window=2, truncate=0))]
pub fn add_deltas(
    py: Python<'_>,
    features: Vec<Vec<f32>>,
    order: usize,
    window: usize,
    truncate: usize,
) -> PyResult<Vec<Vec<f32>>> {
    let columns = dimension(&features)?;
    if order >= 1000 || !(1..1000).contains(&window) || truncate > columns {
        return Err(PyValueError::new_err(
            "invalid delta order, window, or feature dimension",
        ));
    }
    if features.is_empty() {
        return Ok(Vec::new());
    }
    let dim = if truncate == 0 { columns } else { truncate };
    py.detach(|| {
        let mut output: Vec<Vec<f32>> = features.iter().map(|r| r[..dim].to_vec()).collect();
        let mut coefficients = vec![1.0f32];
        let w = window as isize;
        let norm: f32 = (-w..=w).map(|i| (i * i) as f32).sum();
        for _ in 0..order {
            let mut next = vec![0.0; coefficients.len() + 2 * window];
            for j in -w..=w {
                for (k, &weight) in coefficients.iter().enumerate() {
                    let value = &mut next[(j + w) as usize + k];
                    *value = (j as f32).mul_add(weight, *value);
                }
            }
            for v in &mut next {
                *v *= 1.0 / norm;
            }
            let center = (next.len() / 2) as isize;
            for (t, row) in output.iter_mut().enumerate() {
                let begin = row.len();
                row.resize(begin + dim, 0.0);
                for (k, &weight) in next.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    let index =
                        (t as isize + k as isize - center).clamp(0, features.len() as isize - 1);
                    for (dst, &src) in row[begin..].iter_mut().zip(&features[index as usize]) {
                        *dst = weight.mul_add(src, *dst);
                    }
                }
            }
            coefficients = next;
        }
        Ok(output)
    })
}

/// Apply Kaldi CMVN statistics (sum, sum of squares, and frame count).
#[pyfunction(signature = (features, stats, *, norm_vars=false, reverse=false, skip_dims=Vec::new()))]
pub fn apply_cmvn(
    py: Python<'_>,
    mut features: Vec<Vec<f32>>,
    stats: Vec<Vec<f64>>,
    norm_vars: bool,
    reverse: bool,
    skip_dims: Vec<usize>,
) -> PyResult<Vec<Vec<f32>>> {
    let dim = dimension(&features)?;
    if !(1..=2).contains(&stats.len())
        || (norm_vars && stats.len() != 2)
        || stats.iter().any(|r| r.len() != dim + 1)
        || skip_dims.iter().any(|&d| d >= dim)
    {
        return Err(PyValueError::new_err(
            "CMVN statistics and features must agree in dimension",
        ));
    }
    let count = stats[0][dim];
    if !count.is_finite() || count < 1.0 {
        return Err(PyValueError::new_err("insufficient CMVN statistics"));
    }
    let mut transform = Vec::with_capacity(dim);
    for (d, &sum) in stats[0][..dim].iter().enumerate() {
        let mean = sum / count;
        let stddev = if norm_vars {
            let variance = stats[1][d] / count - mean * mean;
            if !variance.is_finite() {
                return Err(PyValueError::new_err("invalid variance"));
            }
            variance.max(1e-20).sqrt()
        } else {
            1.0
        };
        let (scale, offset) = if skip_dims.contains(&d) {
            (1.0, 0.0)
        } else if reverse {
            (stddev, mean)
        } else if !norm_vars {
            // ApplyCmvn passes this coefficient to Vector<float>::AddVec
            // before multiplying it by the double-precision statistic.
            (1.0, f64::from((-1.0 / count) as f32) * sum)
        } else {
            (1.0 / stddev, -mean * (1.0 / stddev))
        };
        transform.push((scale as f32, offset as f32));
    }
    py.detach(|| {
        for row in &mut features {
            for (v, &(scale, bias)) in row.iter_mut().zip(&transform) {
                *v = *v * scale + bias;
            }
        }
    });
    Ok(features)
}
