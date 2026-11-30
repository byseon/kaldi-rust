//! Frame splicing and row-wise linear or affine feature transforms.
use crate::transforms::dimension;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
pub(crate) fn splice_frames(
    py: Python<'_>,
    features: Vec<Vec<f32>>,
    left: usize,
    right: usize,
) -> PyResult<Vec<Vec<f32>>> {
    let dim = dimension(&features)?;
    if features.is_empty() {
        return Ok(Vec::new());
    }
    let window = left
        .checked_add(right)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| PyValueError::new_err("splice window too large"))?;
    let width = dim
        .checked_mul(window)
        .filter(|&v| v <= i32::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("spliced dimension too large"))?;
    py.detach(|| {
        let last = features.len() - 1;
        (0..features.len())
            .map(|t| {
                let mut row = Vec::new();
                row.try_reserve_exact(width)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                for offset in 0..window {
                    let i = t.saturating_add(offset).saturating_sub(left).min(last);
                    row.extend_from_slice(&features[i]);
                }
                Ok(row)
            })
            .collect()
    })
}

#[pyfunction]
pub(crate) fn transform_frames(
    py: Python<'_>,
    features: Vec<Vec<f32>>,
    transform: Vec<Vec<f32>>,
) -> PyResult<Vec<Vec<f32>>> {
    let dim = dimension(&features)?;
    let width = dimension(&transform)?;
    if transform.is_empty() {
        return Err(PyValueError::new_err("empty feature transform"));
    }
    if features.is_empty() {
        return Ok(Vec::new());
    }
    if width != dim && width != dim + 1 {
        return Err(PyValueError::new_err(
            "transform width must equal feature dimension or dimension plus one",
        ));
    }
    Ok(py.detach(|| {
        features
            .iter()
            .map(|frame| {
                transform
                    .iter()
                    .map(|row| {
                        let dot: f32 = frame.iter().zip(row).map(|(a, b)| a * b).sum();
                        dot + row.get(dim).copied().unwrap_or(0.)
                    })
                    .collect()
            })
            .collect()
    }))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(splice_frames, module)?)?;
    module.add_function(wrap_pyfunction!(transform_frames, module)?)?;
    Ok(())
}
