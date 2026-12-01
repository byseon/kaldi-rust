//! Per-network acceleration for the matrix products in the basic chain trainer.
use super::{checked_elements, wgpu_backend::WgpuBackend};
use nalgebra::DMatrix;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyBytesMethods};

pub(super) enum GpuBackend {
    Wgpu(Box<WgpuBackend>),
    Torch(Py<PyAny>),
}

impl GpuBackend {
    pub(super) fn product(
        &self,
        a: &DMatrix<f64>,
        transpose_a: bool,
        b: &DMatrix<f64>,
        transpose_b: bool,
    ) -> Result<DMatrix<f64>, String> {
        let result = match self {
            Self::Wgpu(backend) => backend.product(a, transpose_a, b, transpose_b)?,
            Self::Torch(callable) => {
                let (rows, inner_a) = if transpose_a {
                    (a.ncols(), a.nrows())
                } else {
                    a.shape()
                };
                let (inner_b, cols) = if transpose_b {
                    (b.ncols(), b.nrows())
                } else {
                    b.shape()
                };
                if inner_a != inner_b {
                    return Err("incompatible PyTorch matrix product dimensions".into());
                }
                let elements = checked_elements(rows, cols)?;
                Python::attach(|py| -> PyResult<_> {
                    let result = callable.bind(py).call1((
                        matrix_bytes(py, a)?,
                        a.nrows(),
                        a.ncols(),
                        transpose_a,
                        matrix_bytes(py, b)?,
                        b.nrows(),
                        b.ncols(),
                        transpose_b,
                    ))?;
                    let bytes = result.cast::<PyBytes>()?.as_bytes();
                    if bytes.len() != elements * size_of::<f32>() {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "PyTorch matrix product returned an invalid byte count",
                        ));
                    }
                    Ok(DMatrix::from_iterator(
                        rows,
                        cols,
                        bytes
                            .chunks_exact(4)
                            .map(|chunk| f64::from(f32::from_le_bytes(chunk.try_into().unwrap()))),
                    ))
                })
                .map_err(|error| format!("PyTorch matrix product failed: {error}"))?
            }
        };
        if !result.iter().all(|v| v.is_finite()) {
            return Err("non-finite GPU matrix product".into());
        }
        Ok(result)
    }
}

// nalgebra's native storage and the Python callback both use column-major order.
fn matrix_bytes<'py>(py: Python<'py>, matrix: &DMatrix<f64>) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, matrix.len() * size_of::<f32>(), |bytes| {
        for (chunk, &value) in bytes.chunks_exact_mut(4).zip(matrix.as_slice()) {
            chunk.copy_from_slice(&(value as f32).to_le_bytes());
        }
        Ok(())
    })
}

pub(super) fn add_weight_gradient(
    target: &mut DMatrix<f64>,
    input: &DMatrix<f64>,
    derivative: &DMatrix<f64>,
    step: f64,
    gpu: Option<&GpuBackend>,
) -> Result<(), String> {
    if let Some(gpu) = gpu {
        let gradient = gpu.product(derivative, false, input, true)?;
        target.zip_apply(&gradient, |weight, grad| *weight += step * grad);
    } else {
        target.gemm(step, derivative, &input.transpose(), 1.0);
    }
    Ok(())
}
