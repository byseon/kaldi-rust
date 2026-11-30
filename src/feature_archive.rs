//! Feature matrix table primitives and speaker CMVN accumulation.
pub(crate) mod codec;
use codec::{Header, Matrix};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn _feature_payload_size(header: &[u8]) -> PyResult<usize> {
    Header::parse(header)
        .map(|h| h.payload_size)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn _feature_shape(object: &[u8]) -> PyResult<(usize, usize)> {
    Header::parse(object)
        .map(|h| (h.rows, h.cols))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn _decode_feature_matrix(py: Python<'_>, object: &[u8]) -> PyResult<Vec<Vec<f64>>> {
    py.detach(|| codec::decode(object).map(Matrix::into_rows))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn _encode_feature_matrix(
    py: Python<'_>,
    rows: Vec<Vec<f64>>,
    compress: bool,
    double_precision: bool,
    method: u8,
) -> PyResult<Vec<u8>> {
    py.detach(|| Matrix::from_rows(rows)?.encode(compress, double_precision, method))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn _copy_feature_matrix(
    py: Python<'_>,
    object: &[u8],
    compress: bool,
    method: u8,
) -> PyResult<(usize, Vec<u8>)> {
    py.detach(|| {
        let matrix = codec::decode(object)?;
        Ok((matrix.rows, matrix.encode(compress, false, method)?))
    })
    .map_err(|e: String| PyValueError::new_err(e))
}

#[pyclass]
struct _CmvnAccumulator {
    sums: Vec<f64>,
    squares: Vec<f64>,
    frames: u64,
}

#[pymethods]
impl _CmvnAccumulator {
    #[new]
    fn new() -> Self {
        Self {
            sums: vec![],
            squares: vec![],
            frames: 0,
        }
    }

    fn accumulate(&mut self, py: Python<'_>, object: &[u8]) -> PyResult<()> {
        py.detach(|| {
            let matrix = codec::decode(object)?;
            if matrix.rows == 0 {
                return Ok(());
            }
            if self.sums.is_empty() {
                self.sums.resize(matrix.cols, 0.0);
                self.squares.resize(matrix.cols, 0.0);
            }
            if matrix.cols != self.sums.len() {
                return Err("inconsistent feature dimension for speaker".to_owned());
            }
            for row in matrix.data.chunks_exact(matrix.cols) {
                for (col, &v) in row.iter().enumerate() {
                    // Upstream accumulates BaseFloat products into double sums.
                    let v = v as f32;
                    self.sums[col] += f64::from(v);
                    self.squares[col] += f64::from(v * v);
                }
            }
            self.frames += matrix.rows as u64;
            Ok(())
        })
        .map_err(PyValueError::new_err)
    }

    fn stats(&self) -> Vec<Vec<f64>> {
        let mut sums = self.sums.clone();
        let mut squares = self.squares.clone();
        sums.push(self.frames as f64);
        squares.push(0.0);
        vec![sums, squares]
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_feature_payload_size, module)?)?;
    module.add_function(wrap_pyfunction!(_feature_shape, module)?)?;
    module.add_function(wrap_pyfunction!(_decode_feature_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(_encode_feature_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(_copy_feature_matrix, module)?)?;
    module.add_class::<_CmvnAccumulator>()
}
