mod matrix;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io;
use std::path::PathBuf;

fn python_error(error: io::Error) -> PyErr {
    match error.kind() {
        io::ErrorKind::InvalidData => PyValueError::new_err(error.to_string()),
        io::ErrorKind::UnexpectedEof => PyValueError::new_err("truncated Kaldi matrix"),
        _ => error.into(),
    }
}

/// Read a standalone little-endian Kaldi FM or DM matrix into a list of rows.
#[pyfunction]
fn read_matrix(py: Python<'_>, path: PathBuf) -> PyResult<Vec<Vec<f64>>> {
    py.detach(|| matrix::read(&path)).map_err(python_error)
}

/// Write a rectangular sequence of rows as a standalone Kaldi binary matrix.
///
/// The default FM encoding rounds each value to float32. Set double_precision=True
/// to preserve Python float precision using Kaldi's DM encoding.
#[pyfunction(signature = (path, rows, *, double_precision=false))]
fn write_matrix(
    py: Python<'_>,
    path: PathBuf,
    rows: Vec<Vec<f64>>,
    double_precision: bool,
) -> PyResult<()> {
    py.detach(|| matrix::write(&path, &rows, double_precision))
        .map_err(python_error)
}

#[pymodule]
fn kaldi_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(read_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(write_matrix, module)?)?;
    Ok(())
}
