//! Frame selection, concatenation, and shifted-delta cepstra for Kaldi feature tables.
//! Ported from Kaldi featbin, bin/copy-matrix.cc, and feat/feature-functions.cc.
//! Copyright 2009-2011 Microsoft Corporation, Karel Vesely, Petr Motlicek;
//! 2012 Korbinian Riedhammer; 2013 Brno University of Technology (Karel Vesely);
//! 2012-2015 Johns Hopkins University (Daniel Povey); 2014 IMSL, PKU-HKUST
//! (Wei Shi); 2015 Tom Ko. Licensed under Apache-2.0.
//! See licenses/Kaldi-COPYING.txt.
use crate::feature_archive::codec::{decode, Matrix};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn output(rows: usize, cols: usize) -> Result<Matrix, String> {
    if rows > i32::MAX as usize || cols > i32::MAX as usize {
        return Err("feature dimensions exceed Kaldi int32 range".into());
    }
    let count = rows.checked_mul(cols).ok_or("matrix size overflow")?;
    let mut data = Vec::new();
    data.try_reserve_exact(count)
        .map_err(|_| "cannot allocate output feature matrix")?;
    Ok(Matrix { rows, cols, data })
}

fn row(m: &Matrix, r: usize) -> &[f64] {
    &m.data[r * m.cols..(r + 1) * m.cols]
}

#[pyfunction]
fn _copy_matrix(data: &[u8], scale: f32, transform: &str, power: f32) -> PyResult<Vec<u8>> {
    let mut m = decode(data).map_err(PyValueError::new_err)?;
    for frame in m.data.chunks_mut(m.cols.max(1)) {
        for x in frame.iter_mut() {
            let value = (*x as f32) * scale;
            *x = f64::from(match transform {
                "log" => (if value < 1.0e-20 { 1.0e-20 } else { value }).ln(),
                "exp" => value.exp(),
                "softmax" | "copy" => value,
                _ => return Err(PyValueError::new_err("unknown copy-matrix transform")),
            });
        }
        if transform == "softmax" {
            let max = frame.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
            let mut sum = 0.0f32;
            for x in frame.iter_mut() {
                let v = (*x as f32 - max).exp();
                *x = f64::from(v);
                sum += v;
            }
            let inv_sum = sum.recip();
            for x in frame.iter_mut() {
                *x = f64::from(*x as f32 * inv_sum);
            }
        }
        if power != 1.0 {
            for x in frame.iter_mut() {
                *x = f64::from((*x as f32).powf(power));
            }
        }
    }
    m.encode(false, false, 1).map_err(PyValueError::new_err)
}

#[pyfunction]
fn _select_feats(data: &[u8], columns: Vec<usize>) -> PyResult<Vec<u8>> {
    let m = decode(data).map_err(PyValueError::new_err)?;
    if columns.is_empty() || columns.iter().any(|&c| c >= m.cols) {
        return Err(PyValueError::new_err("invalid feature column selection"));
    }
    let mut out = output(m.rows, columns.len()).map_err(PyValueError::new_err)?;
    for frame in m.data.chunks_exact(m.cols) {
        out.data.extend(columns.iter().map(|&c| frame[c]));
    }
    out.encode(false, false, 1).map_err(PyValueError::new_err)
}

#[pyfunction]
fn _shift_feats(data: &[u8], shift: i32) -> PyResult<Vec<u8>> {
    let m = decode(data).map_err(PyValueError::new_err)?;
    if m.rows == 0 {
        return Err(PyValueError::new_err("cannot shift empty features"));
    }
    let mut out = output(m.rows, m.cols).map_err(PyValueError::new_err)?;
    for r in 0..m.rows {
        let source = (r as i64 - i64::from(shift)).clamp(0, m.rows as i64 - 1);
        out.data.extend_from_slice(row(&m, source as usize));
    }
    out.encode(false, false, 1).map_err(PyValueError::new_err)
}

#[pyfunction]
fn _subsample_feats(data: &[u8], n: i32, offset: usize) -> PyResult<Option<Vec<u8>>> {
    let m = decode(data).map_err(PyValueError::new_err)?;
    let rows = if n < 0 {
        m.rows
            .checked_mul(n.unsigned_abs() as usize)
            .ok_or_else(|| PyValueError::new_err("repeat count overflow"))?
    } else if n == 0 {
        return Err(PyValueError::new_err("subsampling factor must be nonzero"));
    } else if offset >= m.rows {
        return Ok(None);
    } else {
        (m.rows - offset).div_ceil(n as usize)
    };
    let mut out = output(rows, m.cols).map_err(PyValueError::new_err)?;
    for r in 0..rows {
        let source = if n < 0 {
            r / n.unsigned_abs() as usize
        } else {
            offset + r * n as usize
        };
        out.data.extend_from_slice(row(&m, source));
    }
    out.encode(false, false, 1)
        .map(Some)
        .map_err(PyValueError::new_err)
}

fn matrices(objects: Vec<Bound<'_, PyBytes>>) -> PyResult<Vec<Matrix>> {
    if objects.len() < 2 {
        return Err(PyValueError::new_err(
            "expected at least two input matrices",
        ));
    }
    objects
        .into_iter()
        .map(|data| decode(data.as_bytes()).map_err(PyValueError::new_err))
        .collect()
}

#[pyfunction]
fn _paste_feats(objects: Vec<Bound<'_, PyBytes>>, tolerance: i32) -> PyResult<Option<Vec<u8>>> {
    let inputs = matrices(objects)?;
    let rows = inputs.iter().map(|m| m.rows).min().unwrap();
    if rows == 0
        || inputs
            .iter()
            .any(|m| (m.rows - rows) as i64 > i64::from(tolerance))
    {
        return Ok(None);
    }
    let cols = inputs.iter().map(|m| m.cols).sum();
    let mut out = output(rows, cols).map_err(PyValueError::new_err)?;
    for r in 0..rows {
        for m in &inputs {
            out.data.extend_from_slice(row(m, r));
        }
    }
    out.encode(false, false, 1)
        .map(Some)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn _concat_feats(objects: Vec<Bound<'_, PyBytes>>) -> PyResult<Vec<u8>> {
    let inputs = matrices(objects)?;
    let cols = inputs[0].cols;
    if inputs.iter().any(|m| m.cols != cols) {
        return Err(PyValueError::new_err("feature dimensions differ"));
    }
    let mut out =
        output(inputs.iter().map(|m| m.rows).sum(), cols).map_err(PyValueError::new_err)?;
    for m in inputs {
        out.data.extend(m.data);
    }
    out.encode(false, false, 1).map_err(PyValueError::new_err)
}

#[pyfunction]
fn _shifted_deltas(
    py: Python<'_>,
    data: &[u8],
    window: i32,
    blocks: u32,
    shift: i32,
    truncate: usize,
) -> PyResult<Vec<u8>> {
    py.detach(|| {
        let m = decode(data)?;
        if !(1..1000).contains(&window) || truncate > m.cols {
            return Err("invalid delta window or truncation dimension".into());
        }
        let dim = if truncate == 0 { m.cols } else { truncate };
        let mut out = output(m.rows, dim * (blocks as usize + 1))?;
        let norm: f32 = (-window..=window).map(|j| (j * j) as f32).sum();
        let weights: Vec<_> = (-window..=window)
            .filter(|&j| j != 0)
            .map(|j| (j, j as f32 * norm.recip()))
            .collect();
        let mut delta = vec![0.0f32; dim];
        for r in 0..m.rows {
            out.data
                .extend(row(&m, r)[..dim].iter().map(|&v| f64::from(0.0 + v as f32)));
            for block in 0..blocks {
                let center = r as i64 + i64::from(block) * i64::from(shift);
                delta.fill(0.0);
                for &(j, weight) in &weights {
                    let source = (center + i64::from(j)).clamp(0, m.rows as i64 - 1);
                    for (dst, &src) in delta.iter_mut().zip(row(&m, source as usize)) {
                        *dst = weight.mul_add(src as f32, *dst);
                    }
                }
                out.data.extend(delta.iter().copied().map(f64::from));
            }
        }
        out.encode(false, false, 1)
    })
    .map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_copy_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(_select_feats, m)?)?;
    m.add_function(wrap_pyfunction!(_shift_feats, m)?)?;
    m.add_function(wrap_pyfunction!(_subsample_feats, m)?)?;
    m.add_function(wrap_pyfunction!(_paste_feats, m)?)?;
    m.add_function(wrap_pyfunction!(_concat_feats, m)?)?;
    m.add_function(wrap_pyfunction!(_shifted_deltas, m)?)
}
