//! Kaldi FV/DV and integer-vector operations. Adapted from src/bin/copy-vector.cc,
//! copy-int-vector.cc, vector-scale.cc and vector-sum.cc under Apache-2.0.
//! Copyright 2009-2012 Microsoft Corporation, 2014 Vimal Manohar,
//! 2012-2018 Johns Hopkins University (Daniel Povey). See licenses/Kaldi-COPYING.txt.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::fmt::Write;

#[pyclass]
struct _FloatVector {
    data: Vec<f32>,
}

#[pymethods]
impl _FloatVector {
    #[new]
    fn new(data: Vec<f32>) -> Self {
        Self { data }
    }

    #[staticmethod]
    fn from_payload(payload: &[u8], width: usize) -> PyResult<Self> {
        let data = match width {
            4 if payload.len().is_multiple_of(4) => payload
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect(),
            8 if payload.len().is_multiple_of(8) => payload
                .chunks_exact(8)
                .map(|v| f64::from_le_bytes(v.try_into().unwrap()) as f32)
                .collect(),
            _ => return Err(PyValueError::new_err("invalid vector payload")),
        };
        Ok(Self { data })
    }

    fn values(&self) -> Vec<f32> {
        self.data.clone()
    }

    fn binary(&self) -> Vec<u8> {
        let mut out = b"\0BFV \x04".to_vec();
        out.extend((self.data.len() as i32).to_le_bytes());
        for v in &self.data {
            out.extend(v.to_le_bytes());
        }
        out
    }

    fn resize_scale(&mut self, dim: i32, scale: f32) -> PyResult<()> {
        if dim >= 0 {
            self.data
                .try_reserve((dim as usize).saturating_sub(self.data.len()))
                .map_err(|_| PyValueError::new_err("cannot allocate resized vector"))?;
            self.data.resize(dim as usize, 0.0);
        }
        if scale != 1.0 {
            for v in &mut self.data {
                *v *= scale;
            }
        }
        Ok(())
    }

    fn add(&mut self, other: &_FloatVector, grow: bool) -> bool {
        if grow && self.data.len() < other.data.len() {
            self.data.resize(other.data.len(), 0.0);
        }
        if self.data.len() != other.data.len() {
            return false;
        }
        for (dst, &src) in self.data.iter_mut().zip(&other.data) {
            *dst += src;
        }
        true
    }
}

/// Kaldi's reduction of a table to a single vector uses double precision.
#[pyclass]
struct _VectorAccumulator {
    sum: Vec<f64>,
    count: usize,
}

#[pymethods]
impl _VectorAccumulator {
    #[new]
    fn new() -> Self {
        Self {
            sum: Vec::new(),
            count: 0,
        }
    }

    fn accumulate(&mut self, vector: &_FloatVector) -> bool {
        if vector.data.is_empty() {
            return false;
        }
        if self.sum.is_empty() {
            self.sum.resize(vector.data.len(), 0.0);
        }
        if self.sum.len() != vector.data.len() {
            return false;
        }
        for (dst, &v) in self.sum.iter_mut().zip(&vector.data) {
            *dst += f64::from(v);
        }
        self.count += 1;
        true
    }

    fn result(&self, average: bool) -> _FloatVector {
        let scale = if self.count > 0 && average {
            1.0 / self.count as f64
        } else {
            1.0
        };
        _FloatVector::new(self.sum.iter().map(|v| (v * scale) as f32).collect())
    }
}

#[pyfunction]
fn _integer_vector_bytes(values: Vec<i32>, table: bool, text: bool) -> PyResult<Vec<u8>> {
    let len = i32::try_from(values.len()).map_err(|_| PyValueError::new_err("vector too long"))?;
    if text {
        let mut out = if table {
            String::new()
        } else {
            "[ ".to_owned()
        };
        for value in values {
            write!(out, "{value} ").unwrap();
        }
        if !table {
            out.push(']');
        }
        out.push('\n');
        return Ok(out.into_bytes());
    }
    let mut out = b"\0B\x04".to_vec();
    out.extend(len.to_le_bytes());
    for value in values {
        if table {
            out.push(4); // Int32VectorHolder writes each integer as a basic type.
        }
        out.extend(value.to_le_bytes());
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<_FloatVector>()?;
    m.add_class::<_VectorAccumulator>()?;
    m.add_function(wrap_pyfunction!(_integer_vector_bytes, m)?)
}
