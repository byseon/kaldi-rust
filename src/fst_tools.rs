//! Kaldi's lexicon disambiguation loops and per-state stochasticity tests.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustfst::prelude::*;
use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt::Display;

fn invalid(err: impl Display) -> PyErr {
    PyValueError::new_err(err.to_string())
}

// OpenFst's Plus(LogWeight, LogWeight) takes the difference in float,
// evaluates LogPosExp and the subtraction in double, then rounds once.
pub(crate) fn log_plus(a: f32, b: f32) -> f32 {
    if a == f32::INFINITY || b == f32::INFINITY {
        a.min(b)
    } else {
        (f64::from(a.min(b)) - (-f64::from((a - b).abs())).exp().ln_1p()) as f32
    }
}

// OpenFst symbol tables can contain sparse keys and arbitrary byte strings.
// Keep them verbatim; none of these operations changes the meaning of a label.
pub(crate) const VECTOR_HEADER: &[u8] = b"\xd6\xfd\xb2\x7e\x06\0\0\0vector\x08\0\0\0standard";
const CONST_HEADER: &[u8] = b"\xd6\xfd\xb2\x7e\x05\0\0\0const\x08\0\0\0standard";

fn take<'a>(data: &mut &'a [u8], count: usize) -> PyResult<&'a [u8]> {
    let (value, rest) = data
        .split_at_checked(count)
        .ok_or_else(|| invalid("truncated OpenFst object"))?;
    *data = rest;
    Ok(value)
}

fn skip_string(data: &mut &[u8]) -> PyResult<()> {
    let len = i32::from_le_bytes(take(data, 4)?.try_into().unwrap());
    take(data, usize::try_from(len).map_err(invalid)?)?;
    Ok(())
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Symbols<'a> {
    pub(crate) input: &'a [u8],
    pub(crate) output: &'a [u8],
}

fn read_table<'a>(data: &mut &'a [u8]) -> PyResult<&'a [u8]> {
    let original = *data;
    if i32::from_le_bytes(take(data, 4)?.try_into().unwrap()) != 2_125_658_996 {
        return Err(invalid("invalid OpenFst symbol table"));
    }
    skip_string(data)?;
    take(data, 8)?;
    let size = i64::from_le_bytes(take(data, 8)?.try_into().unwrap());
    for _ in 0..usize::try_from(size).map_err(invalid)? {
        skip_string(data)?;
        take(data, 8)?;
    }
    Ok(&original[..original.len() - data.len()])
}

pub(crate) fn detached_tables(data: &[u8]) -> PyResult<(Cow<'_, [u8]>, Symbols<'_>)> {
    let prefix = [VECTOR_HEADER, CONST_HEADER]
        .into_iter()
        .find(|header| data.starts_with(header))
        .ok_or_else(|| invalid("expected a standard-arc vector or const FST"))?;
    let offset = prefix.len() + 4;
    let end = offset + 4 + 8 * 4;
    let mut body = data
        .get(end..)
        .ok_or_else(|| invalid("truncated OpenFst header"))?;
    let flags = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
    let mut tables = Symbols::default();
    if flags & 3 == 0 {
        return Ok((data.into(), tables));
    }
    if flags & 4 != 0 {
        return Err(invalid(
            "aligned OpenFst objects with embedded symbol tables are unsupported",
        ));
    }
    if flags & 1 != 0 {
        tables.input = read_table(&mut body)?;
    }
    if flags & 2 != 0 {
        tables.output = read_table(&mut body)?;
    }
    let mut bare = data[..end].to_vec();
    bare[offset..offset + 4].copy_from_slice(&(flags & !3).to_le_bytes());
    bare.extend_from_slice(body);
    Ok((bare.into(), tables))
}

pub(crate) fn load_vector(data: &[u8]) -> PyResult<(VectorFst<TropicalWeight>, Symbols<'_>)> {
    let (bare, tables) = detached_tables(data)?;
    let fst = if data.starts_with(VECTOR_HEADER) {
        VectorFst::load(&bare).map_err(invalid)?
    } else {
        fst_convert(ConstFst::<TropicalWeight>::load(&bare).map_err(invalid)?)
    };
    Ok((fst, tables))
}

pub(crate) fn save_vector(
    fst: &VectorFst<TropicalWeight>,
    tables: Symbols<'_>,
) -> PyResult<Vec<u8>> {
    let mut data = Vec::new();
    fst.store(&mut data).map_err(invalid)?;
    attach_symbols(&mut data, tables, VECTOR_HEADER.len());
    Ok(data)
}

fn attach_symbols(data: &mut Vec<u8>, tables: Symbols<'_>, type_header: usize) {
    let flags = u8::from(!tables.input.is_empty()) | (u8::from(!tables.output.is_empty()) << 1);
    if flags != 0 {
        data[type_header + 4] |= flags;
        data.splice(
            type_header + 40..type_header + 40,
            tables.input.iter().chain(tables.output).copied(),
        );
    }
}

#[pyfunction]
pub(crate) fn fst_arc_sort<'py>(
    py: Python<'py>,
    data: &[u8],
    input: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = py.detach(|| {
        let (mut fst, syms) = load_vector(data)?;
        // Current OpenFst compares the opposite label on ties. Two stable
        // sorts reproduce that ordering and preserve insertion order on ties
        // of both labels, including duplicate arcs with different weights.
        if input {
            tr_sort(&mut fst, OLabelCompare {});
            tr_sort(&mut fst, ILabelCompare {});
        } else {
            tr_sort(&mut fst, ILabelCompare {});
            tr_sort(&mut fst, OLabelCompare {});
        }
        let mut data = save_vector(&fst, syms)?;
        // OpenFst's vector writer leaves the header's optional arc count at 0.
        data[58..66].fill(0);
        Ok::<_, PyErr>(data)
    })?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
pub(crate) fn fst_convert_type<'py>(
    py: Python<'py>,
    data: &[u8],
    constant: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = py.detach(|| {
        let (fst, syms) = load_vector(data)?;
        if !constant {
            return save_vector(&fst, syms);
        }
        let mut out = Vec::new();
        ConstFst::<TropicalWeight>::from(fst)
            .store(&mut out)
            .map_err(invalid)?;
        attach_symbols(&mut out, syms, CONST_HEADER.len());
        Ok(out)
    })?;
    Ok(PyBytes::new(py, &bytes))
}

fn symbol_set(labels: &[i32]) -> PyResult<HashSet<Label>> {
    let set: HashSet<_> = labels.iter().map(|&label| label as Label).collect();
    if labels.iter().any(|&label| label <= 0) || set.len() != labels.len() {
        return Err(invalid(
            "disambiguation labels must be positive and unique on each side",
        ));
    }
    Ok(set)
}

#[pyfunction]
pub(crate) fn fst_add_self_loops(
    py: Python<'_>,
    data: &[u8],
    input_labels: Vec<i32>,
    output_labels: Vec<i32>,
) -> PyResult<Py<PyBytes>> {
    let output = py.detach(|| {
        if input_labels.len() != output_labels.len() {
            return Err(invalid(
                "input and output disambiguation lists have different lengths",
            ));
        }
        let input_set = symbol_set(&input_labels)?;
        let output_set = symbol_set(&output_labels)?;
        let (mut fst, tables) = load_vector(data)?;
        if input_labels.is_empty() {
            return Ok(data.to_vec());
        }
        for index in 0..fst.num_states() {
            let state = index as StateId;
            let mut needs_loop = fst.is_final(state).map_err(invalid)?;
            for tr in fst.get_trs(state).map_err(invalid)?.trs() {
                if input_set.contains(&tr.ilabel) || output_set.contains(&tr.olabel) {
                    return Err(invalid("a disambiguation label already occurs on an arc"));
                }
                needs_loop |= tr.olabel != 0;
            }
            if needs_loop {
                for (&input, &output) in input_labels.iter().zip(&output_labels) {
                    fst.add_tr(
                        state,
                        Tr::new(
                            input as Label,
                            output as Label,
                            TropicalWeight::one(),
                            state,
                        ),
                    )
                    .map_err(invalid)?;
                }
            }
        }
        save_vector(&fst, tables)
    })?;
    Ok(PyBytes::new(py, &output).unbind())
}

fn check_stochastic<F: ExpandedFst<TropicalWeight>>(
    fst: &F,
    log: bool,
    delta: f32,
) -> PyResult<(bool, f32, f32)> {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut ok = true;
    for state in fst.states_iter() {
        let mut weight = *fst
            .final_weight(state)
            .map_err(invalid)?
            .unwrap_or_else(TropicalWeight::zero)
            .value();
        for tr in fst.get_trs(state).map_err(invalid)?.trs() {
            let other = *tr.weight.value();
            weight = if log {
                log_plus(weight, other)
            } else {
                weight.min(other)
            };
        }
        min = min.min(weight);
        max = max.max(weight);
        ok &= weight.abs() <= delta;
    }
    if fst.num_states() == 0 {
        return Ok((true, 0.0, 0.0));
    }
    // Kaldi reports log extrema in probability order, tropical extrema in cost order.
    Ok(if log { (ok, max, min) } else { (ok, min, max) })
}

#[pyfunction]
fn fst_stochastic(
    py: Python<'_>,
    data: &[u8],
    log: bool,
    delta: f32,
) -> PyResult<(bool, f32, f32)> {
    py.detach(|| {
        if data.starts_with(VECTOR_HEADER) {
            let (bare, _) = detached_tables(data)?;
            check_stochastic(&VectorFst::load(&bare).map_err(invalid)?, log, delta)
        } else {
            check_stochastic(&ConstFst::load(data).map_err(invalid)?, log, delta)
        }
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fst_add_self_loops, module)?)?;
    module.add_function(wrap_pyfunction!(fst_stochastic, module)?)?;
    module.add_function(wrap_pyfunction!(fst_arc_sort, module)?)?;
    module.add_function(wrap_pyfunction!(fst_convert_type, module)?)?;
    Ok(())
}
