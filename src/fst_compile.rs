//! Compile text OpenFst standard arcs with external input, output and state symbols.
use crate::arpa::Symbols as TextSymbols;
use crate::fst_tools::{save_vector, Symbols};
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use rustfst::prelude::*;
use std::collections::HashMap;

fn table(path: &str) -> PyResult<Option<TextSymbols>> {
    if path.is_empty() {
        Ok(None)
    } else {
        TextSymbols::load(path).map(Some)
    }
}
fn symbol(text: &str, table: &Option<TextSymbols>) -> PyResult<u32> {
    match table {
        Some(t) => t
            .ids
            .get(text)
            .copied()
            .ok_or_else(|| invalid(format!("undefined symbol {text}"))),
        None => text
            .parse::<i32>()
            .ok()
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| invalid(format!("invalid integer label {text}"))),
    }
}
fn weight(text: &str) -> PyResult<f32> {
    let x = text.parse::<f32>().map_err(invalid)?;
    if x.is_nan() {
        return Err(invalid("NaN is not a valid weight"));
    }
    Ok(x)
}
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fst_compile(
    py: Python<'_>,
    text: &str,
    inputs: &str,
    outputs: &str,
    states: &str,
    acceptor: bool,
    keep_numbers: bool,
    keep_input: bool,
    keep_output: bool,
) -> PyResult<Py<PyBytes>> {
    let data = py.detach(|| {
        let itable = table(inputs)?;
        let otable = table(outputs)?;
        let stable = table(states)?;
        let mut fst = VectorFst::<TropicalWeight>::new();
        let mut state_ids = HashMap::new();
        let mut get_state = |symbol_text: &str| {
            let id = symbol(symbol_text, &stable)?;
            if keep_numbers {
                Ok::<u32, PyErr>(id)
            } else {
                let next = state_ids.len() as u32;
                Ok(*state_ids.entry(id).or_insert(next))
            }
        };
        for (i, line) in text.lines().enumerate() {
            let mut fields = line.split_ascii_whitespace();
            let Some(first) = fields.next() else { continue };
            let mut read_row = || {
                let s = get_state(first)?;
                let add_state = |fst: &mut VectorFst<TropicalWeight>, id: u32| {
                    let need = (id as usize + 1).saturating_sub(fst.num_states());
                    if need != 0 {
                        fst.add_states(need);
                    }
                };
                add_state(&mut fst, s);
                if fst.start().is_none() {
                    fst.set_start(s).map_err(invalid)?;
                }
                match (fields.next(), fields.next()) {
                    (last, None) => {
                        let w = last.map(weight).transpose()?.unwrap_or(0.);
                        fst.set_final(s, w).map_err(invalid)?;
                    }
                    (Some(to), Some(label)) => {
                        let dest = get_state(to)?;
                        let ilabel = symbol(label, &itable)?;
                        let olabel = if acceptor {
                            ilabel
                        } else {
                            symbol(
                                fields
                                    .next()
                                    .ok_or_else(|| invalid("missing output label"))?,
                                &otable,
                            )?
                        };
                        let w = fields.next().map(weight).transpose()?.unwrap_or(0.);
                        if fields.next().is_some() {
                            return Err(invalid("extra arc columns"));
                        }
                        add_state(&mut fst, dest);
                        fst.add_tr(s, Tr::new(ilabel, olabel, w, dest))
                            .map_err(invalid)?;
                    }
                    _ => unreachable!(),
                }
                Ok::<(), PyErr>(())
            };
            read_row().map_err(|e| invalid(format!("FST line {}: {e}", i + 1)))?;
        }
        let encode = |table: &Option<TextSymbols>, name: &str, keep: bool| {
            if let (true, Some(table)) = (keep, table) {
                table.binary(name)
            } else {
                Ok(Vec::new())
            }
        };
        let input = encode(&itable, inputs, keep_input)?;
        let output = encode(&otable, outputs, keep_output)?;
        save_vector(
            &fst,
            Symbols {
                input: &input,
                output: &output,
            },
        )
    })?;
    Ok(PyBytes::new(py, &data).unbind())
}
