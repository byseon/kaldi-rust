//! Standalone operations used to compile a decoding graph with mkgraph.sh.
#[path = "fst_minimize.rs"]
mod fst_minimize;
use crate::fst_tools::{load_vector, save_vector, Symbols};
use crate::train_graph_model::Tree;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use rustfst::algorithms::compose::{compose_with_config, ComposeConfig, ComposeFilterEnum};
use rustfst::fst_properties::FstProperties;
use rustfst::prelude::*;

type Vector = VectorFst<TropicalWeight>;
use std::collections::HashSet;

fn invalid(err: impl ToString) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[pyfunction]
pub(crate) fn tree_info(tree: &[u8]) -> PyResult<(usize, usize, usize)> {
    let tree = Tree::read(tree)?;
    let pdfs = tree.possible_pdfs(&[]).last().map_or(0, |n| n + 1);
    Ok((pdfs, tree.width, tree.central))
}

#[pyfunction]
pub(crate) fn fst_remove_symbols<'py>(
    py: Python<'py>,
    data: &[u8],
    labels: HashSet<u32>,
    output: bool,
    remove: bool,
    penalty: Option<f32>,
) -> PyResult<Bound<'py, PyBytes>> {
    if remove && penalty.is_some() {
        return Err(invalid("remove-arcs and penalty are mutually exclusive"));
    }
    let bytes = py.detach(|| {
        let (mut fst, symbols) = load_vector(data)?;
        for s in 0..fst.num_states() as StateId {
            for mut tr in fst.pop_trs(s).map_err(invalid)? {
                let label = if output {
                    &mut tr.olabel
                } else {
                    &mut tr.ilabel
                };
                if labels.contains(label) {
                    if remove {
                        continue;
                    }
                    if let Some(p) = penalty {
                        tr.weight = TropicalWeight::new(*tr.weight.value() + p);
                    } else {
                        *label = 0;
                    }
                }
                fst.add_tr(s, tr).map_err(invalid)?;
            }
        }
        if remove {
            connect(&mut fst).map_err(invalid)?;
        }
        save_vector(&fst, symbols)
    })?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
pub(crate) fn fst_minimize_encoded<'py>(
    py: Python<'py>,
    data: &[u8],
    delta: f32,
) -> PyResult<Bound<'py, PyBytes>> {
    if !delta.is_finite() || delta <= 0. {
        return Err(invalid("expected a positive delta"));
    }
    let bytes = py.detach(|| {
        let (mut fst, symbols) = load_vector(data)?;
        tr_map(&mut fst, &QuantizeMapper::new(delta)).map_err(invalid)?;
        let encoding = fst_minimize::encode(&mut fst)?;
        // A dead cycle must not select the cyclic algorithm for a trimmed DAG.
        connect(&mut fst).map_err(invalid)?;
        let deterministic = fst
            .compute_and_update_properties(FstProperties::I_DETERMINISTIC)
            .map_err(invalid)?
            .contains(FstProperties::I_DETERMINISTIC);
        let acyclic = fst
            .compute_and_update_properties(FstProperties::ACYCLIC)
            .map_err(invalid)?
            .contains(FstProperties::ACYCLIC);
        if acyclic && deterministic {
            acceptor_minimize(&mut fst, true).map_err(invalid)?;
        } else {
            fst_minimize::cyclic_minimize(&mut fst)?;
        }
        fst_minimize::decode(&mut fst, &encoding)?;
        save_vector(&fst, symbols)
    })?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
pub(crate) fn fst_table_compose<'py>(
    py: Python<'py>,
    left: &[u8],
    right: &[u8],
    trim: bool,
    filter: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let compose_filter = match filter {
        "sequence" => ComposeFilterEnum::SequenceFilter,
        "alt_sequence" => ComposeFilterEnum::AltSequenceFilter,
        "match" => ComposeFilterEnum::MatchFilter,
        "auto" => ComposeFilterEnum::AutoFilter,
        _ => return Err(invalid("unknown composition filter")),
    };
    let bytes = py.detach(|| {
        let (mut a, sa) = load_vector(left)?;
        let (mut b, sb) = load_vector(right)?;
        tr_sort(&mut a, OLabelCompare {});
        tr_sort(&mut b, ILabelCompare {});
        let config = ComposeConfig {
            compose_filter,
            connect: trim,
            ..Default::default()
        };
        let out: VectorFst<TropicalWeight> =
            compose_with_config::<_, Vector, Vector, _, _, _>(&a, &b, config).map_err(invalid)?;
        save_vector(
            &out,
            Symbols {
                input: sa.input,
                output: sb.output,
            },
        )
    })?;
    Ok(PyBytes::new(py, &bytes))
}

/// Find the positive right eigenvector of the probability matrix, including
/// final-to-start edges. Its log potentials equalize outgoing probability mass.
#[pyfunction]
pub(crate) fn fst_push_special<'py>(
    py: Python<'py>,
    data: &[u8],
    delta: f32,
) -> PyResult<Bound<'py, PyBytes>> {
    if !delta.is_finite() || delta <= 0. {
        return Err(invalid("expected a positive delta"));
    }
    let bytes = py.detach(|| {
        let (mut fst, symbols) = load_vector(data)?;
        let Some(start) = fst.start() else {
            return save_vector(&fst, symbols);
        };
        let n = fst.num_states();
        let mut offsets = vec![0];
        let mut edges = Vec::new();
        for s in 0..n as StateId {
            for tr in fst.get_trs(s).map_err(invalid)?.trs() {
                edges.push((tr.nextstate, f64::from((-tr.weight.value()).exp())));
            }
            if let Some(w) = fst.final_weight(s).map_err(invalid)? {
                edges.push((start, f64::from((-w.value()).exp())));
            }
            offsets.push(edges.len());
        }
        let mut occ = vec![1. / (n as f64).sqrt(); n];
        let mut next = vec![0.; n];
        let product = |i: usize, x: &[f64]| -> f64 {
            edges[offsets[i]..offsets[i + 1]]
                .iter()
                .map(|&(d, p)| p * x[d as usize])
                .sum()
        };
        for iteration in 0..200 {
            for (i, y) in next.iter_mut().enumerate() {
                *y = 0.1 * occ[i] + product(i, &occ);
            }
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 0. || !norm.is_finite() {
                return Err(invalid("invalid probability matrix"));
            }
            for y in &mut next {
                *y /= norm;
            }
            std::mem::swap(&mut occ, &mut next);
            if iteration > 0 && iteration % 5 == 0 {
                let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
                for i in 0..n {
                    let mass = product(i, &occ) / occ[i];
                    lo = lo.min(mass);
                    hi = hi.max(mass);
                }
                if (hi / lo).ln() <= f64::from(delta) {
                    break;
                }
            }
        }
        for value in &mut occ {
            *value = -value.ln();
        }
        for s in 0..n as StateId {
            for mut tr in fst.pop_trs(s).map_err(invalid)? {
                let w =
                    f64::from(*tr.weight.value()) + occ[tr.nextstate as usize] - occ[s as usize];
                tr.weight = TropicalWeight::new(w as f32);
                fst.add_tr(s, tr).map_err(invalid)?;
            }
            if let Some(w) = fst.final_weight(s).map_err(invalid)? {
                fst.set_final(
                    s,
                    *w.value() + (occ[start as usize] - occ[s as usize]) as f32,
                )
                .map_err(invalid)?;
            }
        }
        save_vector(&fst, symbols)
    })?;
    Ok(PyBytes::new(py, &bytes))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(tree_info, module)?)?;
    module.add_function(wrap_pyfunction!(fst_remove_symbols, module)?)?;
    module.add_function(wrap_pyfunction!(fst_minimize_encoded, module)?)?;
    module.add_function(wrap_pyfunction!(fst_table_compose, module)?)?;
    module.add_function(wrap_pyfunction!(fst_push_special, module)?)?;
    Ok(())
}
