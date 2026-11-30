//! In-process construction of a static HCLG, using the same primitives as the
//! command-line recipe. Release large intermediate graphs between operations.
use crate::determinize_star::fst_determinize_star;
use crate::fst_tools::{fst_arc_sort, fst_convert_type};
use crate::graph_eps::fst_rm_eps_local;
use crate::graph_tools::{
    fst_minimize_encoded, fst_push_special, fst_remove_symbols, fst_table_compose, tree_info,
};
use crate::train_graph::hmm_graph_tools::{
    add_hmm_self_loops, fst_compose_context, make_h_transducer,
};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

const DELTA: f32 = 1.0 / 1024.0;

/// Compile a static HCLG from L_disambig.fst, G.fst, tree and final.mdl bytes.
/// Pass phone disambiguation IDs from phones/disambig.int. Returns a ConstFst
/// with transition IDs on its input and word IDs on its output.
#[pyfunction(signature = (lexicon, grammar, tree, model, disambiguation_symbols, *, transition_scale=1.0, self_loop_scale=0.1))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_hclg<'py>(
    py: Python<'py>,
    lexicon: &[u8],
    grammar: &[u8],
    tree: &[u8],
    model: &[u8],
    disambiguation_symbols: Vec<i32>,
    transition_scale: f32,
    self_loop_scale: f32,
) -> PyResult<Bound<'py, PyBytes>> {
    let (_, width, central) = tree_info(tree)?;
    let mut graph = fst_table_compose(py, lexicon, grammar, true, "sequence")?;
    graph = fst_determinize_star(py, graph.as_bytes(), true, DELTA, -1)?.into_bound(py);
    graph = fst_minimize_encoded(py, graph.as_bytes(), DELTA)?;
    graph = fst_push_special(py, graph.as_bytes(), DELTA)?;
    let (context, windows, _) = fst_compose_context(
        py,
        graph.as_bytes(),
        disambiguation_symbols,
        width,
        central,
        true,
        -1,
    )?;
    drop(graph);
    let clg = fst_arc_sort(py, context.bind(py).as_bytes(), true)?;
    drop(context);
    let (h, transition_symbols) = make_h_transducer(
        py,
        windows.bind(py).as_bytes(),
        tree,
        model,
        transition_scale,
        -1,
    )?;
    drop(windows);
    let mut graph = fst_table_compose(py, h.bind(py).as_bytes(), clg.as_bytes(), true, "sequence")?;
    drop(h);
    drop(clg);
    graph = fst_determinize_star(py, graph.as_bytes(), true, DELTA, -1)?.into_bound(py);
    graph = fst_remove_symbols(
        py,
        graph.as_bytes(),
        transition_symbols.into_iter().collect(),
        false,
        false,
        None,
    )?;
    graph = fst_rm_eps_local(py, graph.as_bytes(), false, true)?;
    graph = fst_minimize_encoded(py, graph.as_bytes(), DELTA)?;
    graph = add_hmm_self_loops(
        py,
        graph.as_bytes(),
        model,
        Vec::new(),
        self_loop_scale,
        true,
    )?
    .into_bound(py);
    fst_convert_type(py, graph.as_bytes(), true)
}
