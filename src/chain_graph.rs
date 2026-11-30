//! Kaldi chain/chain-den-graph.cc (Johns Hopkins University, Daniel Povey).
//! Modified for the Rust port. See licenses/Kaldi-COPYING.txt.
use crate::fst_print::fst_project;
use crate::fst_tools::{load_vector, save_vector, Symbols};
use crate::fst_validation::fst_rm_epsilon;
use crate::gmm::BinaryModel;
use crate::graph_eps::fst_rm_eps_local;
use crate::graph_tools::{fst_minimize_encoded, fst_push_special, fst_table_compose, tree_info};
use crate::train_graph::hmm_graph_tools::{
    add_hmm_self_loops, fst_compose_context, make_h_transducer,
};
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustfst::prelude::*;
fn reverse_fst(bytes: &[u8]) -> PyResult<Vec<u8>> {
    let (graph, symbols) = load_vector(bytes)?;
    let reversed: VectorFst<TropicalWeight> = reverse(&graph).map_err(invalid)?;
    save_vector(&reversed, symbols)
}

#[pyfunction]
pub(crate) fn build_chain_den_fst<'py>(
    py: Python<'py>,
    phone_lm: &[u8],
    tree: &[u8],
    model: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let (_, width, central) = tree_info(tree)?;
    let (context, windows, _) =
        fst_compose_context(py, phone_lm, vec![], width, central, true, -1)?;
    let context = fst_project(py, context.bind(py).as_bytes(), false)?;
    let (hmm, disambig) = make_h_transducer(py, windows.bind(py).as_bytes(), tree, model, 1.0, -1)?;
    if !disambig.is_empty() {
        return Err(invalid("unexpected disambiguation symbol in chain graph"));
    }
    let composed = fst_table_compose(
        py,
        hmm.bind(py).as_bytes(),
        context.bind(py).as_bytes(),
        true,
        "sequence",
    )?;
    let looped = add_hmm_self_loops(py, composed.as_bytes(), model, vec![], 1., true)?;
    let looped = looped.bind(py).as_bytes();
    let remapped = py.detach(|| {
        let raw = model
            .strip_prefix(b"\0B")
            .ok_or_else(|| invalid("expected Kaldi transition model"))?;
        let transitions = BinaryModel(raw).transitions(0., 0.)?;
        let (mut graph, _) = load_vector(looped)?;
        for s in 0..graph.num_states() as u32 {
            for mut arc in graph.pop_trs(s).map_err(invalid)? {
                if arc.ilabel > 0 {
                    arc.ilabel = transitions
                        .get(arc.ilabel as usize - 1)
                        .ok_or_else(|| invalid("invalid transition ID"))?
                        .pdf as u32
                        + 1;
                }
                arc.olabel = arc.ilabel;
                graph.add_tr(s, arc).map_err(invalid)?;
            }
        }
        save_vector(&graph, Symbols::default())
    })?;
    let local = fst_rm_eps_local(py, &remapped, false, true)?;
    let mut graph = fst_rm_epsilon(py, local.as_bytes())?.into_bound(py);
    let delta = 1.0 / 1024.0;
    for _ in 0..3 {
        for _ in 0..2 {
            let rev = reverse_fst(graph.as_bytes())?;
            graph = fst_push_special(py, &rev, delta * 0.01)?;
            graph = fst_minimize_encoded(py, graph.as_bytes(), delta * 10.)?;
        }
    }
    graph = fst_rm_epsilon(py, graph.as_bytes())?.into_bound(py);
    graph = fst_push_special(py, graph.as_bytes(), delta * 0.01)?;
    let (mut graph, symbols) = load_vector(graph.as_bytes())?;
    let mut degree = vec![0usize; graph.num_states()];
    for s in graph.states_iter() {
        for arc in graph.get_trs(s).map_err(invalid)?.trs() {
            degree[s as usize] += 1;
            degree[arc.nextstate as usize] += 1;
        }
    }
    let mut states: Vec<_> = graph.states_iter().collect();
    states.sort_by_key(|&s| (std::cmp::Reverse(degree[s as usize]), s));
    let mut order = vec![0; states.len()];
    for (i, &s) in states.iter().enumerate() {
        order[s as usize] = i as u32;
    }
    state_sort(&mut graph, &order).map_err(invalid)?;
    Ok(PyBytes::new(py, &save_vector(&graph, symbols)?))
}

type DenParts = (usize, usize, Vec<(usize, usize, usize, f64)>, Vec<f64>);

/// Convert an OpenFst pdf+1 acceptor to log probabilities for ChainGraph.
#[pyfunction]
pub(crate) fn chain_denominator_parts(data: &[u8], num_pdfs: usize) -> PyResult<DenParts> {
    let (graph, _) = load_vector(data)?;
    let start = graph
        .start()
        .ok_or_else(|| invalid("empty denominator graph"))?;
    let mut finals = Vec::with_capacity(graph.num_states());
    let mut edges = Vec::new();
    for s in graph.states_iter() {
        finals.push(
            graph
                .final_weight(s)
                .map_err(invalid)?
                .map_or(f64::NEG_INFINITY, |w| -f64::from(*w.value())),
        );
        for tr in graph.get_trs(s).map_err(invalid)?.trs() {
            if tr.ilabel == 0 || tr.ilabel != tr.olabel || tr.ilabel as usize > num_pdfs {
                return Err(invalid(
                    "expected epsilon-free denominator with matching pdf+1 labels",
                ));
            }
            edges.push((
                s as usize,
                tr.nextstate as usize,
                tr.ilabel as usize - 1,
                -f64::from(*tr.weight.value()),
            ));
        }
    }
    Ok((graph.num_states(), start as usize, edges, finals))
}

/// Kaldi GetNormalizationFst uses the denominator's average initial state
/// occupancies and permits each original state to end a training sequence.
#[pyfunction]
pub(crate) fn chain_normalization_fst<'py>(
    py: Python<'py>,
    data: &[u8],
    num_pdfs: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = py.detach(|| {
        let (states, start, arcs, finals) = chain_denominator_parts(data, num_pdfs)?;
        let den = crate::chain_objective::ChainGraph::kaldi_denominator(
            states, num_pdfs, arcs, start, finals, 0.,
        )
        .map_err(invalid)?;
        let (mut fst, symbols) = load_vector(data)?;
        let new_start = fst.add_state();
        for (s, &log_prob) in den
            .denominator_initial()
            .map_err(invalid)?
            .iter()
            .enumerate()
        {
            let prob = log_prob.exp() as f32;
            if prob <= 0. {
                return Err(invalid(
                    "unreachable denominator state in normalization FST",
                ));
            }
            fst.add_tr(new_start, Tr::new(0, 0, -prob.ln(), s as u32))
                .map_err(invalid)?;
            fst.set_final(s as u32, 0.).map_err(invalid)?;
        }
        fst.set_start(new_start).map_err(invalid)?;
        rm_epsilon::rm_epsilon(&mut fst).map_err(invalid)?;
        tr_sort(&mut fst, ILabelCompare {});
        save_vector(&fst, symbols)
    })?;
    Ok(PyBytes::new(py, &bytes))
}
