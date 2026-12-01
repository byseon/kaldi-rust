//! Numerator supervision from a phone-time lattice (Kaldi chain/chain-supervision.cc).
//! Modified from the Johns Hopkins University implementation. See licenses/Kaldi-COPYING.txt.
use crate::chain_example_tools::encode_compact_acceptor;
use crate::fst_print::fst_project;
use crate::fst_tools::{load_vector, save_vector, Symbols};
use crate::fst_validation::fst_rm_epsilon;
use crate::graph_tools::{fst_table_compose, tree_info};
use crate::lattice::KaldiLattice;
use crate::phone_alignment::TransitionModel;
use crate::train_graph::hmm_graph_tools::{
    add_hmm_self_loops, fst_compose_context, make_h_transducer,
};
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use rustfst::prelude::*;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy)]
struct Tolerance {
    left: usize,
    right: usize,
    factor: usize,
    lm: f32,
}

impl Tolerance {
    fn frames(self, frames: usize) -> PyResult<Vec<HashSet<u32>>> {
        if self.factor == 0
            || self.left.saturating_add(self.right).saturating_add(1) < self.factor
            || !(0.0..1.).contains(&self.lm)
            || frames == 0
        {
            return Err(invalid(
                "invalid supervision tolerances, LM scale or frame count",
            ));
        }
        Ok(vec![HashSet::new(); frames.div_ceil(self.factor)])
    }
    fn allow(self, phones: &mut [HashSet<u32>], start: usize, end: usize, phone: u32) {
        let begin = start.saturating_sub(self.left).div_ceil(self.factor);
        let end = end
            .saturating_add(self.right)
            .div_ceil(self.factor)
            .min(phones.len());
        for set in &mut phones[begin..end] {
            set.insert(phone);
        }
    }
}

type Graph = VectorFst<TropicalWeight>;
type Proto = (Graph, Vec<HashSet<u32>>);

fn from_durations(durations: &[(u32, usize)], tol: Tolerance) -> PyResult<Proto> {
    let frames = durations.iter().try_fold(0usize, |time, &(p, d)| {
        if p == 0 || d == 0 {
            return Err(invalid("phone IDs and durations must be positive"));
        }
        time.checked_add(d)
            .ok_or_else(|| invalid("alignment duration overflow"))
    })?;
    let mut allowed = tol.frames(frames)?;
    let mut graph = Graph::new();
    let mut state = graph.add_state();
    graph.set_start(state).map_err(invalid)?;
    let mut time = 0;
    for &(phone, duration) in durations {
        let dst = graph.add_state();
        graph
            .add_tr(state, Tr::new(phone, phone, 0., dst))
            .map_err(invalid)?;
        tol.allow(&mut allowed, time, time + duration, phone);
        time += duration;
        state = dst;
    }
    graph.set_final(state, 0.).map_err(invalid)?;
    Ok((graph, allowed))
}

fn from_lattice(lat: &KaldiLattice, tol: Tolerance) -> PyResult<Proto> {
    let times = lat.times(&lat.order()?)?;
    let frames = lat
        .states
        .iter()
        .zip(&times)
        .filter_map(|((w, _), &time)| {
            w.as_ref()
                .and_then(|(_, _, ids)| time.checked_add(ids.len()))
        })
        .max()
        .unwrap_or(0);
    let mut allowed = tol.frames(frames)?;
    let mut graph = Graph::new();
    graph.add_states(lat.states.len());
    graph.set_start(lat.start as u32).map_err(invalid)?;
    for (s, (final_weight, arcs)) in lat.states.iter().enumerate() {
        if times[s] == usize::MAX || times[s] > frames {
            return Err(invalid("invalid phone lattice state time"));
        }
        if let Some((g, _, _)) = final_weight {
            if times[s] != frames {
                return Err(invalid("phone lattice final state has incorrect time"));
            }
            graph.set_final(s as u32, g * tol.lm).map_err(invalid)?;
        }
        for &(d, phone, g, _, ref tids) in arcs {
            if phone == 0 {
                return Err(invalid(
                    "expected a phone-aligned lattice without epsilon arcs",
                ));
            }
            tol.allow(&mut allowed, times[s], times[s] + tids.len(), phone);
            graph
                .add_tr(s as u32, Tr::new(phone, phone, g * tol.lm, d as u32))
                .map_err(invalid)?;
        }
    }
    if tol.lm != 0. {
        push_weights_with_config(
            &mut graph,
            ReweightType::ReweightToInitial,
            PushWeightsConfig::new(1. / 1024., true),
        )
        .map_err(invalid)?;
    }
    Ok((graph, allowed))
}

fn time_enforce(
    fst: &Graph,
    tm: &TransitionModel,
    allowed: &[HashSet<u32>],
    to_pdf: bool,
) -> PyResult<Graph> {
    let mut out = Graph::new();
    let start = out.add_state();
    out.set_start(start).map_err(invalid)?;
    let mut active = vec![(
        fst.start()
            .ok_or_else(|| invalid("empty supervision graph"))?,
        start,
    )];
    for phones in allowed {
        let mut map = HashMap::new();
        let mut next = Vec::new();
        for (s, src) in active {
            for arc in fst.get_trs(s).map_err(invalid)?.trs() {
                let tr = tm.transition(arc.ilabel as usize)?;
                if !phones.contains(&(tr.phone as u32)) {
                    continue;
                }
                let dst = *map.entry(arc.nextstate).or_insert_with(|| {
                    let n = out.add_state();
                    next.push((arc.nextstate, n));
                    n
                });
                let label = if to_pdf {
                    tr.pdf as u32 + 1
                } else {
                    arc.ilabel
                };
                out.add_tr(src, Tr::new(label, label, arc.weight, dst))
                    .map_err(invalid)?;
            }
        }
        if next.is_empty() {
            return Err(invalid(
                "empty supervision after applying phone time constraints",
            ));
        }
        active = next;
    }
    for (s, src) in active {
        if let Some(w) = fst.final_weight(s).map_err(invalid)? {
            out.set_final(src, w).map_err(invalid)?;
        }
    }
    connect(&mut out).map_err(invalid)?;
    if out.start().is_none() {
        return Err(invalid("supervision has no complete path"));
    }
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(tree, model, tolerance, convert_to_pdfs, durations=None, lattice=None, text=false))]
pub(crate) fn make_chain_supervision<'py>(
    py: Python<'py>,
    tree: &[u8],
    model: &[u8],
    tolerance: (usize, usize, usize, f32),
    convert_to_pdfs: bool,
    durations: Option<Vec<(u32, usize)>>,
    lattice: Option<&KaldiLattice>,
    text: bool,
) -> PyResult<(usize, usize, Bound<'py, PyBytes>)> {
    let (left, right, factor, lm) = tolerance;
    let tol = Tolerance {
        left,
        right,
        factor,
        lm,
    };
    let (graph, allowed) = match (durations, lattice) {
        (Some(d), None) => from_durations(&d, tol)?,
        (None, Some(lat)) => from_lattice(lat, tol)?,
        _ => return Err(invalid("supply phone durations or a phone lattice")),
    };
    let (pdfs, width, central) = tree_info(tree)?;
    let bytes = save_vector(&graph, Symbols::default())?;
    let (context, windows, _) = fst_compose_context(py, &bytes, vec![], width, central, true, -1)?;
    let ctx = fst_project(py, context.bind(py).as_bytes(), false)?;
    let (hmm, _) = make_h_transducer(py, windows.bind(py).as_bytes(), tree, model, 0., -1)?;
    let composed = fst_table_compose(
        py,
        hmm.bind(py).as_bytes(),
        ctx.bind(py).as_bytes(),
        true,
        "sequence",
    )?;
    let loops = add_hmm_self_loops(py, composed.as_bytes(), model, vec![], 0., true)?;
    let tids = fst_project(py, loops.bind(py).as_bytes(), false)?;
    let noeps = fst_rm_epsilon(py, tids.bind(py).as_bytes())?;
    let (fst, _) = load_vector(noeps.bind(py).as_bytes())?;
    let tm = TransitionModel::new(model)?;
    let out = py.detach(|| time_enforce(&fst, &tm, &allowed, convert_to_pdfs))?;
    let dimension = if convert_to_pdfs {
        pdfs
    } else {
        tm.num_transition_ids()
    };
    let result = if text {
        save_vector(&out, Symbols::default())?
    } else {
        encode_compact_acceptor(&out)?
    };
    Ok((allowed.len(), dimension, PyBytes::new(py, &result)))
}
