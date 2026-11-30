//! Context labels and H transducers for decoding-graph construction.
use super::{determinization, invalid, BinaryModel, Fst, Hmm, Tree};
use crate::fst_tools::{load_vector, save_vector, Symbols};
use pyo3::{prelude::*, types::PyBytes};
use rustfst::fst_properties::FstProperties;
use rustfst::prelude::*;
use std::collections::{HashMap, HashSet};

#[path = "context_graph.rs"]
mod context;

type ContextOutput = (Py<PyBytes>, Py<PyBytes>, Vec<u32>);

#[pyfunction(signature = (data,disambig,width,central,binary,nonterm=-1))]
pub(crate) fn fst_compose_context(
    py: Python<'_>,
    data: &[u8],
    disambig: Vec<i32>,
    width: usize,
    central: usize,
    binary: bool,
    nonterm: i32,
) -> PyResult<ContextOutput> {
    let (fst, labels) =
        py.detach(|| context::compose(data, disambig, width, central, binary, nonterm))?;
    let (labels, disambig) = labels.finish();
    Ok((
        PyBytes::new(py, &fst).unbind(),
        PyBytes::new(py, &labels).unbind(),
        disambig,
    ))
}

// Consume one context window at a time. The tgsmall label table contains over
// a million windows, although only a small fraction correspond to distinct HMMs.
fn each_window(data: &[u8], mut consume: impl FnMut(u32, &[i32]) -> PyResult<()>) -> PyResult<()> {
    let mut window = Vec::new();
    if let Some(raw) = data.strip_prefix(b"\0B") {
        let mut r = BinaryModel(raw);
        let n = r.size()?;
        if n == 0 {
            return Err(invalid("missing epsilon context"));
        }
        for i in 0..n {
            let len = r.size()?;
            let values = r.take(
                len.checked_mul(4)
                    .ok_or_else(|| invalid("oversize context"))?,
            )?;
            window.clear();
            window.extend(
                values
                    .chunks_exact(4)
                    .map(|w| i32::from_le_bytes(w.try_into().unwrap())),
            );
            consume(i as u32, &window)?;
        }
        if !r.0.is_empty() {
            return Err(invalid("trailing bytes in ilabel-info"));
        }
    } else {
        let mut words = std::str::from_utf8(data)
            .map_err(invalid)?
            .split_whitespace();
        let n = words
            .next()
            .ok_or_else(|| invalid("missing ilabel count"))?
            .parse::<u32>()
            .map_err(invalid)?;
        if n == 0 {
            return Err(invalid("missing epsilon context"));
        }
        for i in 0..n {
            if words.next() != Some("[") {
                return Err(invalid("expected [ in ilabel-info"));
            }
            window.clear();
            loop {
                let v = words
                    .next()
                    .ok_or_else(|| invalid("unterminated ilabel-info"))?;
                if v == "]" {
                    break;
                }
                window.push(v.parse().map_err(invalid)?);
            }
            consume(i, &window)?;
        }
        if words.next().is_some() {
            return Err(invalid("trailing text in ilabel-info"));
        }
    }
    Ok(())
}

fn phone_fst(hmm: &Hmm, phone: usize, pdfs: &[usize], scale: f32) -> PyResult<Fst> {
    let entry = hmm.topo.entry(phone)?;
    let mut fst = Fst::new();
    fst.add_states(entry.len());
    fst.set_start(0).map_err(invalid)?;
    fst.set_final((entry.len() - 1) as u32, 0.)
        .map_err(invalid)?;
    let mut epsilon = false;
    for (state, s) in entry.iter().enumerate() {
        let first = if s.forward < 0 {
            None
        } else {
            Some(
                *hmm.first_id
                    .get(&(
                        phone,
                        state,
                        pdfs[s.forward as usize],
                        pdfs[s.looping as usize],
                    ))
                    .ok_or_else(|| {
                        invalid("context tree selected a missing HMM transition tuple")
                    })?,
            )
        };
        for (i, &(dest, prob)) in s.arcs.iter().enumerate() {
            if dest == state {
                continue;
            }
            let (label, cost) = if let Some(tid) = first {
                ((tid + i) as u32, hmm.forward_cost[tid + i])
            } else {
                epsilon = true;
                (0, -prob.ln())
            };
            fst.add_tr(state as u32, Tr::new(label, label, cost, dest as u32))
                .map_err(invalid)?;
        }
    }
    if epsilon {
        crate::graph_eps::remove_local(&mut fst, false, false)?;
    }
    if scale != 1. {
        for s in 0..fst.num_states() as u32 {
            if let Some(w) = fst.final_weight(s).map_err(invalid)? {
                fst.set_final(s, w.value() * scale).map_err(invalid)?;
            }
            let arcs = fst.get_trs(s).map_err(invalid)?;
            let mut it = fst.tr_iter_mut(s).map_err(invalid)?;
            for (i, a) in arcs.trs().iter().enumerate() {
                it.set_weight(i, (a.weight.value() * scale).into())
                    .map_err(invalid)?;
            }
        }
    }
    Ok(fst)
}

fn append_phone(graph: &mut Fst, phone: &mut Fst, label: u32) -> PyResult<Tr<TropicalWeight>> {
    let start = phone.start().ok_or_else(|| invalid("empty HMM"))?;
    let share = phone.num_trs(start).map_err(invalid)? == 1
        && !phone.is_final(start).map_err(invalid)?
        && phone
            .compute_and_update_properties(FstProperties::INITIAL_ACYCLIC)
            .map_err(invalid)?
            .contains(FstProperties::INITIAL_ACYCLIC);
    let states: Vec<_> = phone
        .states_iter()
        .map(|s| {
            if s == start && share {
                0
            } else {
                graph.add_state()
            }
        })
        .collect();
    let mut first = Tr::new(0, label, 0., states[start as usize]);
    if !share {
        graph.add_tr(0, first.clone()).map_err(invalid)?;
    }
    for s in phone.states_iter() {
        let src = states[s as usize];
        for a in phone.get_trs(s).map_err(invalid)?.trs() {
            let arc = Tr::new(
                a.ilabel,
                if src == 0 { label } else { 0 },
                a.weight,
                states[a.nextstate as usize],
            );
            if src == 0 {
                first = arc.clone();
            }
            graph.add_tr(src, arc).map_err(invalid)?;
        }
        if let Some(w) = phone.final_weight(s).map_err(invalid)? {
            graph.add_tr(src, Tr::new(0, 0, w, 0)).map_err(invalid)?;
        }
    }
    Ok(first)
}

#[pyfunction]
pub(crate) fn make_h_transducer(
    py: Python<'_>,
    ilabels: &[u8],
    tree: &[u8],
    model: &[u8],
    scale: f32,
    nonterm: i32,
) -> PyResult<(Py<PyBytes>, Vec<u32>)> {
    let (fst, disambig) = py.detach(|| {
        if !scale.is_finite() {
            return Err(invalid("nonfinite transition scale"));
        }
        let tree = Tree::read(tree)?;
        let hmm = Hmm::read(model, 1., 0.)?;
        let mut graph = Fst::new();
        graph.add_state();
        graph.set_start(0).map_err(invalid)?;
        graph.set_final(0, 0.).map_err(invalid)?;
        let mut cache = HashMap::<(usize, Vec<usize>), Tr<TropicalWeight>>::new();
        let mut disambig = Vec::new();
        let mut ctx = Vec::new();
        each_window(ilabels, |label, w| {
            if label == 0 {
                return if w.is_empty() {
                    Ok(())
                } else {
                    Err(invalid("ilabel zero must be epsilon"))
                };
            }
            let special = match w {
                [x] if *x <= 0 => {
                    let tid = (hmm.forward_cost.len() + disambig.len()) as u32;
                    disambig.push(tid);
                    Some(tid)
                }
                [x, p] if *x < 0 => {
                    let nt = -i64::from(*x);
                    if nonterm <= 0 || nt <= i64::from(nonterm) || *p <= 0 || *p > nonterm {
                        return Err(invalid("invalid grammar-FST context or nonterminal offset"));
                    }
                    let stride = 1000 * ((i64::from(nonterm) + 1000) / 1000);
                    Some(u32::try_from(10_000_000 + nt * stride + i64::from(*p)).map_err(invalid)?)
                }
                _ => None,
            };
            if let Some(tid) = special {
                let dest = graph.add_state();
                graph
                    .add_tr(0, Tr::new(tid, label, 0., dest))
                    .map_err(invalid)?;
                graph.add_tr(dest, Tr::new(0, 0, 0., 0)).map_err(invalid)?;
                return Ok(());
            }
            if w.len() != tree.width || w.iter().any(|&x| x < 0) || w[tree.central] == 0 {
                return Err(invalid("invalid phone sequence in ilabel-info"));
            }
            ctx.clear();
            ctx.extend(w.iter().map(|&p| p as u32));
            let phone = ctx[tree.central] as usize;
            let classes = hmm
                .topo
                .entry(phone)?
                .iter()
                .map(|s| s.forward.max(s.looping))
                .max()
                .unwrap_or(-1)
                + 1;
            let pdfs = (0..classes)
                .map(|c| tree.pdf(&ctx, c))
                .collect::<PyResult<Vec<_>>>()?;
            let key = (phone, pdfs);
            if let Some(first) = cache.get(&key) {
                let mut arc = first.clone();
                arc.olabel = label;
                graph.add_tr(0, arc).map_err(invalid)?;
            } else {
                let mut physical = phone_fst(&hmm, phone, &key.1, scale)?;
                let first = append_phone(&mut graph, &mut physical, label)?;
                cache.insert(key, first);
            }
            Ok(())
        })?;
        Ok::<_, PyErr>((save_vector(&graph, Symbols::default())?, disambig))
    })?;
    Ok((PyBytes::new(py, &fst).unbind(), disambig))
}

#[pyfunction]
pub(crate) fn add_hmm_self_loops(
    py: Python<'_>,
    data: &[u8],
    model: &[u8],
    disambig: Vec<u32>,
    scale: f32,
    reorder: bool,
) -> PyResult<Py<PyBytes>> {
    let result = py.detach(|| {
        let hmm = Hmm::read(model, 1., scale)?;
        let (mut fst, tables) = load_vector(data)?;
        let disambig: HashSet<_> = disambig.into_iter().collect();
        for s in fst.states_iter() {
            for a in fst.get_trs(s).map_err(invalid)?.trs() {
                if a.ilabel == 0 {
                    continue;
                }
                match hmm.loop_for_id.get(a.ilabel as usize) {
                    Some(&tid) if tid == a.ilabel => {
                        return Err(invalid("graph already has HMM self-loops"))
                    }
                    None if a.ilabel < 10_000_000 && !disambig.contains(&a.ilabel) => {
                        return Err(invalid("unknown transition ID or disambiguation symbol"))
                    }
                    _ => (),
                }
            }
        }
        determinization::add_loops(&mut fst, &hmm, reorder)?;
        save_vector(&fst, tables)
    })?;
    Ok(PyBytes::new(py, &result).unbind())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fst_compose_context, module)?)?;
    module.add_function(wrap_pyfunction!(make_h_transducer, module)?)?;
    module.add_function(wrap_pyfunction!(add_hmm_self_loops, module)?)?;
    Ok(())
}
