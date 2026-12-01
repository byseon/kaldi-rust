//! Frame ranges and normalization from Kaldi's chain/chain-supervision.cc.
use super::compact::breadth_first_sort;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::rc::Rc;

pub(super) type Fst = VectorFst<TropicalWeight>;

pub(super) fn state_times(graph: &Fst, frames: usize) -> PyResult<Vec<usize>> {
    if graph.start() != Some(0) {
        return Err(invalid("utterance supervision must start in state zero"));
    }
    let mut times = vec![usize::MAX; graph.num_states()];
    times[0] = 0;
    for s in graph.states_iter() {
        let t = times[s as usize];
        if t == usize::MAX || t > frames || (s > 0 && t < times[s as usize - 1]) {
            return Err(invalid(
                "expected connected frame-ordered utterance supervision",
            ));
        }
        if graph.final_weight(s).map_err(invalid)?.is_some() && t != frames {
            return Err(invalid("supervision final state has wrong frame"));
        }
        for arc in graph.get_trs(s).map_err(invalid)?.trs() {
            let slot = &mut times[arc.nextstate as usize];
            if arc.ilabel == 0 || arc.nextstate <= s || (*slot != usize::MAX && *slot != t + 1) {
                return Err(invalid("invalid utterance supervision time or epsilon arc"));
            }
            *slot = t + 1;
        }
    }
    if times.last() != Some(&frames) {
        return Err(invalid("utterance supervision length differs from FST"));
    }
    Ok(times)
}

pub(super) fn frame_range(
    graph: &Fst,
    times: &[usize],
    begin: usize,
    count: usize,
) -> PyResult<Fst> {
    let a = times.partition_point(|&t| t < begin);
    let b = times.partition_point(|&t| t < begin + count);
    if b <= a || b >= times.len() {
        return Err(invalid("invalid supervision frame range"));
    }
    let last = (b - a + 1) as u32;
    let mut out = Fst::new();
    out.add_states(last as usize + 1);
    out.set_start(0).map_err(invalid)?;
    out.set_final(last, 0.).map_err(invalid)?;
    for (s, &t) in times.iter().enumerate().take(b).skip(a) {
        let src = (s - a + 1) as u32;
        if t == begin {
            out.add_tr(0, Tr::new(0, 0, 0., src)).map_err(invalid)?;
        }
        for arc in graph.get_trs(s as u32).map_err(invalid)?.trs() {
            let dest = last.min(arc.nextstate - a as u32 + 1);
            out.add_tr(src, Tr::new(arc.ilabel, arc.ilabel, arc.weight, dest))
                .map_err(invalid)?;
        }
    }
    Ok(out)
}

// Weighted subset construction with the same 200000-state cap used by Kaldi.
// Quantization of normalized subset weights follows OpenFst DeterminizeFsa.
fn determinize_minimize(src: &Fst) -> PyResult<Option<Fst>> {
    const LIMIT: usize = 200_000;
    if src.num_states() >= LIMIT || src.start().is_none() {
        return Ok(None);
    }
    let mut output = Fst::new();
    output.add_state();
    output.set_start(0).map_err(invalid)?;
    type Subset = Rc<[(u32, u32)]>;
    let start: Subset = Rc::from([(src.start().unwrap(), 0f32.to_bits())]);
    let mut known = HashMap::from([(start.clone(), 0u32)]);
    let mut queue = VecDeque::from([(start, 0u32)]);
    while let Some((subset, state)) = queue.pop_front() {
        let mut final_cost = f32::INFINITY;
        let mut labels = BTreeMap::<u32, BTreeMap<u32, f32>>::new();
        for &(s, bits) in subset.iter() {
            let w = f32::from_bits(bits);
            if let Some(v) = src.final_weight(s).map_err(invalid)? {
                final_cost = final_cost.min(w + v.value());
            }
            for tr in src.get_trs(s).map_err(invalid)?.trs() {
                let cost = w + tr.weight.value();
                labels
                    .entry(tr.ilabel)
                    .or_default()
                    .entry(tr.nextstate)
                    .and_modify(|v| *v = v.min(cost))
                    .or_insert(cost);
            }
        }
        if final_cost.is_finite() {
            output.set_final(state, final_cost).map_err(invalid)?;
        }
        for (label, targets) in labels {
            let weight = targets.values().copied().fold(f32::INFINITY, f32::min);
            let next: Subset = targets
                .into_iter()
                .map(|(s, w)| {
                    let residual = ((w - weight) * 1024. + 0.5).floor() / 1024.;
                    (s, residual.to_bits())
                })
                .collect();
            let id = match known.get(&next) {
                Some(id) => *id,
                None => {
                    let id = output.add_state();
                    if output.num_states() >= LIMIT - 1 {
                        return Ok(None);
                    }
                    known.insert(next.clone(), id);
                    queue.push_back((next, id));
                    id
                }
            };
            output
                .add_tr(state, Tr::new(label, label, weight, id))
                .map_err(invalid)?;
        }
    }
    minimize(&mut output).map_err(invalid)?;
    Ok(Some(output))
}

pub(super) fn normalize(raw: &Fst, normalizer: &Fst) -> PyResult<Option<Fst>> {
    let mut no_eps = raw.clone();
    rm_epsilon::rm_epsilon(&mut no_eps).map_err(invalid)?;
    let Some(mut det) = determinize_minimize(&no_eps)? else {
        return Ok(None);
    };
    tr_sort(&mut det, OLabelCompare {});
    let composed: Fst =
        compose::compose::<_, Fst, Fst, _, _, _>(&det, normalizer).map_err(invalid)?;
    let Some(mut result) = determinize_minimize(&composed)? else {
        return Ok(None);
    };
    breadth_first_sort(&mut result)?;
    Ok(Some(result))
}
