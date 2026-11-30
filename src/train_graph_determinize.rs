//! Subset construction in the log semiring, specialized to a fixed word sequence.
//! Every path to an input state has emitted the same transcript prefix.  Its
//! length suffices to represent the residual output strings of DeterminizeStar.
use super::{invalid, Fst, Hmm, Network};
use pyo3::prelude::*;
use rustfst::algorithms::encode::{decode, encode, EncodeType};
use rustfst::prelude::*;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};

const DELTA: f32 = 1.0 / 1024.0;
fn quantize(w: f32) -> f32 {
    ((w / DELTA + 0.5).floor()) * DELTA
}
fn log_add(a: f32, b: f32) -> f32 {
    if a.is_infinite() {
        return b;
    }
    if b.is_infinite() {
        return a;
    }
    a.min(b) - (-(a - b).abs()).exp().ln_1p()
}

// Ignore states from which the whole transcript cannot be completed. Rank the
// remaining epsilon edges so each epsilon path contributes to the log sum once.
fn epsilon_ranks(net: &Network) -> PyResult<Vec<usize>> {
    let n = net.0.len();
    let mut rev = vec![Vec::new(); n];
    let mut live = vec![false; n];
    let mut queue = VecDeque::new();
    for (id, node) in net.0.iter().enumerate() {
        if node.final_cost.is_finite() {
            live[id] = true;
            queue.push_back(id);
        }
        for arc in &node.arcs {
            rev[arc.dest].push(id);
        }
    }
    while let Some(dst) = queue.pop_front() {
        for &src in &rev[dst] {
            if !live[src] {
                live[src] = true;
                queue.push_back(src);
            }
        }
    }
    let mut degree = vec![0; n];
    for (id, node) in net.0.iter().enumerate() {
        if live[id] {
            for a in &node.arcs {
                if a.label == 0 && live[a.dest] {
                    degree[a.dest] += 1;
                }
            }
        }
    }
    queue.extend((0..n).filter(|&i| live[i] && degree[i] == 0));
    let mut ranks = vec![usize::MAX; n];
    let mut idx = 0;
    while let Some(src) = queue.pop_front() {
        ranks[src] = idx;
        idx += 1;
        for a in &net.0[src].arcs {
            if a.label == 0 && live[a.dest] {
                degree[a.dest] -= 1;
                if degree[a.dest] == 0 {
                    queue.push_back(a.dest);
                }
            }
        }
    }
    if idx != live.iter().filter(|&&l| l).count() {
        return Err(invalid("non-consuming cycle in composed training graph"));
    }
    Ok(ranks)
}

fn emit(
    fst: &mut Fst,
    src: StateId,
    dst: StateId,
    label: u32,
    words: &[u32],
    cost: f32,
) -> PyResult<()> {
    let mut prev = src;
    let mut input = label;
    let mut price = quantize(cost);
    for &word in words.iter().take(words.len().saturating_sub(1)) {
        let next = fst.add_state();
        fst.add_tr(prev, Tr::new(input, word, price, next))
            .map_err(invalid)?;
        prev = next;
        input = 0;
        price = 0.;
    }
    fst.add_tr(
        prev,
        Tr::new(input, words.last().copied().unwrap_or(0), price, dst),
    )
    .map_err(invalid)
}

pub(super) fn determinize(net: &Network, words: &[u32]) -> PyResult<Fst> {
    let ranks = epsilon_ranks(net)?;
    let mut fst = Fst::new();
    if ranks[0] == usize::MAX {
        return Ok(fst);
    }
    let start = fst.add_state();
    fst.set_start(start).map_err(invalid)?;
    let mut work = VecDeque::from([(start, vec![(0, 0f32)], 0)]);
    let mut seen = HashMap::from([(vec![(0, 0i64)], start)]);
    while let Some((src, subset, emitted)) = work.pop_front() {
        let mut queue = BinaryHeap::new();
        let mut weights = HashMap::new();
        for (id, w) in subset {
            queue.push(Reverse((ranks[id], id)));
            weights.insert(id, w);
        }
        let mut transitions: BTreeMap<u32, BTreeMap<usize, f32>> = BTreeMap::new();
        let mut final_cost = f32::INFINITY;
        while let Some(Reverse((_, id))) = queue.pop() {
            let w = weights.remove(&id).unwrap();
            let node = &net.0[id];
            final_cost = log_add(final_cost, w + node.final_cost);
            for a in &node.arcs {
                if ranks[a.dest] == usize::MAX {
                    continue;
                }
                let v = w + a.cost;
                if a.label == 0 {
                    weights
                        .entry(a.dest)
                        .and_modify(|x| *x = log_add(*x, v))
                        .or_insert_with(|| {
                            queue.push(Reverse((ranks[a.dest], a.dest)));
                            v
                        });
                } else {
                    transitions
                        .entry(a.label)
                        .or_default()
                        .entry(a.dest)
                        .and_modify(|x| *x = log_add(*x, v))
                        .or_insert(v);
                }
            }
        }
        if final_cost.is_finite() {
            if emitted == words.len() {
                fst.set_final(src, quantize(final_cost)).map_err(invalid)?;
            } else {
                let dst = fst.add_state();
                emit(&mut fst, src, dst, 0, &words[emitted..], final_cost)?;
                fst.set_final(dst, 0.).map_err(invalid)?;
            }
        }
        for (label, dests) in transitions {
            let tot = dests.values().copied().reduce(log_add).unwrap();
            let new_prefix = dests.keys().map(|&d| net.0[d].progress).min().unwrap();
            let subset: Vec<_> = dests.into_iter().map(|(d, w)| (d, w - tot)).collect();
            let key: Vec<_> = subset
                .iter()
                .map(|&(s, w)| (s, (w / DELTA).round() as i64))
                .collect();
            let dst = *seen.entry(key).or_insert_with(|| {
                let dst = fst.add_state();
                work.push_back((dst, subset, new_prefix));
                dst
            });
            emit(&mut fst, src, dst, label, &words[emitted..new_prefix], tot)?;
        }
    }
    Ok(fst)
}

pub(super) fn finish(fst: &mut Fst, hmm: &Hmm, remove_eps: bool, reorder: bool) -> PyResult<()> {
    let mut disambig = false;
    for src in 0..fst.num_states() as StateId {
        let arcs = fst.get_trs(src).map_err(invalid)?;
        for (idx, a) in arcs.trs().iter().enumerate() {
            if a.ilabel as usize >= hmm.forward_cost.len() {
                fst.tr_iter_mut(src)
                    .map_err(invalid)?
                    .set_ilabel(idx, 0)
                    .map_err(invalid)?;
                disambig = true;
            }
        }
    }
    if disambig && remove_eps {
        crate::graph_eps::remove_local(fst, false, false)?;
    }
    let table = encode(fst, EncodeType::EncodeWeightsAndLabels).map_err(invalid)?;
    // Encoded labels may become nondeterministic after removing disambiguation.
    minimize_with_config(fst, MinimizeConfig::default().with_allow_nondet(true))
        .map_err(invalid)?;
    decode(fst, table).map_err(invalid)?;
    add_loops(fst, hmm, reorder)
}

pub(super) fn add_loops(fst: &mut Fst, hmm: &Hmm, reorder: bool) -> PyResult<()> {
    if fst.start().is_none() {
        return Ok(());
    }
    let classes = if reorder {
        split_incoming(fst, hmm)?
    } else {
        split_outgoing(fst, hmm)?
    };
    for (state, class) in classes.into_iter().enumerate() {
        let Some(tid) = class
            .map(|c| hmm.state_loop[c as usize])
            .filter(|&t| t != 0)
        else {
            continue;
        };
        let src = state as StateId;
        let leave = hmm.leave_cost[tid as usize];
        let arcs = fst.get_trs(src).map_err(invalid)?;
        if leave != 0. {
            for (idx, a) in arcs.trs().iter().enumerate() {
                fst.tr_iter_mut(src)
                    .map_err(invalid)?
                    .set_weight(idx, (a.weight.value() + leave).into())
                    .map_err(invalid)?;
            }
            if let Some(w) = fst.final_weight(src).map_err(invalid)? {
                fst.set_final(src, w.value() + leave).map_err(invalid)?;
            }
        }
        fst.add_tr(src, Tr::new(tid, 0, hmm.loop_cost[tid as usize], src))
            .map_err(invalid)?;
    }
    Ok(())
}

// A state with multiple incoming transition classes must not acquire a loop
// for a different HMM state. Split its incoming arcs by transition class.
fn split_incoming(fst: &mut Fst, hmm: &Hmm) -> PyResult<Vec<Option<u32>>> {
    let mut incoming = vec![None; fst.num_states()];
    let mut conflict = vec![false; fst.num_states()];
    incoming[fst.start().unwrap() as usize] = Some(0);
    for src in 0..fst.num_states() as StateId {
        for a in fst.get_trs(src).map_err(invalid)?.trs() {
            let class = hmm
                .transition_state
                .get(a.ilabel as usize)
                .copied()
                .unwrap_or(0);
            let dst = a.nextstate as usize;
            if incoming[dst].is_some_and(|c| c != class) {
                conflict[dst] = true;
            }
            incoming[dst] = Some(class);
        }
    }
    let mut redirects = HashMap::new();
    for src in 0..fst.num_states() as StateId {
        let arcs = fst.get_trs(src).map_err(invalid)?;
        for (idx, a) in arcs.trs().iter().enumerate() {
            if a.ilabel == 0 || !conflict[a.nextstate as usize] {
                continue;
            }
            let class = hmm
                .transition_state
                .get(a.ilabel as usize)
                .copied()
                .unwrap_or(0);
            let dst = if let Some(&id) = redirects.get(&(a.nextstate, class)) {
                id
            } else {
                let id = fst.add_state();
                fst.add_tr(id, Tr::new(0, 0, 0., a.nextstate))
                    .map_err(invalid)?;
                redirects.insert((a.nextstate, class), id);
                incoming.push(Some(class));
                id
            };
            fst.tr_iter_mut(src)
                .map_err(invalid)?
                .set_nextstate(idx, dst)
                .map_err(invalid)?;
        }
    }
    for (state, bad) in conflict.into_iter().enumerate() {
        if bad {
            incoming[state] = None;
        }
    }
    Ok(incoming)
}

fn split_outgoing(fst: &mut Fst, hmm: &Hmm) -> PyResult<Vec<Option<u32>>> {
    let mut classes = vec![None; fst.num_states()];
    for src in 0..fst.num_states() as StateId {
        let arcs = fst.get_trs(src).map_err(invalid)?;
        let Some(first) = arcs.trs().first() else {
            continue;
        };
        let class = hmm
            .transition_state
            .get(first.ilabel as usize)
            .copied()
            .unwrap_or(0);
        let conflict = arcs.trs().iter().any(|a| {
            hmm.transition_state
                .get(a.ilabel as usize)
                .copied()
                .unwrap_or(0)
                != class
        }) || (class != 0 && fst.is_final(src).map_err(invalid)?);
        if !conflict {
            classes[src as usize] = Some(class);
            continue;
        }
        for (idx, a) in arcs.trs().iter().enumerate() {
            if a.ilabel == 0 {
                continue;
            }
            let mid = fst.add_state();
            classes.push(Some(
                hmm.transition_state
                    .get(a.ilabel as usize)
                    .copied()
                    .unwrap_or(0),
            ));
            fst.add_tr(mid, Tr::new(a.ilabel, 0, 0., a.nextstate))
                .map_err(invalid)?;
            let mut trs = fst.tr_iter_mut(src).map_err(invalid)?;
            trs.set_ilabel(idx, 0).map_err(invalid)?;
            trs.set_nextstate(idx, mid).map_err(invalid)?;
        }
    }
    Ok(classes)
}
