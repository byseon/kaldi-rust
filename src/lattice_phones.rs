//! Align compact-lattice arcs to HMM phone boundaries.
//! Adapted from Kaldi lat/phone-align-lattice.cc, Copyright Microsoft and Johns Hopkins.
//! See licenses/Kaldi-COPYING.txt.
use crate::lattice::{KaldiLattice, State, Weight};
use crate::lattice_eval::as_compact;
use crate::phone_alignment::TransitionModel;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap};

#[derive(Hash, Eq, PartialEq, Clone)]
struct Pending {
    state: usize,
    ids: Vec<u32>,
    words: Vec<u32>,
}

impl Pending {
    fn emit(&mut self, end: usize, phone: Option<u32>) -> (u32, Vec<u32>) {
        let word = if self.words.is_empty() {
            0
        } else {
            self.words.remove(0)
        };
        (phone.unwrap_or(word), self.ids.drain(..end).collect())
    }

    fn phone(
        &mut self,
        model: &TransitionModel,
        reorder: bool,
        replace: bool,
        final_state: bool,
        valid: &mut bool,
    ) -> PyResult<Option<(u32, Vec<u32>)>> {
        if let Some(&first) = self.ids.first() {
            let phone = model.transition(first as usize)?.phone;
            let mut split = None;
            for (pos, &id) in self.ids.iter().enumerate() {
                let transition = model.transition(id as usize)?;
                *valid &= transition.phone == phone;
                if transition.final_transition {
                    let mut end = pos + 1;
                    while reorder
                        && end < self.ids.len()
                        && model.transition(self.ids[end] as usize)?.self_loop
                    {
                        end += 1;
                    }
                    split = Some(end);
                    break;
                }
            }
            if let Some(end) = split.filter(|&end| end < self.ids.len() || final_state) {
                if final_state
                    && replace
                    && self.ids[..end].iter().any(|&id| {
                        model
                            .transition(id as usize)
                            .is_ok_and(|t| t.phone != phone)
                    })
                {
                    *valid = false;
                }
                return Ok(Some(self.emit(end, replace.then_some(phone as u32))));
            }
            if final_state {
                *valid = false;
                return Ok(Some(
                    self.emit(self.ids.len(), replace.then_some(phone as u32)),
                ));
            }
        }
        if self.words.len() >= 2 || (final_state && !self.words.is_empty()) {
            return Ok(Some(self.emit(0, None)));
        }
        Ok(None)
    }
}

fn intern(
    tuple: Pending,
    seen: &mut HashMap<Pending, usize>,
    queue: &mut Vec<(usize, Pending)>,
    states: &mut Vec<State>,
) -> usize {
    if let Some(&index) = seen.get(&tuple) {
        return index;
    }
    let index = states.len();
    states.push((None, Vec::new()));
    seen.insert(tuple.clone(), index);
    queue.push((index, tuple));
    index
}

fn times(a: &Weight, b: &Weight) -> Weight {
    let mut ids = a.2.clone();
    ids.extend_from_slice(&b.2);
    (a.0 + b.0, a.1 + b.1, ids)
}

fn prefer(a: &Weight, b: &Weight) -> bool {
    (a.0 + a.1)
        .total_cmp(&(b.0 + b.1))
        .then(a.0.total_cmp(&b.0))
        .then(a.2.len().cmp(&b.2.len()))
        .then(b.2.cmp(&a.2))
        .is_lt()
}

fn keep<K: Ord>(map: &mut BTreeMap<K, Weight>, key: K, value: Weight) {
    map.entry(key)
        .and_modify(|old| {
            if prefer(&value, old) {
                old.clone_from(&value);
            }
        })
        .or_insert(value);
}

// Only epsilon-reachable states participate in a closure. Topological positions
// ensure all predecessor costs are combined before a state's arcs are expanded.
fn finish(lat: KaldiLattice, remove: bool) -> PyResult<KaldiLattice> {
    let order = lat.order()?;
    let mut rank = vec![0; order.len()];
    for (i, &s) in order.iter().enumerate() {
        rank[s] = i;
    }
    let mut accessible = vec![false; order.len()];
    accessible[lat.start] = true;
    let mut result = vec![(None, Vec::new()); order.len()];
    for (i, &s) in order.iter().enumerate() {
        if !accessible[s] {
            continue;
        }
        if !remove {
            result[i].0 = lat.states[s].0.clone();
            for (d, w, g, a, ids) in &lat.states[s].1 {
                accessible[*d] = true;
                result[i].1.push((rank[*d], *w, *g, *a, ids.clone()));
            }
            continue;
        }
        let mut closure = BTreeMap::from([(i, (0., 0., Vec::new()))]);
        let mut arcs = BTreeMap::new();
        while let Some((pos, weight)) = closure.pop_first() {
            let (final_weight, edges) = &lat.states[order[pos]];
            if let Some(final_weight) = final_weight {
                let candidate = times(&weight, final_weight);
                if result[i].0.as_ref().is_none_or(|w| prefer(&candidate, w)) {
                    result[i].0 = Some(candidate);
                }
            }
            for (d, w, g, a, ids) in edges {
                let next = times(&weight, &(*g, *a, ids.clone()));
                if *w == 0 {
                    keep(&mut closure, rank[*d], next);
                } else {
                    keep(&mut arcs, (*w, rank[*d]), next);
                }
            }
        }
        for ((w, d), (g, a, ids)) in arcs {
            accessible[order[d]] = true;
            result[i].1.push((d, w, g, a, ids));
        }
    }
    let mut alive = vec![false; order.len()];
    for (i, (f, edges)) in result.iter().enumerate().rev() {
        alive[i] = f.is_some() || edges.iter().any(|(d, ..)| alive[*d]);
    }
    if !alive[rank[lat.start]] {
        return Err(invalid("lattice has no accepting path"));
    }
    let mut ids = vec![0; order.len()];
    let mut next = 0;
    for (i, &present) in alive.iter().enumerate() {
        if present {
            ids[i] = next;
            next += 1;
        }
    }
    let states = result
        .into_iter()
        .enumerate()
        .filter(|(i, _)| alive[*i])
        .map(|(_, (f, arcs))| {
            (
                f,
                arcs.into_iter()
                    .filter(|(d, ..)| alive[*d])
                    .map(|(d, w, g, a, tids)| (ids[d], w, g, a, tids))
                    .collect(),
            )
        })
        .collect();
    Ok(KaldiLattice {
        start: ids[rank[lat.start]],
        states,
        compact: true,
    })
}

pub(crate) fn align(
    lat: &KaldiLattice,
    model: &TransitionModel,
    reorder: bool,
    replace: bool,
    remove: bool,
) -> PyResult<(KaldiLattice, bool)> {
    let mut input = as_compact(lat)?;
    input.order()?; // Reject cycles before expanding transition histories.
    let terminal = input.states.len();
    for (final_weight, edges) in &mut input.states {
        if let Some((g, a, ids)) = final_weight.take() {
            edges.push((terminal, 0, g, a, ids));
        }
    }
    let mut queue = Vec::new();
    let mut states = Vec::new();
    let mut seen = HashMap::new();
    let mut valid = true;
    intern(
        Pending {
            state: input.start,
            ids: Vec::new(),
            words: Vec::new(),
        },
        &mut seen,
        &mut queue,
        &mut states,
    );
    while let Some((s, mut pending)) = queue.pop() {
        let at_end = pending.state == terminal;
        if let Some((word, seq)) = pending.phone(model, reorder, replace, at_end, &mut valid)? {
            let dst = intern(pending, &mut seen, &mut queue, &mut states);
            states[s].1.push((dst, word, 0., 0., seq));
        } else if at_end {
            states[s].0 = Some((0., 0., vec![]));
        } else {
            for (d, w, g, a, seq) in &input.states[pending.state].1 {
                let mut next = pending.clone();
                next.state = *d;
                next.ids.extend_from_slice(seq);
                if !replace && *w != 0 {
                    next.words.push(*w);
                }
                let dst = intern(next, &mut seen, &mut queue, &mut states);
                states[s].1.push((dst, 0, *g, *a, vec![]));
            }
        }
    }
    Ok((
        finish(
            KaldiLattice {
                start: 0,
                states,
                compact: true,
            },
            remove,
        )?,
        valid,
    ))
}
