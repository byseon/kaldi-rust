//! Oracle word-error scoring, following Kaldi latbin/lattice-oracle.cc.
//! Upstream attributions are in licenses/Kaldi-port-notices.txt.
use crate::lattice::KaldiLattice;
use crate::lattice_eval::as_raw;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashSet};

type Fst = VectorFst<TropicalWeight>;
type Oracle = (Vec<u32>, [usize; 3], Option<KaldiLattice>);

fn word_fst(lat: &KaldiLattice, wild: &HashSet<u32>) -> PyResult<Fst> {
    let mut fst = Fst::new();
    fst.add_states(lat.states.len());
    fst.set_start(lat.start as StateId).map_err(invalid)?;
    for (s, (fin, arcs)) in lat.states.iter().enumerate() {
        if fin.is_some() {
            fst.set_final(s as StateId, 0.).map_err(invalid)?;
        }
        for (dest, word, ..) in arcs {
            let w = if wild.contains(word) { 0 } else { *word };
            fst.add_tr(s as StateId, Tr::new(w, w, 0., *dest as StateId))
                .map_err(invalid)?;
        }
    }
    rm_epsilon::rm_epsilon(&mut fst).map_err(invalid)?;
    tr_sort(&mut fst, ILabelCompare {});
    Ok(fst)
}

fn edit_graph(hyp: &Fst, reference: &[u32], wild: &HashSet<u32>) -> PyResult<Fst> {
    let mut words = BTreeSet::new();
    for s in hyp.states_iter() {
        words.extend(
            hyp.get_trs(s)
                .map_err(invalid)?
                .trs()
                .iter()
                .map(|arc| arc.olabel)
                .filter(|&w| w != 0),
        );
    }
    let mut reference_fst = Fst::new();
    let mut current = reference_fst.add_state();
    reference_fst.set_start(current).map_err(invalid)?;
    let mut refs = BTreeSet::new();
    for &word in reference {
        let w = if wild.contains(&word) { 0 } else { word };
        if w != 0 {
            refs.insert(w);
        }
        let next = reference_fst.add_state();
        reference_fst
            .add_tr(current, Tr::new(w, w, 0., next))
            .map_err(invalid)?;
        current = next;
    }
    reference_fst.set_final(current, 0.).map_err(invalid)?;
    let mut edits = Fst::new();
    let s = edits.add_state();
    edits.set_start(s).map_err(invalid)?;
    edits.set_final(s, 0.).map_err(invalid)?;
    for &w in &words {
        edits.add_tr(s, Tr::new(w, 0, 1., s)).map_err(invalid)?;
    }
    for &r in &refs {
        edits.add_tr(s, Tr::new(0, r, 1., s)).map_err(invalid)?;
    }
    for &w in &words {
        for &r in &refs {
            edits
                .add_tr(s, Tr::new(w, r, if r == w { 0. } else { 1. }, s))
                .map_err(invalid)?;
        }
    }
    // OpenFst 1.8 compares the opposite label second when sorting arcs.
    tr_sort(&mut edits, ILabelCompare {});
    tr_sort(&mut edits, OLabelCompare {});
    let mut edit_ref: Fst =
        compose::compose::<_, Fst, Fst, _, _, _>(&edits, &reference_fst).map_err(invalid)?;
    tr_sort(&mut edit_ref, OLabelCompare {});
    tr_sort(&mut edit_ref, ILabelCompare {});
    compose::compose::<_, Fst, Fst, _, _, _>(hyp, &edit_ref).map_err(invalid)
}

#[derive(Clone, Copy)]
struct Step {
    graph: f32,
    acoustic: f32,
    length: usize,
    previous: usize,
    source: usize,
    arc: Option<usize>, // None marks a final weight.
}

impl Step {
    fn extend(
        self,
        previous: usize,
        source: usize,
        arc: Option<usize>,
        graph: f32,
        acoustic: f32,
        ids: &[u32],
    ) -> Self {
        Self {
            graph: self.graph + graph,
            acoustic: self.acoustic + acoustic,
            length: self.length + ids.len(),
            previous,
            source,
            arc,
        }
    }

    fn history(self, trace: &[Self]) -> Vec<Self> {
        let mut path = Vec::new();
        let mut step = self;
        while step.previous != usize::MAX {
            path.push(step);
            step = trace[step.previous];
        }
        path.reverse();
        path
    }

    fn labels(self, trace: &[Self], lat: &KaldiLattice) -> Vec<u32> {
        let mut ids = Vec::with_capacity(self.length);
        for s in self.history(trace) {
            let state = &lat.states[s.source];
            ids.extend_from_slice(match s.arc {
                Some(i) => &state.1[i].4,
                None => &state.0.as_ref().unwrap().2,
            });
        }
        ids
    }

    fn better(self, old: Self, trace: &[Self], lat: &KaldiLattice) -> bool {
        let cmp = (self.graph + self.acoustic)
            .total_cmp(&(old.graph + old.acoustic))
            .then(self.graph.total_cmp(&old.graph))
            .then(self.length.cmp(&old.length));
        cmp.is_lt() || (cmp.is_eq() && self.labels(trace, lat) > old.labels(trace, lat))
    }
}

// Restrict original paths to the selected transcript, then minimize the original
// compact weights. This second optimization retains even zero-scored wildcards
// in the output lattice, together with transition IDs and acoustic/graph costs.
fn weighted_path(raw: &KaldiLattice, words: &[u32], wild: &HashSet<u32>) -> PyResult<KaldiLattice> {
    let mut lat = raw.factor()?;
    for (_, arcs) in &mut lat.states {
        arcs.sort_by_key(|(_, word, ..)| (if wild.contains(word) { 0 } else { *word }, *word));
    }
    let mut frontier = vec![BTreeMap::new(); lat.states.len()];
    let mut trace = vec![Step {
        previous: usize::MAX,
        source: lat.start,
        arc: None,
        graph: 0.,
        acoustic: 0.,
        length: 0,
    }];
    frontier[lat.start].insert(0usize, 0usize);
    let mut best: Option<Step> = None;
    for s in lat.order()? {
        for (pos, prev) in std::mem::take(&mut frontier[s]) {
            let from = trace[prev];
            if let Some((g, a, ids)) = &lat.states[s].0 {
                let cand = from.extend(prev, s, None, *g, *a, ids);
                if pos == words.len() && best.is_none_or(|old| cand.better(old, &trace, &lat)) {
                    best = Some(cand);
                }
            }
            for (i, (dest, w, g, a, ids)) in lat.states[s].1.iter().enumerate() {
                let next = if *w == 0 || wild.contains(w) {
                    pos
                } else if words.get(pos) == Some(w) {
                    pos + 1
                } else {
                    continue;
                };
                let cand = from.extend(prev, s, Some(i), *g, *a, ids);
                if frontier[*dest]
                    .get(&next)
                    .is_none_or(|&old| cand.better(trace[old], &trace, &lat))
                {
                    frontier[*dest].insert(next, trace.len());
                    trace.push(cand);
                }
            }
        }
    }
    let steps = best
        .ok_or_else(|| invalid("oracle path is absent from the original lattice"))?
        .history(&trace);
    let mut states = Vec::with_capacity(steps.len());
    for (i, step) in steps.into_iter().enumerate() {
        let state = &lat.states[step.source];
        if let Some(arc) = step.arc {
            let (_, w, g, a, ids) = &state.1[arc];
            states.push((None, vec![(i + 1, *w, *g, *a, ids.clone())]));
        } else {
            states.push((state.0.clone(), Vec::new()));
        }
    }
    Ok(KaldiLattice {
        start: 0,
        states,
        compact: true,
    })
}

#[pyfunction]
pub(crate) fn lattice_oracle(
    py: Python<'_>,
    lat: &KaldiLattice,
    reference: Vec<u32>,
    wildcards: HashSet<u32>,
    write_lattice: bool,
) -> PyResult<Option<Oracle>> {
    py.detach(|| {
        let raw = as_raw(lat);
        let hyp = word_fst(&raw, &wildcards)?;
        if hyp.start().is_none() {
            return Ok(None);
        }
        let graph = edit_graph(&hyp, &reference, &wildcards)?;
        if graph.start().is_none() {
            return Ok(None);
        }
        let best: Fst = shortest_path(&graph).map_err(invalid)?;
        let Some(mut s) = best.start() else {
            return Ok(None);
        };
        let mut words = Vec::new();
        let mut counts = [0; 3];
        while best.final_weight(s).map_err(invalid)?.is_none() {
            let arcs = best.get_trs(s).map_err(invalid)?;
            let [arc] = arcs.trs() else {
                return Err(invalid("expected a single oracle path"));
            };
            if arc.ilabel != 0 {
                words.push(arc.ilabel);
            }
            if arc.ilabel != arc.olabel {
                counts[if arc.olabel == 0 {
                    0
                } else if arc.ilabel == 0 {
                    1
                } else {
                    2
                }] += 1;
            }
            s = arc.nextstate;
        }
        let out = if write_lattice {
            Some(weighted_path(&raw, &words, &wildcards)?)
        } else {
            None
        };
        Ok(Some((words, counts, out)))
    })
}
