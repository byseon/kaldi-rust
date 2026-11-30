//! Exact DAG beam pruning and lossless factoring of epsilon-output chains.
use crate::lattice::{KaldiLattice, State};
use crate::train_graph_model::invalid;
use pyo3::prelude::*;

impl KaldiLattice {
    pub(crate) fn prune_beam(&self, beam: f64, scale: f32) -> PyResult<Self> {
        if !beam.is_finite() || beam < 0. || !scale.is_finite() {
            return Err(invalid("invalid beam or acoustic scale"));
        }
        let order = self.order()?;
        let mut ahead = vec![f64::INFINITY; order.len()];
        let mut back = vec![f64::INFINITY; order.len()];
        let cost = |g: f32, a: f32| f64::from(g) + f64::from(scale) * f64::from(a);
        ahead[self.start] = 0.;
        for &s in &order {
            for (d, _, g, a, _) in &self.states[s].1 {
                ahead[*d] = ahead[*d].min(ahead[s] + cost(*g, *a));
            }
        }
        for &s in order.iter().rev() {
            let mut best = self.states[s]
                .0
                .as_ref()
                .map_or(f64::INFINITY, |(g, a, _)| cost(*g, *a));
            for (d, _, g, a, _) in &self.states[s].1 {
                best = best.min(cost(*g, *a) + back[*d]);
            }
            back[s] = best;
        }
        let threshold = back[self.start] + beam;
        if !threshold.is_finite() {
            return Err(invalid("lattice has no accepting path"));
        }
        let mut map = vec![usize::MAX; order.len()];
        let mut states = Vec::new();
        for &s in &order {
            if ahead[s] + back[s] <= threshold {
                map[s] = states.len();
                states.push((None, Vec::new()));
            }
        }
        for &s in &order {
            if map[s] == usize::MAX {
                continue;
            }
            let (fw, arcs) = &self.states[s];
            let (f, a) = &mut states[map[s]];
            *f = fw
                .as_ref()
                .filter(|(g, ac, _)| ahead[s] + cost(*g, *ac) <= threshold)
                .cloned();
            for (d, w, g, ac, ids) in arcs {
                if map[*d] != usize::MAX && ahead[s] + cost(*g, *ac) + back[*d] <= threshold {
                    a.push((map[*d], *w, *g, *ac, ids.clone()));
                }
            }
        }
        Ok(Self {
            start: map[self.start],
            states,
            compact: self.compact,
        })
    }

    pub(crate) fn factor(&self) -> PyResult<Self> {
        if self.compact {
            return Ok(self.clone());
        }
        let order = self.order()?;
        let mut incoming = vec![0u32; order.len()];
        for (_, arcs) in &self.states {
            for (d, ..) in arcs {
                incoming[*d] += 1;
            }
        }
        let mut map = vec![usize::MAX; order.len()];
        let mut states: Vec<State> = Vec::new();
        for &s in &order {
            let (fw, arcs) = &self.states[s];
            if s == self.start
                || fw.is_some()
                || arcs.len() != 1
                || incoming[s] != 1
                || arcs[0].1 != 0
            {
                map[s] = states.len();
                states.push((fw.clone(), Vec::new()));
            }
        }
        for &s in &order {
            if map[s] == usize::MAX {
                continue;
            }
            for (d, w, g, a, seq) in &self.states[s].1 {
                let (mut dest, mut graph, mut ac, mut ids) = (*d, *g, *a, seq.clone());
                while map[dest] == usize::MAX {
                    let (next, _, ng, na, extra) = &self.states[dest].1[0];
                    graph += ng;
                    ac += na;
                    ids.extend(extra);
                    dest = *next;
                }
                states[map[s]].1.push((map[dest], *w, graph, ac, ids));
            }
        }
        Ok(Self {
            start: map[self.start],
            states,
            compact: true,
        })
    }
}
