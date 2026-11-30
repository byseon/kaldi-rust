//! Frame-synchronous token lattice with alternate incoming arcs and backward pruning.
use crate::decoder::{Graph, SearchOptions, _GmmDecoder};
use crate::feature_archive::codec::{decode, Matrix};
use crate::lattice::KaldiLattice;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::HashMap;

struct Edge {
    to: usize,
    tid: u32,
    word: u32,
    graph: f32,
    acoustic: f32,
}
impl Edge {
    fn cost(&self, scale: f32) -> f64 {
        f64::from(self.graph) + f64::from(self.acoustic * scale)
    }
}
struct Node {
    forward: f64,
    arcs: Vec<Edge>,
    final_cost: Option<f32>,
}
#[derive(Default)]
struct Layer {
    map: HashMap<StateId, usize>,
    nodes: Vec<(StateId, usize)>,
}
impl Layer {
    fn offer(&mut self, graph_state: StateId, cost: f64, lattice: &mut Vec<Node>) -> (usize, bool) {
        if let Some(&index) = self.map.get(&graph_state) {
            if cost < lattice[index].forward {
                lattice[index].forward = cost;
                return (index, true);
            }
            return (index, false);
        }
        let index = lattice.len();
        lattice.push(Node {
            forward: cost,
            arcs: Vec::new(),
            final_cost: None,
        });
        self.map.insert(graph_state, index);
        self.nodes.push((graph_state, index));
        (index, true)
    }

    fn epsilon<F: ExpandedFst<TropicalWeight>>(
        &mut self,
        graph: &F,
        lattice: &mut Vec<Node>,
        cutoff: f64,
    ) -> PyResult<()> {
        let mut queue: Vec<_> = self.nodes.iter().map(|&(s, i)| (s, i, 0usize)).collect();
        while let Some((s, index, depth)) = queue.pop() {
            let forward = lattice[index].forward;
            if forward >= cutoff {
                continue;
            }
            for arc in graph
                .get_trs(s)
                .map_err(invalid)?
                .trs()
                .iter()
                .filter(|t| t.ilabel == 0)
            {
                let cost = forward + f64::from(*arc.weight.value());
                if cost < cutoff {
                    let (next, change) = self.offer(arc.nextstate, cost, lattice);
                    if change {
                        if depth + 1 >= graph.num_states() {
                            return Err(invalid("negative-cost epsilon cycle in decoding graph"));
                        }
                        queue.push((arc.nextstate, next, depth + 1));
                    }
                }
            }
        }
        // Emit each epsilon arc once, after its source's best cost stabilizes.
        for &(s, index) in &self.nodes {
            let node = &mut lattice[index];
            for arc in graph
                .get_trs(s)
                .map_err(invalid)?
                .trs()
                .iter()
                .filter(|t| t.ilabel == 0)
            {
                let g = *arc.weight.value();
                if node.forward + f64::from(g) < cutoff {
                    if let Some(&next) = self.map.get(&arc.nextstate) {
                        node.arcs.push(Edge {
                            to: next,
                            tid: 0,
                            word: arc.olabel,
                            graph: g,
                            acoustic: 0.,
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

// Every live end token retains all prefixes within the lattice beam of its best
// prefix. At end of utterance, absolute final costs replace these provisional bounds.
fn prune(
    nodes: &mut Vec<Node>,
    layer: &mut Layer,
    scale: f32,
    beam: f64,
    complete: bool,
) -> PyResult<()> {
    let mut links = vec![0u32; nodes.len()];
    for n in nodes.iter() {
        for e in &n.arcs {
            links[e.to] += 1;
        }
    }
    let mut order: Vec<_> = links
        .iter()
        .enumerate()
        .filter(|(_, x)| **x == 0)
        .map(|(i, _)| i)
        .collect();
    let mut i = 0;
    while i < order.len() {
        for edge in &nodes[order[i]].arcs {
            links[edge.to] -= 1;
            if links[edge.to] == 0 {
                order.push(edge.to);
            }
        }
        i += 1;
    }
    if order.len() != nodes.len() {
        return Err(invalid("epsilon cycle in token lattice"));
    }
    let mut backward = vec![f64::INFINITY; nodes.len()];
    let mut limit = 0.;
    if complete {
        limit = f64::INFINITY;
        for &(_, i) in &layer.nodes {
            if let Some(weight) = nodes[i].final_cost {
                backward[i] = f64::from(weight);
                limit = limit.min(nodes[i].forward + backward[i]);
            }
        }
    } else {
        for &(_, i) in &layer.nodes {
            backward[i] = -nodes[i].forward;
        }
    }
    for &s in order.iter().rev() {
        for e in &nodes[s].arcs {
            backward[s] = backward[s].min(e.cost(scale) + backward[e.to]);
        }
    }
    limit += beam;
    let mut map = vec![usize::MAX; nodes.len()];
    let mut target = 0;
    for (s, n) in nodes.iter().enumerate() {
        if n.forward + backward[s] <= limit {
            map[s] = target;
            target += 1;
        }
    }
    let mut s = 0;
    nodes.retain_mut(|n| {
        let alive = map[s] != usize::MAX;
        s += 1;
        if alive {
            n.arcs.retain_mut(|e| {
                let keep =
                    map[e.to] != usize::MAX && n.forward + e.cost(scale) + backward[e.to] <= limit;
                if keep {
                    e.to = map[e.to];
                }
                keep
            });
            if complete
                && n.final_cost
                    .is_some_and(|g| n.forward + f64::from(g) > limit)
            {
                n.final_cost = None;
            }
        }
        alive
    });
    layer.nodes.retain_mut(|(_, i)| {
        *i = map[*i];
        *i != usize::MAX
    });
    layer.map.clear();
    layer.map.extend(layer.nodes.iter().copied());
    Ok(())
}

impl _GmmDecoder {
    fn lattice_search<F: ExpandedFst<TropicalWeight>>(
        &self,
        graph: &F,
        features: Matrix,
        options: &SearchOptions,
        lattice_beam: f64,
        interval: usize,
    ) -> PyResult<Option<(KaldiLattice, bool)>> {
        let Some(start) = graph.start() else {
            return Ok(None);
        };
        if features.rows == 0 {
            return Ok(None);
        }
        let mut lattice = Vec::new();
        let mut active = Layer::default();
        active.offer(start, 0., &mut lattice);
        active.epsilon(graph, &mut lattice, options.beam)?;
        let mut scores = vec![f32::NAN; self.pdfs.len()];
        let mut decoder_frame = crate::gmm::DecoderFrame::default();
        let mut scratch = Vec::new();
        let mut costs = Vec::new();
        for (frame_index, frame) in features.data.chunks_exact(features.cols).enumerate() {
            decoder_frame.set(frame)?;
            scores.fill(f32::NAN);
            let mut acoustic = |label: u32| -> PyResult<f32> {
                let &pdf = self
                    .transition_pdfs
                    .get(label as usize - 1)
                    .ok_or_else(|| invalid("transition outside acoustic model"))?;
                if scores[pdf].is_nan() {
                    scores[pdf] =
                        -self.pdfs[pdf].decoder_score(&decoder_frame, &mut scratch, -1.)?;
                }
                Ok(scores[pdf])
            };
            let Some(&(best_state, best_index)) = active
                .nodes
                .iter()
                .min_by(|a, b| lattice[a.1].forward.total_cmp(&lattice[b.1].forward))
            else {
                return Ok(None);
            };
            let best = lattice[best_index].forward;
            costs.clear();
            costs.extend(active.nodes.iter().map(|&(_, i)| lattice[i].forward));
            let (cutoff, beam) = options.cutoffs(&mut costs, best);
            let mut next_cutoff = f64::INFINITY;
            for a in graph
                .get_trs(best_state)
                .map_err(invalid)?
                .trs()
                .iter()
                .filter(|t| t.ilabel != 0)
            {
                let cost = best
                    + f64::from(*a.weight.value())
                    + f64::from(acoustic(a.ilabel)? * options.acoustic_scale);
                next_cutoff = next_cutoff.min(cost + beam);
            }
            let mut next = Layer::default();
            for &(state, index) in active.nodes.iter().rev() {
                let fwd = lattice[index].forward;
                if fwd >= cutoff {
                    continue;
                }
                for a in graph
                    .get_trs(state)
                    .map_err(invalid)?
                    .trs()
                    .iter()
                    .filter(|t| t.ilabel != 0)
                {
                    let g = *a.weight.value();
                    let ac = acoustic(a.ilabel)?;
                    let candidate = fwd + f64::from(g) + f64::from(ac * options.acoustic_scale);
                    if candidate < next_cutoff {
                        next_cutoff = next_cutoff.min(candidate + beam);
                        let (to, _) = next.offer(a.nextstate, candidate, &mut lattice);
                        lattice[index].arcs.push(Edge {
                            to,
                            tid: a.ilabel,
                            word: a.olabel,
                            graph: g,
                            acoustic: ac,
                        });
                    }
                }
            }
            next.epsilon(graph, &mut lattice, next_cutoff)?;
            active = next;
            if (frame_index + 1) % interval == 0 && !active.nodes.is_empty() {
                prune(
                    &mut lattice,
                    &mut active,
                    options.acoustic_scale,
                    lattice_beam,
                    false,
                )?;
            }
        }
        let mut reached = false;
        for &(s, index) in &active.nodes {
            if let Some(w) = graph.final_weight(s).map_err(invalid)? {
                if w.value().is_finite() {
                    lattice[index].final_cost = Some(*w.value());
                    reached = true;
                }
            }
        }
        if !reached {
            if !options.allow_partial || active.nodes.is_empty() {
                return Ok(None);
            }
            for &(_, i) in &active.nodes {
                lattice[i].final_cost = Some(0.);
            }
        }
        prune(
            &mut lattice,
            &mut active,
            options.acoustic_scale,
            lattice_beam,
            true,
        )?;
        if lattice.is_empty() {
            return Ok(None);
        }
        let states = lattice
            .into_iter()
            .map(|n| {
                (
                    n.final_cost.map(|g| (g, 0., Vec::new())),
                    n.arcs
                        .into_iter()
                        .map(|e| {
                            (
                                e.to,
                                e.word,
                                e.graph,
                                e.acoustic,
                                if e.tid == 0 { Vec::new() } else { vec![e.tid] },
                            )
                        })
                        .collect(),
                )
            })
            .collect();
        Ok(Some((
            KaldiLattice {
                start: 0,
                states,
                compact: false,
            },
            reached,
        )))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn raw_search(
        &self,
        py: Python<'_>,
        features: &[u8],
        acoustic_scale: f32,
        beam: f64,
        min_active: usize,
        max_active: usize,
        beam_delta: f64,
        lattice_beam: f64,
        allow_partial: bool,
        prune_interval: usize,
    ) -> PyResult<Option<(KaldiLattice, bool)>> {
        if !acoustic_scale.is_finite()
            || acoustic_scale <= 0.
            || !beam.is_finite()
            || beam <= 0.
            || !beam_delta.is_finite()
            || beam_delta < 0.
            || max_active <= min_active
            || prune_interval == 0
            || !lattice_beam.is_finite()
            || lattice_beam <= 0.
        {
            return Err(invalid("invalid lattice decoder options"));
        }
        let opts = SearchOptions {
            beam,
            min_active,
            max_active,
            beam_delta,
            acoustic_scale,
            allow_partial,
        };
        py.detach(|| {
            let mat = decode(features).map_err(invalid)?;
            match &self.graph {
                Graph::Vector(g) => {
                    self.lattice_search(g, mat, &opts, lattice_beam, prune_interval)
                }
                Graph::Const(g) => self.lattice_search(g, mat, &opts, lattice_beam, prune_interval),
            }
        })
    }
}
