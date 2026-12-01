//! Sparse, frame-synchronous 1-best search over a fixed Kaldi HCLG.
use crate::feature_archive::codec::{decode, Matrix};
use crate::gmm::{BinaryModel, DecoderFrame, DiagGmm};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn invalid(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

struct Trace {
    previous: Option<Rc<Trace>>,
    transition: Label,
    word: Label,
}

// Long utterances can leave a long uniquely-owned prefix when the beam is cleared.
impl Drop for Trace {
    fn drop(&mut self) {
        let mut previous = self.previous.take();
        while let Some(link) = previous.and_then(|p| Rc::try_unwrap(p).ok()) {
            let mut link = link;
            previous = link.previous.take();
        }
    }
}

struct Token {
    cost: f64,
    trace: Option<Rc<Trace>>,
    eps_steps: usize,
}

struct Tokens {
    by_state: HashMap<StateId, usize>,
    entries: Vec<(StateId, Token)>,
    bucket_count: usize,
    last_in_bucket: HashMap<usize, usize>,
    links: Vec<usize>,
    tail: usize,
}

impl Tokens {
    const END: usize = usize::MAX;

    fn new(bucket_count: usize) -> Self {
        Self {
            by_state: HashMap::new(),
            entries: Vec::new(),
            bucket_count,
            last_in_bucket: HashMap::new(),
            links: Vec::new(),
            tail: Self::END,
        }
    }

    // Kaldi's HashList appends a new bucket to the list and inserts a
    // colliding state immediately after the previous tail of that bucket.
    fn insert(&mut self, state: StateId, token: Token) -> usize {
        let index = self.entries.len();
        let previous = self
            .last_in_bucket
            .insert(state as usize % self.bucket_count, index)
            .unwrap_or(self.tail);
        let next = if previous == Self::END {
            Self::END
        } else {
            self.links[previous]
        };
        if previous != Self::END {
            self.links[previous] = index;
        }
        if next == Self::END {
            self.tail = index;
        }
        self.links.push(next);
        self.entries.push((state, token));
        self.by_state.insert(state, index);
        index
    }

    fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors((!self.entries.is_empty()).then_some(0), |&i| {
            (self.links[i] != Self::END).then_some(self.links[i])
        })
    }

    fn offer(&mut self, tr: &Tr<TropicalWeight>, cost: f64, parent: &Token) -> Option<usize> {
        let index = self.by_state.get(&tr.nextstate).copied();
        if index.is_some_and(|i| self.entries[i].1.cost <= cost) {
            return None;
        }
        let token = Token {
            cost,
            trace: Some(Rc::new(Trace {
                previous: parent.trace.clone(),
                transition: tr.ilabel,
                word: tr.olabel,
            })),
            eps_steps: if tr.ilabel == 0 {
                parent.eps_steps + 1
            } else {
                0
            },
        };
        match index {
            Some(i) => {
                self.entries[i].1 = token;
                Some(i)
            }
            None => Some(self.insert(tr.nextstate, token)),
        }
    }

    fn epsilon_closure<F: ExpandedFst<TropicalWeight>>(
        &mut self,
        graph: &F,
        cutoff: f64,
    ) -> PyResult<()> {
        let mut pending: Vec<_> = self.indices().collect();
        while let Some(index) = pending.pop() {
            let (state, token) = &self.entries[index];
            if token.cost > cutoff {
                continue;
            }
            let arcs = graph.get_trs(*state).map_err(invalid)?;
            let parent = Token {
                cost: token.cost,
                trace: token.trace.clone(),
                eps_steps: token.eps_steps,
            };
            for arc in arcs.trs().iter().filter(|a| a.ilabel == 0) {
                let cost = parent.cost + f64::from(*arc.weight.value());
                if cost <= cutoff {
                    if let Some(i) = self.offer(arc, cost, &parent) {
                        if self.entries[i].1.eps_steps >= graph.num_states() {
                            return Err(invalid("negative-cost epsilon cycle"));
                        }
                        pending.push(i);
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) struct SearchOptions {
    pub(crate) beam: f64,
    pub(crate) min_active: usize,
    pub(crate) max_active: usize,
    pub(crate) beam_delta: f64,
    pub(crate) acoustic_scale: f32,
    pub(crate) allow_partial: bool,
}

fn rank(costs: &mut [f64], index: usize) -> f64 {
    if index >= costs.len() {
        return f64::INFINITY;
    }
    *costs.select_nth_unstable_by(index, f64::total_cmp).1
}

impl SearchOptions {
    pub(crate) fn cutoffs(&self, costs: &mut [f64], best: f64) -> (f64, f64) {
        let beam_cutoff = best + self.beam;
        let upper = rank(costs, self.max_active);
        if upper < beam_cutoff {
            return (upper, upper - best + self.beam_delta);
        }
        let lower = if self.min_active == 0 {
            best
        } else {
            rank(costs, self.min_active)
        };
        if lower > beam_cutoff {
            return (lower, lower - best + self.beam_delta);
        }
        (beam_cutoff, self.beam)
    }
}

pub(crate) enum Graph {
    Vector(VectorFst<TropicalWeight>),
    Const(ConstFst<TropicalWeight>),
}

impl Graph {
    pub(crate) fn load(graph: &[u8]) -> PyResult<Self> {
        if graph.get(8..14) == Some(b"vector") {
            Ok(Graph::Vector(VectorFst::load(graph).map_err(invalid)?))
        } else {
            Ok(Graph::Const(ConstFst::load(graph).map_err(invalid)?))
        }
    }
}

pub(crate) fn phone_starts(transitions: &[crate::align_cli::Transition]) -> Vec<u32> {
    transitions
        .iter()
        .map(|t| {
            if t.hmm_state == 0 && !t.self_loop {
                t.phone as u32
            } else {
                0
            }
        })
        .collect()
}

pub(crate) type BestPath = (Vec<Label>, Vec<Label>, bool);

#[pyclass]
pub(crate) struct _GmmDecoder {
    pub(crate) pdfs: Vec<DiagGmm>,
    pub(crate) transition_pdfs: Vec<usize>,
    pub(crate) phone_starts: Vec<u32>,
    pub(crate) graph: Graph,
    // FasterDecoder retains its grown table across utterances on a stream.
    faster_buckets: AtomicUsize,
}

impl Graph {
    pub(crate) fn best(
        &self,
        frames: usize,
        acoustic: impl FnMut(usize, Label) -> PyResult<f64>,
        options: &SearchOptions,
        hash_ratio: f32,
        buckets: &AtomicUsize,
    ) -> PyResult<Option<BestPath>> {
        match self {
            Self::Vector(g) => search(g, frames, acoustic, options, hash_ratio, buckets),
            Self::Const(g) => search(g, frames, acoustic, options, hash_ratio, buckets),
        }
    }
}

fn search<F: ExpandedFst<TropicalWeight>>(
    graph: &F,
    frames: usize,
    mut acoustic: impl FnMut(usize, Label) -> PyResult<f64>,
    options: &SearchOptions,
    hash_ratio: f32,
    buckets: &AtomicUsize,
) -> PyResult<Option<BestPath>> {
    if frames == 0 {
        return Ok(None);
    }
    let Some(start) = graph.start() else {
        return Ok(None);
    };
    let mut bucket_count = buckets.load(Ordering::Relaxed);
    let mut active = Tokens::new(bucket_count);
    active.insert(
        start,
        Token {
            cost: 0.0,
            trace: None,
            eps_steps: 0,
        },
    );
    active.epsilon_closure(graph, f64::from(f32::MAX))?;
    let mut costs = Vec::new();
    for frame_index in 0..frames {
        let Some((state, best)) = active
            .indices()
            .map(|i| &active.entries[i])
            .min_by(|a, b| a.1.cost.total_cmp(&b.1.cost))
        else {
            return Ok(None);
        };
        costs.clear();
        // FasterDecoder ranks BaseFloat copies for the active limits and
        // keeps the winning token's original double cost for the beam.
        costs.extend(active.entries.iter().map(|(_, t)| f64::from(t.cost as f32)));
        let (cutoff, beam) = options.cutoffs(&mut costs, best.cost);
        let beam = f64::from(beam as f32);
        let mut next_cutoff = f64::INFINITY;
        for arc in graph
            .get_trs(*state)
            .map_err(invalid)?
            .trs()
            .iter()
            .filter(|a| a.ilabel != 0)
        {
            let cost =
                best.cost + f64::from(*arc.weight.value()) + acoustic(frame_index, arc.ilabel)?;
            next_cutoff = next_cutoff.min(cost + beam);
        }
        bucket_count = bucket_count.max((active.entries.len() as f32 * hash_ratio) as usize);
        let mut next = Tokens::new(bucket_count);
        for (state, token) in active.indices().map(|i| &active.entries[i]) {
            if token.cost >= cutoff {
                continue;
            }
            for arc in graph
                .get_trs(*state)
                .map_err(invalid)?
                .trs()
                .iter()
                .filter(|a| a.ilabel != 0)
            {
                let cost = token.cost
                    + f64::from(*arc.weight.value())
                    + acoustic(frame_index, arc.ilabel)?;
                if cost < next_cutoff {
                    next_cutoff = next_cutoff.min(cost + beam);
                    next.offer(arc, cost, token);
                }
            }
        }
        next.epsilon_closure(graph, next_cutoff)?;
        active = next;
    }

    let mut best_final = None;
    let mut best_partial = None;
    buckets.fetch_max(bucket_count, Ordering::Relaxed);
    for (state, token) in active.indices().map(|i| &active.entries[i]) {
        if best_partial.is_none_or(|(cost, _)| token.cost < cost) {
            best_partial = Some((token.cost, token));
        }
        if let Some(weight) = graph.final_weight(*state).map_err(invalid)? {
            let cost = token.cost + f64::from(*weight.value());
            if cost.is_finite() && best_final.is_none_or(|(c, _)| cost < c) {
                best_final = Some((cost, token));
            }
        }
    }
    let reached_final = best_final.is_some();
    if !reached_final && !options.allow_partial {
        return Ok(None);
    }
    let Some((_, token)) = best_final.or(best_partial) else {
        return Ok(None);
    };
    let mut words = Vec::new();
    let mut transitions = Vec::with_capacity(frames);
    let mut trace = token.trace.as_deref();
    while let Some(link) = trace {
        if link.word != 0 {
            words.push(link.word);
        }
        if link.transition != 0 {
            transitions.push(link.transition);
        }
        trace = link.previous.as_deref();
    }
    words.reverse();
    transitions.reverse();
    Ok(Some((words, transitions, reached_final)))
}

impl _GmmDecoder {
    pub(crate) fn acoustic_costs<'a>(
        &'a self,
        features: &'a Matrix,
    ) -> impl FnMut(usize, u32) -> PyResult<f32> + 'a {
        let mut score_cache = vec![f32::NAN; self.pdfs.len()];
        let mut decoder_frame = DecoderFrame::default();
        let mut scratch = Vec::new();
        let mut last_frame = None;
        move |frame, label| {
            if last_frame != Some(frame) {
                decoder_frame
                    .set(&features.data[frame * features.cols..(frame + 1) * features.cols])?;
                score_cache.fill(f32::NAN);
                last_frame = Some(frame);
            }
            let pdf = *self
                .transition_pdfs
                .get(label as usize - 1)
                .ok_or_else(|| invalid("graph transition ID outside acoustic model"))?;
            if score_cache[pdf].is_nan() {
                score_cache[pdf] =
                    -self.pdfs[pdf].decoder_score(&decoder_frame, &mut scratch, -1.)?;
            }
            Ok(score_cache[pdf])
        }
    }
}

#[pymethods]
impl _GmmDecoder {
    #[new]
    fn new(py: Python<'_>, model: &[u8], graph: &[u8]) -> PyResult<Self> {
        py.detach(|| {
            let mut input = BinaryModel(
                model
                    .strip_prefix(b"\0B")
                    .ok_or_else(|| invalid("expected a binary GMM-HMM model"))?,
            );
            let transitions = input.transitions(0., 0.)?;
            let transition_pdfs: Vec<_> = transitions.iter().map(|t| t.pdf).collect();
            let phone_starts = phone_starts(&transitions);
            let pdfs = input.pdfs()?;
            if transition_pdfs.iter().any(|&p| p >= pdfs.len()) {
                return Err(invalid("transition references missing acoustic pdf"));
            }
            let graph = Graph::load(graph)?;
            Ok(Self {
                pdfs,
                transition_pdfs,
                phone_starts,
                graph,
                faster_buckets: AtomicUsize::new(1000),
            })
        })
    }

    fn set_graph(&mut self, py: Python<'_>, graph: &[u8]) -> PyResult<()> {
        self.graph = py.detach(|| Graph::load(graph))?;
        self.faster_buckets.store(1000, Ordering::Relaxed);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn raw_lattice(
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
    ) -> PyResult<Option<(crate::lattice::KaldiLattice, bool)>> {
        self.raw_search(
            py,
            features,
            acoustic_scale,
            beam,
            min_active,
            max_active,
            beam_delta,
            lattice_beam,
            allow_partial,
            prune_interval,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(features, acoustic_scale, beam, min_active, max_active, beam_delta, allow_partial, hash_ratio=2.0))]
    fn decode(
        &self,
        py: Python<'_>,
        features: &[u8],
        acoustic_scale: f32,
        beam: f32,
        min_active: usize,
        max_active: usize,
        beam_delta: f32,
        allow_partial: bool,
        hash_ratio: f32,
    ) -> PyResult<Option<BestPath>> {
        if !acoustic_scale.is_finite()
            || acoustic_scale < 0.
            || !beam.is_finite()
            || beam <= 0.
            || !beam_delta.is_finite()
            || beam_delta < 0.
            || !hash_ratio.is_finite()
            || hash_ratio < 1.
            || max_active <= 1
            || max_active <= min_active
        {
            return Err(invalid(
                "invalid acoustic scale, beam, hash ratio, or active-state limits",
            ));
        }
        py.detach(|| {
            let matrix = decode(features).map_err(invalid)?;
            let options = SearchOptions {
                beam: f64::from(beam),
                min_active,
                max_active,
                beam_delta: f64::from(beam_delta),
                acoustic_scale,
                allow_partial,
            };
            let mut acoustic = self.acoustic_costs(&matrix);
            self.graph.best(
                matrix.rows,
                |frame, label| Ok(f64::from(acoustic(frame, label)? * acoustic_scale)),
                &options,
                hash_ratio,
                &self.faster_buckets,
            )
        })
    }
}
