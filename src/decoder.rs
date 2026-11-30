//! Sparse, frame-synchronous 1-best search over a fixed Kaldi HCLG.
use crate::feature_archive::codec::{decode, Matrix};
use crate::gmm::{BinaryModel, DiagGmm};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::HashMap;
use std::rc::Rc;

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

#[derive(Default)]
struct Tokens {
    by_state: HashMap<StateId, usize>,
    entries: Vec<(StateId, Token)>,
}

impl Tokens {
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
            None => {
                let i = self.entries.len();
                self.by_state.insert(tr.nextstate, i);
                self.entries.push((tr.nextstate, token));
                Some(i)
            }
        }
    }

    fn epsilon_closure<F: ExpandedFst<TropicalWeight>>(
        &mut self,
        graph: &F,
        cutoff: f64,
    ) -> PyResult<()> {
        let mut pending: Vec<_> = (0..self.entries.len()).collect();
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

type BestPath = (Vec<Label>, Vec<Label>, bool);

#[pyclass(frozen)]
pub(crate) struct _GmmDecoder {
    pub(crate) pdfs: Vec<DiagGmm>,
    pub(crate) transition_pdfs: Vec<usize>,
    pub(crate) phone_starts: Vec<u32>,
    pub(crate) graph: Graph,
}

impl _GmmDecoder {
    fn search<F: ExpandedFst<TropicalWeight>>(
        &self,
        graph: &F,
        features: Matrix,
        options: &SearchOptions,
    ) -> PyResult<Option<BestPath>> {
        if features.rows == 0 {
            return Ok(None);
        }
        let Some(start) = graph.start() else {
            return Ok(None);
        };
        let mut active = Tokens::default();
        active.by_state.insert(start, 0);
        active.entries.push((
            start,
            Token {
                cost: 0.0,
                trace: None,
                eps_steps: 0,
            },
        ));
        active.epsilon_closure(graph, f64::INFINITY)?;
        let mut score_cache = vec![f32::NAN; self.pdfs.len()];
        let mut scratch = Vec::new();
        let mut costs = Vec::new();
        for frame in features.data.chunks_exact(features.cols) {
            self.pdfs[0].validate_frame(frame)?;
            score_cache.fill(f32::NAN);
            let mut acoustic = |label: Label| -> PyResult<f64> {
                let &pdf = self
                    .transition_pdfs
                    .get(label as usize - 1)
                    .ok_or_else(|| invalid("graph transition ID outside acoustic model"))?;
                if score_cache[pdf].is_nan() {
                    score_cache[pdf] = -options.acoustic_scale
                        * self.pdfs[pdf].score_frame(frame, &mut scratch)? as f32;
                }
                Ok(f64::from(score_cache[pdf]))
            };

            let Some((state, best)) = active
                .entries
                .iter()
                .min_by(|a, b| a.1.cost.total_cmp(&b.1.cost))
            else {
                return Ok(None);
            };
            costs.clear();
            costs.extend(active.entries.iter().map(|(_, t)| t.cost));
            let (cutoff, beam) = options.cutoffs(&mut costs, best.cost);
            let mut next_cutoff = f64::INFINITY;
            for arc in graph
                .get_trs(*state)
                .map_err(invalid)?
                .trs()
                .iter()
                .filter(|a| a.ilabel != 0)
            {
                let cost = best.cost + f64::from(*arc.weight.value()) + acoustic(arc.ilabel)?;
                next_cutoff = next_cutoff.min(cost + beam);
            }
            let mut next = Tokens::default();
            for (state, token) in active.entries.iter().rev() {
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
                    let cost = token.cost + f64::from(*arc.weight.value()) + acoustic(arc.ilabel)?;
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
        for (state, token) in &active.entries {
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
        let mut transitions = Vec::with_capacity(features.rows);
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
            let phone_starts = transitions
                .iter()
                .map(|t| {
                    if t.hmm_state == 0 && !t.self_loop {
                        t.phone as u32
                    } else {
                        0
                    }
                })
                .collect();
            let pdfs = input.pdfs()?;
            if transition_pdfs.iter().any(|&p| p >= pdfs.len()) {
                return Err(invalid("transition references missing acoustic pdf"));
            }
            let graph = if graph.get(8..14) == Some(b"vector") {
                Graph::Vector(VectorFst::load(graph).map_err(invalid)?)
            } else {
                Graph::Const(ConstFst::load(graph).map_err(invalid)?)
            };
            Ok(Self {
                pdfs,
                transition_pdfs,
                phone_starts,
                graph,
            })
        })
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
    fn decode(
        &self,
        py: Python<'_>,
        features: &[u8],
        acoustic_scale: f32,
        beam: f64,
        min_active: usize,
        max_active: usize,
        beam_delta: f64,
        allow_partial: bool,
    ) -> PyResult<Option<BestPath>> {
        if !acoustic_scale.is_finite()
            || acoustic_scale < 0.
            || !beam.is_finite()
            || beam <= 0.
            || !beam_delta.is_finite()
            || beam_delta < 0.
            || max_active <= 1
            || max_active <= min_active
        {
            return Err(invalid(
                "invalid acoustic scale, beam, or active-state limits",
            ));
        }
        py.detach(|| {
            let matrix = decode(features).map_err(invalid)?;
            let options = SearchOptions {
                beam,
                min_active,
                max_active,
                beam_delta,
                acoustic_scale,
                allow_partial,
            };
            match &self.graph {
                Graph::Vector(g) => self.search(g, matrix, &options),
                Graph::Const(g) => self.search(g, matrix, &options),
            }
        })
    }
}
