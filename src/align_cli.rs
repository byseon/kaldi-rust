//! Transition-model interpretation and compiled-graph diagonal GMM alignment.
use crate::feature_archive::codec;
use crate::gmm::{BinaryModel, DiagGmm};
use crate::viterbi::{search, Arc, LabeledAlignment, State};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::{HashMap, HashSet};

fn invalid(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

pub(crate) struct Transition {
    pub(crate) phone: usize,
    pub(crate) pdf: usize,
    pub(crate) transition_state: usize,
    pub(crate) self_loop: bool,
    pub(crate) final_transition: bool,
    pub(crate) pdf_class: i32,
    pub(crate) can_begin_phone: bool,
    pub(crate) cost: f64,
    pub(crate) hmm_state: usize,
}

impl<'a> BinaryModel<'a> {
    pub(crate) fn transitions(
        &mut self,
        trans_scale: f32,
        loop_scale: f32,
    ) -> PyResult<Vec<Transition>> {
        self.transition_data(trans_scale, loop_scale)
            .map(|(transitions, _)| transitions)
    }

    pub(crate) fn transition_data(
        &mut self,
        trans_scale: f32,
        loop_scale: f32,
    ) -> PyResult<(Vec<Transition>, &'a [u8])> {
        let (topology, probs, probability_object) = crate::train_graph_model::Topology::read(self)?;
        let mut result = Vec::new();
        for (tuple_id, (phone, state, forward, looping)) in
            topology.tuples.iter().copied().enumerate()
        {
            let entry = topology.entry(phone)?;
            let dests = &entry
                .get(state)
                .ok_or_else(|| invalid("missing topology state"))?
                .arcs;
            let first = result.len() + 1; // Kaldi's log-probability vector has an unused slot zero.
            let group = probs
                .get(first..first + dests.len())
                .ok_or_else(|| invalid("short transition log-probability vector"))?;
            let log_leave = dests
                .iter()
                .position(|&(d, _)| d == state)
                .map_or(0.0, |i| {
                    let p = 1.0 - (group[i] as f32).exp();
                    if p <= 0.0 {
                        1.0e-10_f32.ln()
                    } else {
                        p.ln()
                    }
                });
            for (&(dest, _), &p) in dests.iter().zip(group) {
                let p = p as f32;
                if !p.is_finite() || p > 0.0 {
                    return Err(invalid("invalid transition log probability"));
                }
                let self_loop = dest == state;
                let scaled = if self_loop || trans_scale == loop_scale {
                    loop_scale * p
                } else {
                    loop_scale * log_leave + trans_scale * (p - log_leave)
                };
                result.push(Transition {
                    hmm_state: state,
                    phone,
                    pdf_class: if self_loop {
                        entry[state].looping
                    } else {
                        entry[state].forward
                    },
                    can_begin_phone: state == 0 || entry[0].forward == -1,
                    transition_state: tuple_id + 1,
                    self_loop,
                    final_transition: dest == entry.len() - 1,
                    pdf: if self_loop { looping } else { forward },
                    cost: -f64::from(scaled),
                });
            }
        }
        if result.len() + 1 != probs.len() {
            return Err(invalid("transition count and log probabilities differ"));
        }
        Ok((result, probability_object))
    }
}

#[pyclass(frozen)]
pub(crate) struct _AlignmentModel {
    pub(crate) transitions: Vec<Transition>,
    pub(crate) models: Vec<DiagGmm>,
}

#[pymethods]
impl _AlignmentModel {
    #[new]
    fn new(
        py: Python<'_>,
        model: &[u8],
        transition_scale: f32,
        self_loop_scale: f32,
    ) -> PyResult<Self> {
        py.detach(|| {
            if !transition_scale.is_finite() || !self_loop_scale.is_finite() {
                return Err(invalid("transition and self-loop scales must be finite"));
            }
            let data = model
                .strip_prefix(b"\0B")
                .ok_or_else(|| invalid("expected a binary Kaldi GMM-HMM model"))?;
            let mut reader = BinaryModel(data);
            let transitions = reader.transitions(transition_scale, self_loop_scale)?;
            let models = reader.pdfs()?;
            if transitions.iter().any(|t| t.pdf >= models.len()) {
                return Err(invalid("transition ID points outside acoustic model"));
            }
            Ok(Self {
                transitions,
                models,
            })
        })
    }

    fn info(&self) -> (usize, usize, usize, usize, usize, usize) {
        let (phones, pdfs, ids, states) =
            crate::phone_alignment::transition_info(&self.transitions);
        let gaussians = self.models.iter().map(|p| p.num_gaussians()).sum();
        (phones, pdfs, ids, states, self.models[0].dim(), gaussians)
    }

    fn phone_pdfs(&self, phones: HashSet<usize>) -> Vec<usize> {
        let mut ids: Vec<usize> = self
            .transitions
            .iter()
            .filter(|t| phones.contains(&t.phone))
            .map(|t| t.pdf)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Acoustic contribution for the transition selected at each frame.
    fn frame_log_likelihoods(
        &self,
        py: Python<'_>,
        features: &[u8],
        ids: Vec<usize>,
    ) -> PyResult<Vec<f32>> {
        py.detach(|| {
            let matrix = codec::decode(features).map_err(invalid)?;
            if matrix.rows != ids.len() || matrix.cols != self.models[0].dim() {
                return Err(invalid("features and alignment dimensions differ"));
            }
            let mut scratch = Vec::new();
            matrix
                .data
                .chunks_exact(matrix.cols)
                .zip(ids)
                .map(|(frame, id)| {
                    let transition = id
                        .checked_sub(1)
                        .and_then(|i| self.transitions.get(i))
                        .ok_or_else(|| invalid("invalid transition ID"))?;
                    self.models[transition.pdf]
                        .score_frame(frame, &mut scratch)
                        .map(|v| v as f32)
                })
                .collect()
        })
    }

    #[pyo3(signature = (graph, features, acoustic_scale, beam, retry_beam, careful=false))]
    #[allow(clippy::too_many_arguments)]
    fn align(
        &self,
        py: Python<'_>,
        graph: &[u8],
        features: &[u8],
        acoustic_scale: f64,
        beam: f64,
        retry_beam: f64,
        careful: bool,
    ) -> PyResult<Option<(Vec<usize>, f64)>> {
        Ok(self
            .align_with_words(
                py,
                graph,
                features,
                acoustic_scale,
                beam,
                retry_beam,
                careful,
            )?
            .map(|(ids, _, score)| (ids, score)))
    }

    #[pyo3(signature = (graph, features, acoustic_scale, beam, retry_beam, careful=false))]
    #[allow(clippy::too_many_arguments)]
    fn align_with_words(
        &self,
        py: Python<'_>,
        graph: &[u8],
        features: &[u8],
        acoustic_scale: f64,
        beam: f64,
        retry_beam: f64,
        careful: bool,
    ) -> PyResult<Option<LabeledAlignment>> {
        py.detach(|| {
            let mut scratch = Vec::new();
            align_frames(
                graph,
                features,
                &self.transitions,
                acoustic_scale,
                beam,
                retry_beam,
                careful,
                |matrix, ids| {
                    matrix
                        .data
                        .chunks_exact(matrix.cols)
                        .map(|frame| {
                            self.models[0].validate_frame(frame)?;
                            ids.iter()
                                .map(|&pdf| self.models[pdf].score_frame(frame, &mut scratch))
                                .collect()
                        })
                        .collect()
                },
            )
        })
    }
}

#[pyclass(frozen)]
struct _MappedAligner {
    transitions: Vec<Transition>,
    num_pdfs: usize,
}

#[pymethods]
impl _MappedAligner {
    #[new]
    fn new(model: &[u8], transition_scale: f32, self_loop_scale: f32) -> PyResult<Self> {
        if !transition_scale.is_finite() || !self_loop_scale.is_finite() {
            return Err(invalid("transition and self-loop scales must be finite"));
        }
        let data = model
            .strip_prefix(b"\0B")
            .ok_or_else(|| invalid("expected binary transition model"))?;
        let transitions = BinaryModel(data).transitions(transition_scale, self_loop_scale)?;
        let num_pdfs = transitions.iter().map(|t| t.pdf + 1).max().unwrap_or(0);
        Ok(Self {
            transitions,
            num_pdfs,
        })
    }

    #[pyo3(signature = (graph, loglikes, acoustic_scale, beam, retry_beam, careful=false))]
    #[allow(clippy::too_many_arguments)]
    fn align(
        &self,
        py: Python<'_>,
        graph: &[u8],
        loglikes: &[u8],
        acoustic_scale: f64,
        beam: f64,
        retry_beam: f64,
        careful: bool,
    ) -> PyResult<Option<(Vec<usize>, f64)>> {
        Ok(self
            .align_with_words(
                py,
                graph,
                loglikes,
                acoustic_scale,
                beam,
                retry_beam,
                careful,
            )?
            .map(|(ids, _, score)| (ids, score)))
    }

    #[pyo3(signature = (graph, loglikes, acoustic_scale, beam, retry_beam, careful=false))]
    #[allow(clippy::too_many_arguments)]
    fn align_with_words(
        &self,
        py: Python<'_>,
        graph: &[u8],
        loglikes: &[u8],
        acoustic_scale: f64,
        beam: f64,
        retry_beam: f64,
        careful: bool,
    ) -> PyResult<Option<LabeledAlignment>> {
        py.detach(|| {
            align_frames(
                graph,
                loglikes,
                &self.transitions,
                acoustic_scale,
                beam,
                retry_beam,
                careful,
                |matrix, ids| {
                    if matrix.cols != self.num_pdfs {
                        return Err(invalid(format!(
                            "expected {} pdf columns, got {}",
                            self.num_pdfs, matrix.cols
                        )));
                    }
                    Ok(matrix
                        .data
                        .chunks_exact(matrix.cols)
                        .map(|frame| {
                            ids.iter()
                                .map(|&pdf| f64::from(frame[pdf] as f32))
                                .collect()
                        })
                        .collect())
                },
            )
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn align_frames(
    graph: &[u8],
    input: &[u8],
    transitions: &[Transition],
    acoustic_scale: f64,
    beam: f64,
    retry_beam: f64,
    careful: bool,
    score: impl FnOnce(&codec::Matrix, &[usize]) -> PyResult<Vec<Vec<f64>>>,
) -> PyResult<Option<LabeledAlignment>> {
    if !acoustic_scale.is_finite()
        || acoustic_scale <= 0.0
        || beam.is_nan()
        || beam <= 0.0
        || retry_beam.is_nan()
        || (retry_beam != 0.0 && retry_beam <= beam)
    {
        return Err(invalid("invalid acoustic scale or alignment beams"));
    }
    let matrix = codec::decode(input).map_err(invalid)?;
    if matrix.rows == 0 {
        return Ok(None);
    }
    let mut fst = VectorFst::<TropicalWeight>::load(graph).map_err(invalid)?;
    let Some(start) = fst.start().map(|v| v as usize) else {
        return Ok(None);
    };
    if start >= fst.num_states() {
        return Err(invalid("FST start out of range"));
    }
    if careful {
        // Append a non-final second copy to compete with alignments that finish early.
        let mut tail = fst.clone();
        for s in 0..tail.num_states() {
            tail.delete_final_weight(s as StateId).map_err(invalid)?;
        }
        let join = tail.add_state();
        tail.add_tr(join, Tr::new(0, 0, TropicalWeight::one(), start as StateId))
            .map_err(invalid)?;
        tail.set_start(join).map_err(invalid)?;
        tail.set_final(join, TropicalWeight::one())
            .map_err(invalid)?;
        rustfst::algorithms::concat::concat(&mut fst, &tail).map_err(invalid)?;
    }
    let mut states = Vec::with_capacity(fst.num_states());
    let mut pdf_ids = Vec::new();
    let mut columns = HashMap::new();
    for s in fst.states_iter() {
        let mut state = State {
            final_cost: fst
                .final_weight(s)
                .map_err(invalid)?
                .map(|w| f64::from(*w.value())),
            ..State::default()
        };
        for tr in fst.get_trs(s).map_err(invalid)?.trs() {
            let (dest, transition, weight) = (
                tr.nextstate as usize,
                tr.ilabel as usize,
                f64::from(*tr.weight.value()),
            );
            if dest >= fst.num_states() || weight.is_nan() || weight == f64::NEG_INFINITY {
                return Err(invalid("invalid compiled graph arc"));
            }
            if transition == 0 {
                state.epsilons.push((dest, weight, tr.olabel));
                continue;
            }
            let t = transitions
                .get(transition - 1)
                .ok_or_else(|| invalid("unknown graph transition ID"))?;
            let pdf = *columns.entry(t.pdf).or_insert_with(|| {
                pdf_ids.push(t.pdf);
                pdf_ids.len() - 1
            });
            state.emitting.push(Arc {
                dest,
                transition,
                word: tr.olabel,
                pdf,
                cost: weight + t.cost,
            });
        }
        states.push(state);
    }
    let scores = score(&matrix, &pdf_ids)?;
    let mut result = search(&states, start, &scores, acoustic_scale, beam, 20).map_err(invalid)?;
    if result.is_none() && retry_beam != 0.0 {
        result =
            search(&states, start, &scores, acoustic_scale, retry_beam, 20).map_err(invalid)?;
    }
    Ok(result)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<_MappedAligner>()?;
    module.add_class::<_AlignmentModel>()
}
