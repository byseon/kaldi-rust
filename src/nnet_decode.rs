//! Search a transition-ID graph using neural-network pdf log likelihoods.
use crate::decoder::{phone_starts, BestPath, Graph, SearchOptions};
use crate::feature_archive::codec::{decode, Matrix};
use crate::gmm::BinaryModel;
use crate::lattice::KaldiLattice;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use std::sync::atomic::AtomicUsize;

#[pyclass(frozen)]
pub(crate) struct _MappedLatticeDecoder {
    graph: Graph,
    transition_pdfs: Vec<usize>,
    pub(crate) phone_starts: Vec<u32>,
    pdfs: usize,
    buckets: AtomicUsize,
}

impl _MappedLatticeDecoder {
    fn scores(&self, object: &[u8]) -> PyResult<Matrix> {
        let scores = decode(object).map_err(invalid)?;
        if scores.rows != 0 && scores.cols != self.pdfs {
            return Err(invalid(
                "score matrix dimension differs from acoustic model",
            ));
        }
        if !scores.data.iter().all(|x| (*x as f32).is_finite()) {
            return Err(invalid("non-finite neural-network acoustic score"));
        }
        Ok(scores)
    }

    fn cost(&self, scores: &Matrix, frame: usize, tid: u32) -> PyResult<f32> {
        let pdf = self
            .transition_pdfs
            .get(tid as usize - 1)
            .ok_or_else(|| invalid("graph transition ID outside acoustic model"))?;
        Ok(-scores.data[frame * self.pdfs + pdf] as f32)
    }
}

#[pymethods]
impl _MappedLatticeDecoder {
    #[new]
    fn new(py: Python<'_>, transitions: &[u8], graph: &[u8], pdfs: usize) -> PyResult<Self> {
        py.detach(|| {
            let mut reader = BinaryModel(
                transitions
                    .strip_prefix(b"\0B")
                    .ok_or_else(|| invalid("expected a binary transition model"))?,
            );
            let labels = reader.transitions(0., 0.)?;
            if labels.iter().any(|t| t.pdf >= pdfs) || pdfs == 0 {
                return Err(invalid(
                    "transition references a missing neural-network pdf",
                ));
            }
            Ok(Self {
                graph: Graph::load(graph)?,
                transition_pdfs: labels.iter().map(|t| t.pdf).collect(),
                phone_starts: phone_starts(&labels),
                pdfs,
                buckets: AtomicUsize::new(1000),
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_scores(
        &self,
        py: Python<'_>,
        scores: &[u8],
        acoustic_scale: f32,
        beam: f64,
        min_active: usize,
        max_active: usize,
        beam_delta: f64,
        allow_partial: bool,
    ) -> PyResult<Option<BestPath>> {
        let options = SearchOptions {
            beam,
            min_active,
            max_active,
            beam_delta,
            acoustic_scale,
            allow_partial,
        };
        if !acoustic_scale.is_finite()
            || acoustic_scale <= 0.
            || !beam.is_finite()
            || beam <= 0.
            || !beam_delta.is_finite()
            || beam_delta < 0.
            || max_active <= min_active
        {
            return Err(invalid("invalid one-best decoder options"));
        }
        py.detach(|| {
            let matrix = self.scores(scores)?;
            self.graph.best(
                matrix.rows,
                |frame, tid| Ok(f64::from(self.cost(&matrix, frame, tid)? * acoustic_scale)),
                &options,
                2.,
                &self.buckets,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn raw_lattice(
        &self,
        py: Python<'_>,
        scores: &[u8],
        acoustic_scale: f32,
        beam: f64,
        min_active: usize,
        max_active: usize,
        beam_delta: f64,
        lattice_beam: f64,
        allow_partial: bool,
        prune_interval: usize,
    ) -> PyResult<Option<(KaldiLattice, bool)>> {
        let options = SearchOptions {
            beam,
            min_active,
            max_active,
            beam_delta,
            acoustic_scale,
            allow_partial,
        };
        py.detach(|| {
            let matrix = self.scores(scores)?;
            self.graph.lattice(
                matrix.rows,
                |frame, tid| self.cost(&matrix, frame, tid),
                &options,
                lattice_beam,
                prune_interval,
            )
        })
    }
}
