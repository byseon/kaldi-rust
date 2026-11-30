//! Sparse Gaussian-level posteriors shared by SAT adaptation and MLLT.
use crate::align_cli::_AlignmentModel;
use crate::feature_archive::codec;
use crate::kaldi_random::Random;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;

pub(crate) type GaussPost = Vec<Vec<(usize, Vec<f32>)>>;

#[pyclass]
pub(crate) struct GpostComputer {
    threshold: f32,
    random: Random,
    pdfs: Vec<(usize, f32)>,
    responsibilities: Vec<f64>,
    weights: Vec<f32>,
}

impl GpostComputer {
    pub(crate) fn visit_frame(
        &mut self,
        model: &_AlignmentModel,
        row: &[f64],
        posts: &[(usize, f32)],
        mut visit: impl FnMut(usize, &[f32]),
    ) -> PyResult<()> {
        self.pdfs.clear();
        for &(id, weight) in posts {
            let pdf = model
                .transitions
                .get(id.wrapping_sub(1))
                .ok_or_else(|| invalid("invalid transition ID in posterior"))?
                .pdf;
            if !weight.is_finite() {
                return Err(invalid("invalid posterior weight"));
            }
            if let Some((_, w)) = self.pdfs.iter_mut().find(|(p, _)| *p == pdf) {
                *w += weight;
            } else {
                self.pdfs.push((pdf, weight));
            }
        }
        for &(pdf, weight) in self.pdfs.iter().rev().filter(|(_, w)| *w != 0.) {
            model.models[pdf].score_frame(row, &mut self.responsibilities)?;
            self.weights.clear();
            self.weights.extend(
                self.responsibilities
                    .iter()
                    .map(|&v| self.random.prune(v as f32 * weight, self.threshold)),
            );
            if self.weights.iter().any(|&v| v != 0.) {
                visit(pdf, &self.weights);
            }
        }
        Ok(())
    }
}

#[pymethods]
impl GpostComputer {
    #[new]
    pub(crate) fn new(threshold: f32) -> PyResult<Self> {
        if !threshold.is_finite() || threshold < 0. {
            return Err(invalid("invalid Gaussian posterior pruning threshold"));
        }
        Ok(Self {
            threshold,
            random: Random(1),
            pdfs: Vec::new(),
            responsibilities: Vec::new(),
            weights: Vec::new(),
        })
    }

    fn compute(
        &mut self,
        py: Python<'_>,
        model: &_AlignmentModel,
        features: &[u8],
        posteriors: Vec<Vec<(usize, f32)>>,
    ) -> PyResult<Option<GaussPost>> {
        py.detach(|| {
            let matrix = codec::decode(features).map_err(invalid)?;
            if matrix.rows != posteriors.len() {
                return Ok(None);
            }
            if matrix.cols != model.models[0].dim() {
                return Err(invalid("feature/model dimension mismatch"));
            }
            let mut result = Vec::with_capacity(matrix.rows);
            for (row, post) in matrix.data.chunks_exact(matrix.cols).zip(posteriors) {
                let mut frame = Vec::new();
                self.visit_frame(model, row, &post, |id, weights| {
                    frame.push((id, weights.to_vec()))
                })?;
                result.push(frame);
            }
            Ok(Some(result))
        })
    }
}
