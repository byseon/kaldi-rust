//! Sufficient statistics shared by aligned GMM training jobs.
use crate::align_cli::_AlignmentModel;
use crate::feature_archive::codec;
use crate::gmm::{put_float, put_size, BinaryModel, DiagGmmStats};
use crate::phone_alignment::Posterior;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn invalid(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

#[pyclass]
pub(crate) struct GmmAccumulators {
    transitions: Vec<f64>,
    pdfs: Vec<DiagGmmStats>,
    loaded_log_like: f64,
    frames: f64,
}

#[pymethods]
impl GmmAccumulators {
    #[new]
    #[pyo3(signature = (model, output_dim=None))]
    fn new(model: &_AlignmentModel, output_dim: Option<usize>) -> PyResult<Self> {
        if output_dim == Some(0) {
            return Err(invalid("empty output feature dimension"));
        }
        Ok(Self {
            transitions: vec![0.; 1 + model.transitions.len()],
            pdfs: model
                .models
                .iter()
                .map(|p| DiagGmmStats::zeros(p.num_gaussians(), output_dim.unwrap_or(p.dim())))
                .collect(),
            loaded_log_like: 0.,
            frames: 0.,
        })
    }

    fn accumulate(
        &mut self,
        py: Python<'_>,
        model: &_AlignmentModel,
        features: &[u8],
        alignment: Vec<usize>,
    ) -> PyResult<bool> {
        py.detach(|| {
            let matrix = codec::decode(features).map_err(invalid)?;
            if matrix.rows != alignment.len() {
                return Ok(false);
            }
            if matrix.cols != model.models[0].dim()
                || self.transitions.len() != model.transitions.len() + 1
                || self.pdfs.len() != model.models.len()
            {
                return Err(invalid("model and accumulator dimension mismatch"));
            }
            let pdf_ids = alignment
                .iter()
                .map(|&id| {
                    model
                        .transitions
                        .get(id.wrapping_sub(1))
                        .map(|t| t.pdf)
                        .ok_or_else(|| invalid("unknown transition ID"))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let mut posterior = Vec::new();
            for ((&tid, pdf_id), row) in alignment
                .iter()
                .zip(pdf_ids)
                .zip(matrix.data.chunks_exact(matrix.cols))
            {
                let pdf = &model.models[pdf_id];
                let stats = &mut self.pdfs[pdf_id];
                if stats.occupancy.len() != pdf.num_gaussians()
                    || stats.first_moments[0].len() != pdf.dim()
                {
                    return Err(invalid("model and accumulator Gaussian shapes differ"));
                }
                posterior.resize(pdf.num_gaussians(), 0.);
                pdf.accumulate_frame(row, 1., stats, &mut posterior)?;
                self.transitions[tid] += 1.;
            }
            self.frames += matrix.rows as f64;
            Ok(true)
        })
    }

    /// Accumulate a Kaldi transition posterior, optionally selecting the numerator
    /// (positive=true) or absolute denominator mass (positive=false) for MMI.
    #[pyo3(signature=(model, features, post, positive=None))]
    fn accumulate_posterior(
        &mut self,
        py: Python<'_>,
        model: &_AlignmentModel,
        features: &[u8],
        post: Posterior,
        positive: Option<bool>,
    ) -> PyResult<bool> {
        py.detach(|| {
            let matrix = codec::decode(features).map_err(invalid)?;
            if matrix.rows != post.len() {
                return Ok(false);
            }
            if matrix.rows == 0 {
                return Ok(true);
            }
            if matrix.cols != model.models[0].dim()
                || self.pdfs.len() != model.models.len()
                || self.transitions.len() != model.transitions.len() + 1
                || self.pdfs.iter().zip(&model.models).any(|(s, p)| {
                    s.occupancy.len() != p.num_gaussians()
                        || s.first_moments[0].len() != matrix.cols
                })
            {
                return Err(invalid("incompatible features, model or accumulator"));
            }
            let mut scratch = Vec::new();
            let mut masses = std::collections::BTreeMap::<usize, f32>::new();
            for (frame, posterior) in matrix.data.chunks_exact(matrix.cols).zip(post) {
                masses.clear();
                for (tid, weight) in posterior {
                    let id = usize::try_from(tid).map_err(invalid)?;
                    let pdf = model
                        .transitions
                        .get(id.wrapping_sub(1))
                        .ok_or_else(|| invalid("unknown transition ID"))?
                        .pdf;
                    if !weight.is_finite() {
                        return Err(invalid("nonfinite posterior weight"));
                    }
                    if positive.is_some_and(|keep| (weight > 0.) != keep) {
                        continue;
                    }
                    let mass = if positive.is_some() {
                        weight.abs()
                    } else {
                        weight
                    };
                    self.transitions[id] += f64::from(mass);
                    *masses.entry(pdf).or_default() += mass;
                }
                for (&id, &mass) in &masses {
                    scratch.resize(model.models[id].num_gaussians(), 0.);
                    model.models[id].accumulate_frame(
                        frame,
                        mass.into(),
                        &mut self.pdfs[id],
                        &mut scratch,
                    )?;
                    self.frames += f64::from(mass);
                }
            }
            Ok(true)
        })
    }

    /// Score with speaker-adapted features and estimate moments in a second
    /// feature space. Each frame can carry several weighted transitions.
    fn accumulate_two_features(
        &mut self,
        py: Python<'_>,
        model: &_AlignmentModel,
        scoring: &[u8],
        statistics: &[u8],
        post: Posterior,
    ) -> PyResult<bool> {
        py.detach(|| {
            let a = codec::decode(scoring).map_err(invalid)?;
            let b = codec::decode(statistics).map_err(invalid)?;
            if a.rows != b.rows || a.rows != post.len() {
                return Ok(false);
            }
            if a.cols == 0
                || b.cols == 0
                || a.cols != model.models[0].dim()
                || self.transitions.len() != model.transitions.len() + 1
                || self.pdfs.len() != model.models.len()
                || self.pdfs.iter().zip(&model.models).any(|(stats, pdf)| {
                    stats.occupancy.len() != pdf.num_gaussians()
                        || stats.first_moments[0].len() != b.cols
                })
                || b.data.iter().any(|x| !x.is_finite())
            {
                return Err(invalid("incompatible features, model or accumulator"));
            }
            let mut by_pdf: Vec<(usize, f32)> = Vec::new();
            let mut components = Vec::new();
            for ((frame, target), transitions) in a
                .data
                .chunks_exact(a.cols)
                .zip(b.data.chunks_exact(b.cols))
                .zip(post)
            {
                by_pdf.clear();
                for (tid, weight) in transitions {
                    let id = usize::try_from(tid).map_err(invalid)?;
                    let pdf = model
                        .transitions
                        .get(id.wrapping_sub(1))
                        .ok_or_else(|| invalid("unknown transition ID"))?
                        .pdf;
                    if !weight.is_finite() || weight < 0. {
                        return Err(invalid("expected finite nonnegative posterior mass"));
                    }
                    self.transitions[id] += f64::from(weight);
                    if let Some((_, mass)) = by_pdf.iter_mut().find(|(index, _)| *index == pdf) {
                        *mass += weight;
                    } else {
                        by_pdf.push((pdf, weight));
                    }
                }
                for &(index, mass) in &by_pdf {
                    let pdf = &model.models[index];
                    components.resize(pdf.num_gaussians(), 0.);
                    pdf.accumulate_two_frames(
                        frame,
                        target,
                        mass.into(),
                        &mut self.pdfs[index],
                        &mut components,
                    )?;
                    self.frames += f64::from(mass);
                }
            }
            Ok(true)
        })
    }

    #[staticmethod]
    fn read(data: &[u8]) -> PyResult<Self> {
        let mut input = BinaryModel(data);
        input.expect(b"\0B")?;
        let transitions = input.dense(false)?.remove(0);
        input.expect(b"<NUMPDFS> ")?;
        let n = input.size()?;
        let mut pdfs = Vec::new();
        for _ in 0..n {
            input.expect(b"<GMMACCS> <VECSIZE> ")?;
            let dim = input.size()?;
            input.expect(b"<NUMCOMPONENTS> ")?;
            let mixtures = input.size()?;
            input.expect(b"<FLAGS> ")?;
            input.expect(&[254, 15, 0])?;
            input.expect(b"<OCCUPANCY> ")?;
            let occupancy = input.dense(false)?.remove(0);
            input.expect(b"<MEANACCS> ")?;
            let first_moments = input.dense(true)?;
            input.expect(b"<DIAGVARACCS> ")?;
            let second_moments = input.dense(true)?;
            input.expect(b"</GMMACCS> ")?;
            if occupancy.len() != mixtures
                || occupancy.iter().any(|&v| v < 0.)
                || [&first_moments, &second_moments]
                    .iter()
                    .any(|m| m.len() != mixtures || m[0].len() != dim)
            {
                return Err(invalid("invalid GMM accumulator shape or occupancy"));
            }
            pdfs.push(
                DiagGmmStats {
                    occupancy,
                    first_moments,
                    second_moments,
                    total_log_likelihood: 0.,
                }
                .checked()?,
            );
        }
        let mut loaded_log_like = 0.;
        let mut frames = 0.;
        // Kaldi can also read older accumulators without the optional global counters.
        if !input.0.is_empty() {
            input.expect(b"<total_like> ")?;
            loaded_log_like = input.scalar()?;
            input.expect(b"<total_frames> ")?;
            frames = input.scalar()?;
        }
        if pdfs.is_empty()
            || !input.0.is_empty()
            || !loaded_log_like.is_finite()
            || !frames.is_finite()
            || frames < 0.
            || transitions.iter().any(|v| *v < 0. || !v.is_finite())
        {
            return Err(invalid("invalid GMM accumulator"));
        }
        Ok(Self {
            transitions,
            pdfs,
            loaded_log_like,
            frames,
        })
    }

    fn add(&mut self, other: &Self) -> PyResult<()> {
        if self.transitions.len() != other.transitions.len() || self.pdfs.len() != other.pdfs.len()
        {
            return Err(invalid("incompatible GMM accumulators"));
        }
        self.pdfs = self
            .pdfs
            .iter()
            .zip(&other.pdfs)
            .map(|(a, b)| a.merge(b))
            .collect::<PyResult<_>>()?;
        for (a, b) in self.transitions.iter_mut().zip(&other.transitions) {
            *a += b;
        }
        self.loaded_log_like += other.loaded_log_like;
        self.frames += other.frames;
        Ok(())
    }

    #[pyo3(signature = (binary=true, flags=15))]
    fn bytes<'py>(
        &self,
        py: Python<'py>,
        binary: bool,
        flags: u16,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if flags > 15 {
            return Err(invalid("invalid GMM update flags"));
        }
        let flags = flags | 4 | if flags & 2 != 0 { 1 } else { 0 };
        if !binary {
            use std::fmt::Write;
            let mut text = String::from("[ ");
            for x in &self.transitions {
                write!(text, "{x} ").unwrap();
            }
            writeln!(text, "]\n<NUMPDFS> {}", self.pdfs.len()).unwrap();
            let mut total = self.loaded_log_like;
            for s in &self.pdfs {
                write!(
                    text,
                    "<GMMACCS> <VECSIZE> {} <NUMCOMPONENTS> {} <FLAGS> {flags} <OCCUPANCY> [ ",
                    s.first_moments[0].len(),
                    s.occupancy.len()
                )
                .unwrap();
                for x in &s.occupancy {
                    write!(text, "{} ", *x as f32).unwrap();
                }
                text.push_str("]\n");
                for (flag, tag, rows) in [
                    (1, "<MEANACCS>", &s.first_moments),
                    (2, "<DIAGVARACCS>", &s.second_moments),
                ] {
                    write!(text, "{tag} [ ").unwrap();
                    if flags & flag != 0 {
                        for row in rows {
                            text.push('\n');
                            for x in row {
                                write!(text, "{} ", *x as f32).unwrap();
                            }
                        }
                    }
                    text.push_str("]\n");
                }
                text.push_str("</GMMACCS> ");
                total += s.total_log_likelihood;
            }
            writeln!(text, "<total_like> {total} <total_frames> {}", self.frames).unwrap();
            return Ok(PyBytes::new(py, text.as_bytes()));
        }
        let mut out = b"\0BDV ".to_vec();
        put_size(&mut out, self.transitions.len())?;
        for value in &self.transitions {
            out.extend(value.to_le_bytes());
        }
        out.extend(b"<NUMPDFS> ");
        put_size(&mut out, self.pdfs.len())?;
        let mut total = self.loaded_log_like;
        for stats in &self.pdfs {
            let k = stats.occupancy.len();
            let dim = stats.first_moments[0].len();
            out.extend(b"<GMMACCS> <VECSIZE> ");
            put_size(&mut out, dim)?;
            out.extend(b"<NUMCOMPONENTS> ");
            put_size(&mut out, k)?;
            out.extend(b"<FLAGS> \xfe");
            out.extend(flags.to_le_bytes());
            out.extend(b"<OCCUPANCY> FV ");
            put_size(&mut out, k)?;
            for &x in &stats.occupancy {
                put_float(&mut out, x)?;
            }
            for (flag, tag, mat) in [
                (1, b"<MEANACCS> FM ".as_slice(), &stats.first_moments),
                (2, b"<DIAGVARACCS> FM ".as_slice(), &stats.second_moments),
            ] {
                out.extend(tag);
                if flags & flag == 0 {
                    put_size(&mut out, 0)?;
                    put_size(&mut out, 0)?;
                    continue;
                }
                put_size(&mut out, k)?;
                put_size(&mut out, dim)?;
                for &x in mat.iter().flatten() {
                    put_float(&mut out, x)?;
                }
            }
            out.extend(b"</GMMACCS> ");
            total += stats.total_log_likelihood;
        }
        out.extend(b"<total_like> \x08");
        out.extend(total.to_le_bytes());
        out.extend(b"<total_frames> \x08");
        out.extend(self.frames.to_le_bytes());
        Ok(PyBytes::new(py, &out))
    }

    #[getter]
    fn pdf_stats(&self) -> Vec<DiagGmmStats> {
        self.pdfs.clone()
    }

    #[getter]
    fn transition_counts(&self) -> Vec<f64> {
        self.transitions.clone()
    }
}

/// Re-estimate each transition state's probabilities and keep the rest of the
/// binary model untouched. The parser supplies the exact encoded vector span.
#[pyfunction]
pub(crate) fn update_transitions<'py>(
    py: Python<'py>,
    data: &[u8],
    counts: Vec<f64>,
    floor: f32,
    min_count: f32,
) -> PyResult<Bound<'py, PyBytes>> {
    if !(0.0..1.0).contains(&floor) || !min_count.is_finite() || min_count < 0. {
        return Err(invalid(
            "invalid transition probability floor or minimum count",
        ));
    }
    let mut reader = BinaryModel(data);
    reader.expect(b"\0B")?;
    let (transitions, object) = reader.transition_data(1., 1.)?;
    if counts.len() != transitions.len() + 1 || counts.iter().any(|v| !v.is_finite() || *v < 0.) {
        return Err(invalid("invalid transition counts"));
    }
    let width = if object.starts_with(b"FV ") { 4 } else { 8 };
    let offset = object.as_ptr() as usize - data.as_ptr() as usize + 8;
    let mut updated = data.to_vec();
    let mut first = 1;
    for state in transitions.chunk_by(|a, b| a.transition_state == b.transition_state) {
        let counts = &counts[first..first + state.len()];
        let total: f64 = counts.iter().sum();
        if state.len() > 1 && total > 0. && total >= f64::from(min_count) {
            let mut probabilities: Vec<f32> = counts.iter().map(|&v| (v / total) as f32).collect();
            for _ in 0..3 {
                let sum: f32 = probabilities.iter().sum();
                for p in &mut probabilities {
                    *p = (*p / sum).max(floor);
                }
            }
            for (i, p) in probabilities.into_iter().enumerate() {
                let start = offset + width * (first + i);
                let logp = p.ln();
                if width == 4 {
                    updated[start..start + 4].copy_from_slice(&logp.to_le_bytes());
                } else {
                    updated[start..start + 8].copy_from_slice(&f64::from(logp).to_le_bytes());
                }
            }
        }
        first += state.len();
    }
    Ok(PyBytes::new(py, &updated))
}
