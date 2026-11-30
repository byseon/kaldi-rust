use crate::align_cli::Transition;
use crate::gmm::BinaryModel;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashSet;

pub(crate) type Posterior = Vec<Vec<(i32, f32)>>;

/// Interpretation of frame-level Kaldi transition IDs. The same model prefix
/// is used by GMM-HMM and neural acoustic models.
#[pyclass(frozen, module = "kaldi_rust")]
pub(crate) struct TransitionModel {
    transitions: Vec<Transition>,
}

pub(crate) fn transition_info(transitions: &[Transition]) -> (usize, usize, usize, usize) {
    let phones: HashSet<_> = transitions.iter().map(|t| t.phone).collect();
    let pdfs = transitions.iter().map(|t| t.pdf + 1).max().unwrap_or(0);
    let states = transitions.last().map_or(0, |t| t.transition_state);
    (phones.len(), pdfs, transitions.len(), states)
}

impl TransitionModel {
    pub(crate) fn transition(&self, id: usize) -> PyResult<&Transition> {
        id.checked_sub(1)
            .and_then(|index| self.transitions.get(index))
            .ok_or_else(|| PyValueError::new_err(format!("invalid transition ID {id}")))
    }
}

pub(crate) fn is_reordered(path: &[&Transition]) -> PyResult<bool> {
    for pair in path.windows(2) {
        let (left, right) = (pair[0], pair[1]);
        if left.transition_state != right.transition_state && (left.self_loop || right.self_loop) {
            if left.self_loop && right.self_loop {
                return Err(PyValueError::new_err(
                    "adjacent self-loops belong to different states",
                ));
            }
            return Ok(left.self_loop);
        }
    }
    Ok(path.first().is_some_and(|t| !t.self_loop) && path.last().is_some_and(|t| t.self_loop))
}

#[pymethods]
impl TransitionModel {
    #[new]
    pub(crate) fn new(model: &[u8]) -> PyResult<Self> {
        let bytes = model
            .strip_prefix(b"\0B")
            .ok_or_else(|| PyValueError::new_err("expected a Kaldi binary transition model"))?;
        Ok(Self {
            transitions: BinaryModel(bytes).transitions(0.0, 0.0)?,
        })
    }

    fn info(&self) -> (usize, usize, usize, usize) {
        transition_info(&self.transitions)
    }

    fn pdf_ids(&self, alignment: Vec<usize>) -> PyResult<Vec<usize>> {
        alignment
            .into_iter()
            .map(|id| self.transition(id).map(|t| t.pdf))
            .collect()
    }

    /// Weight silence probabilities, optionally redistributing the frame's
    /// resulting total mass proportionally across all its transitions.
    fn weight_silence_post(
        &self,
        mut post: Posterior,
        phones: HashSet<usize>,
        scale: f32,
        distribute: bool,
    ) -> PyResult<Posterior> {
        for frame in &mut post {
            let mut silence = Vec::with_capacity(frame.len());
            for &(tid, _) in frame.iter() {
                let tid = usize::try_from(tid)
                    .map_err(|_| PyValueError::new_err("negative transition ID"))?;
                silence.push(phones.contains(&self.transition(tid)?.phone));
            }
            if distribute {
                let mut sil = 0.0;
                let mut speech = 0.0;
                for ((_, weight), is_silence) in frame.iter().zip(silence) {
                    if is_silence {
                        sil += weight;
                    } else {
                        speech += weight;
                    }
                }
                if sil < 0.0 || speech < 0.0 {
                    return Err(PyValueError::new_err(
                        "negative mass in distributed posteriors",
                    ));
                }
                if sil + speech == 0.0 {
                    continue;
                }
                let factor = (sil * scale + speech) / (sil + speech);
                if factor == 0.0 {
                    frame.clear();
                } else {
                    for (_, weight) in frame {
                        *weight *= factor;
                    }
                }
            } else {
                let mut flags = silence.into_iter();
                frame.retain_mut(|(_, weight)| {
                    if flags.next() == Some(true) {
                        *weight *= scale;
                        scale != 0.0
                    } else {
                        true
                    }
                });
            }
        }
        Ok(post)
    }

    /// Segment a linear compact lattice into words using position-dependent phones.
    fn word_lengths(
        &self,
        alignment: Vec<usize>,
        words: Vec<usize>,
        boundaries: std::collections::HashMap<usize, String>,
        silence_label: usize,
    ) -> PyResult<Vec<(usize, usize)>> {
        let (segments, valid) = self.segments(&alignment)?;
        if !valid {
            return Err(PyValueError::new_err("incomplete phone alignment"));
        }
        let mut words = words.into_iter();
        let mut result = Vec::new();
        let mut pending = 0usize;
        for (p, len) in segments {
            let kind = boundaries.get(&p).map(String::as_str);
            match kind {
                Some("nonword") if pending == 0 => {
                    result.push((silence_label, len));
                }
                Some("begin") if pending == 0 => {
                    pending = len;
                }
                Some("internal") if pending > 0 => {
                    pending += len;
                }
                Some("end") if pending > 0 => {
                    let word = words
                        .next()
                        .ok_or_else(|| PyValueError::new_err("missing output word"))?;
                    result.push((word, pending + len));
                    pending = 0;
                }
                Some("singleton") if pending == 0 => {
                    let word = words
                        .next()
                        .ok_or_else(|| PyValueError::new_err("missing output word"))?;
                    result.push((word, len));
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "invalid word boundary for phone {p}"
                    )))
                }
            }
        }
        if pending != 0 || words.next().is_some() {
            return Err(PyValueError::new_err(
                "word labels and phone boundaries disagree",
            ));
        }
        Ok(result)
    }

    /// Return (phone ID, duration in frames), including consecutive occurrences
    /// of the same phone. Kaldi graphs may place self-loops before or after exits.
    fn phone_lengths(&self, alignment: Vec<usize>) -> PyResult<Vec<(usize, usize)>> {
        self.segments(&alignment).map(|(segments, _)| segments)
    }
}

pub(crate) type Segments = Vec<(usize, usize)>;

impl TransitionModel {
    pub(crate) fn segments(&self, alignment: &[usize]) -> PyResult<(Segments, bool)> {
        let path = alignment
            .iter()
            .map(|&id| self.transition(id))
            .collect::<PyResult<Vec<_>>>()?;
        let reordered = is_reordered(&path)?;
        let mut segments = Vec::new();
        let mut valid = true;
        let mut start = 0;
        let mut end = 0;
        while end < path.len() {
            let t = path[end];
            end += 1;
            if t.final_transition && reordered {
                while end < path.len() && path[end].self_loop {
                    if path[end].transition_state != t.transition_state {
                        return Err(PyValueError::new_err(
                            "final self-loop belongs to a different state",
                        ));
                    }
                    end += 1;
                }
            }
            if t.final_transition || end == path.len() || path[end].phone != t.phone {
                valid &= t.final_transition && path[start].can_begin_phone;
                segments.push((path[start].phone, end - start));
                start = end;
            }
        }
        Ok((segments, valid))
    }
}
