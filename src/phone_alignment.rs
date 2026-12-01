use crate::align_cli::Transition;
use crate::gmm::BinaryModel;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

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
    pub(crate) fn num_transition_ids(&self) -> usize {
        self.transitions.len()
    }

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

    /// Align one compact-lattice path, preserving forced-out frames and the first
    /// diagnostic so callers can apply Kaldi's output-error-lats policy.
    fn align_words(
        &self,
        alignment: Vec<usize>,
        words: Vec<i32>,
        boundaries: HashMap<usize, String>,
        silence_label: i32,
        partial_word_label: i32,
        reorder: bool,
    ) -> PyResult<WordAlignment> {
        let frames = alignment
            .into_iter()
            .map(|id| {
                let t = self.transition(id)?;
                let position = match boundaries.get(&t.phone).map(String::as_str) {
                    Some("begin") => WordPosition::Begin,
                    Some("end") => WordPosition::End,
                    Some("internal") => WordPosition::Internal,
                    Some("singleton") => WordPosition::Singleton,
                    Some("nonword") => WordPosition::Nonword,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "missing or invalid word boundary for phone {}",
                            t.phone
                        )));
                    }
                };
                Ok(WordFrame { t, position })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let mut words = words.into_iter().peekable();
        let mut pending = frames.as_slice();
        let mut arcs = Vec::new();
        let mut error = None;
        while let Some(first) = pending.first() {
            if let Some(length) = ready_word(pending, words.peek().is_some(), reorder, &mut error) {
                let label = if first.position == WordPosition::Nonword {
                    silence_label
                } else {
                    words.next().unwrap()
                };
                arcs.push((label, length));
                pending = &pending[length..];
                continue;
            }

            // At the final state Kaldi flushes the entire pending string on
            // one arc, even when its phone or its word never finished.
            let last = pending.last().unwrap();
            let last_forward = if reorder {
                pending
                    .iter()
                    .rev()
                    .find(|f| !f.t.self_loop)
                    .unwrap_or(first)
            } else {
                last
            };
            let label = if let Some(word) = words.next() {
                let plausible = (first.position == WordPosition::Singleton
                    && first.t.phone == last.t.phone)
                    || (first.position == WordPosition::Begin
                        && last.position == WordPosition::End);
                if !plausible || !last_forward.t.final_transition {
                    error.get_or_insert("invalid word at end of lattice");
                }
                word
            } else if first.position == WordPosition::Nonword {
                if first.t.phone != last.t.phone && error.is_none() {
                    return Err(PyValueError::new_err("phone changed in final silence arc"));
                }
                if !last_forward.t.final_transition {
                    error.get_or_insert("incomplete silence at end of lattice");
                }
                silence_label
            } else {
                error.get_or_insert("partial word at end of lattice");
                partial_word_label
            };
            arcs.push((label, pending.len()));
            break;
        }
        if words.next().is_some() {
            error.get_or_insert("discarding word labels without alignments");
        }
        Ok((arcs, error))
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
                    )));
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

type WordAlignment = (Vec<(i32, usize)>, Option<&'static str>);

#[derive(Clone, Copy, PartialEq, Eq)]
enum WordPosition {
    Nonword,
    Begin,
    Internal,
    End,
    Singleton,
}

struct WordFrame<'a> {
    t: &'a Transition,
    position: WordPosition,
}

// OutputArc can commit only after a transition from the next phone is
// available. This lookahead keeps self-loops on the correct side of a word
// boundary and leaves the final word to OutputArcForce, even if complete.
fn after_phone(frames: &[WordFrame], final_index: usize, reorder: bool) -> Option<usize> {
    let mut end = final_index + 1;
    if reorder {
        while end < frames.len() && frames[end].t.self_loop {
            end += 1;
        }
    }
    (end < frames.len()).then_some(end)
}

fn ready_word(
    frames: &[WordFrame],
    has_word: bool,
    reorder: bool,
    error: &mut Option<&'static str>,
) -> Option<usize> {
    let first = &frames[0];
    if first.position == WordPosition::Nonword
        || (has_word && first.position == WordPosition::Singleton)
    {
        let final_index = frames.iter().position(|f| {
            if first.position == WordPosition::Nonword && f.t.phone != first.t.phone {
                error.get_or_insert("silence phone changed before its final transition");
            }
            f.t.final_transition
        })?;
        let end = after_phone(frames, final_index, reorder)?;
        if first.position == WordPosition::Singleton && frames[end - 1].t.phone != first.t.phone {
            error.get_or_insert("singleton phone changed before its word boundary");
        }
        return Some(end);
    }
    if !has_word || first.position != WordPosition::Begin {
        return None;
    }
    let final_index = frames.iter().position(|f| f.t.final_transition)?;
    let mut index = after_phone(frames, final_index, reorder)?;
    if frames[index - 1].t.phone != first.t.phone {
        error.get_or_insert("initial phone changed before its boundary");
    }
    while index < frames.len() && frames[index].position != WordPosition::End {
        if frames[index].position != WordPosition::Internal {
            error.get_or_insert("unexpected phone inside word");
        }
        index += 1;
    }
    let ending = frames.get(index)?.t.phone;
    let final_index = index
        + frames[index..].iter().position(|f| {
            if f.t.phone != ending {
                error.get_or_insert("ending phone changed before its final transition");
            }
            f.t.final_transition
        })?;
    let end = after_phone(frames, final_index, reorder)?;
    if frames[end - 1].t.phone != ending {
        error.get_or_insert("ending phone changed during its final self-loops");
    }
    Some(end)
}
