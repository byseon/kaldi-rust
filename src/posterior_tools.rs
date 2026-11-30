//! Sparse frame-posterior operations from Kaldi's hmm/posterior.cc and src/bin.
//! Copyright 2009-2011 Microsoft Corporation, 2009-2013 Chao Weng,
//! 2011-2014 Johns Hopkins University (Daniel Povey), 2014 Guoguo Chen
//! and 2019 Daniel Povey. Apache-2.0.
use crate::phone_alignment::{Posterior, TransitionModel};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashSet};

type Frame = Vec<(i32, f32)>;

fn scale_frame(frame: &mut Frame, scale: f32) {
    if scale == 0.0 {
        frame.clear();
    } else if scale != 1.0 {
        for (_, w) in frame {
            *w *= scale;
        }
    }
}

#[pyfunction]
fn _scale_post(mut post: Posterior, scale: f32) -> Posterior {
    for frame in &mut post {
        scale_frame(frame, scale);
    }
    post
}

#[pyfunction]
fn _post_weights(post: Posterior) -> Vec<f32> {
    post.iter()
        .map(|frame| frame.iter().fold(0.0, |sum, p| sum + p.1))
        .collect()
}

#[pyfunction]
fn _weight_post(mut post: Posterior, weights: Vec<f32>, tolerance: i32) -> Option<Posterior> {
    if post.len().abs_diff(weights.len()) as i64 > i64::from(tolerance) {
        return None;
    }
    for (i, frame) in post.iter_mut().enumerate() {
        scale_frame(frame, weights.get(i).copied().unwrap_or(0.0));
    }
    Some(post)
}

#[pyfunction]
fn _sum_post(
    mut left: Posterior,
    right: Posterior,
    scale1: f32,
    scale2: f32,
    merge: bool,
    drop_frames: bool,
) -> Option<Posterior> {
    if left.len() != right.len() {
        return None;
    }
    for (a, mut b) in left.iter_mut().zip(right) {
        scale_frame(a, scale1);
        scale_frame(&mut b, scale2);
        if drop_frames {
            let ids: HashSet<_> = a.iter().map(|&(id, _)| id).collect();
            if b.iter().all(|(id, _)| !ids.contains(id)) {
                a.clear();
                continue;
            }
        }
        a.append(&mut b);
        if merge {
            a.sort_by_key(|&(id, _)| id);
            a.dedup_by(|next, prior| {
                if next.0 == prior.0 {
                    prior.1 += next.1;
                    true
                } else {
                    false
                }
            });
            a.retain(|&(_, weight)| weight != 0.0);
        } else {
            a.sort_by(|(a, x), (b, y)| a.cmp(b).then_with(|| x.total_cmp(y)));
        }
    }
    Some(left)
}

#[pyfunction]
fn _map_transition_post(
    model: &TransitionModel,
    post: Posterior,
    phones: bool,
) -> PyResult<Posterior> {
    post.into_iter()
        .map(|frame| {
            let mut totals = BTreeMap::new();
            for (id, value) in frame {
                let t = model.transition(id as usize)?;
                let label = if phones { t.phone } else { t.pdf } as i32;
                *totals.entry(label).or_insert(0.0) += value;
            }
            Ok(totals.into_iter().filter(|&(_, w)| w != 0.0).collect())
        })
        .collect()
}

/// P(phone | pdf) estimated from transition counts, shared by all utterances.
#[pyclass]
struct _PdfPhoneMapper {
    probabilities: Vec<Frame>,
}

#[pymethods]
impl _PdfPhoneMapper {
    #[new]
    fn new(model: &TransitionModel, num_pdfs: usize, counts: Vec<f32>) -> PyResult<Self> {
        let mut by_pdf = vec![BTreeMap::<i32, f32>::new(); num_pdfs];
        for (id, count) in counts.into_iter().enumerate().skip(1) {
            let t = model.transition(id)?;
            let phones = by_pdf
                .get_mut(t.pdf)
                .ok_or_else(|| PyValueError::new_err("invalid pdf ID"))?;
            *phones.entry(t.phone as i32).or_default() += count;
        }
        let probabilities = by_pdf
            .into_iter()
            .map(|phones| {
                let total: f32 = phones.values().sum();
                let uniform = 1.0 / phones.len() as f32;
                phones
                    .into_iter()
                    .map(|(phone, count)| {
                        (phone, if total == 0.0 { uniform } else { count / total })
                    })
                    .collect()
            })
            .collect();
        Ok(Self { probabilities })
    }

    fn convert(&self, post: Posterior) -> PyResult<Posterior> {
        post.into_iter()
            .map(|frame| {
                let mut phones = BTreeMap::new();
                for (pdf, weight) in frame {
                    let probabilities = self.probabilities.get(pdf as usize).ok_or_else(|| {
                        PyValueError::new_err(format!("invalid posterior pdf ID {pdf}"))
                    })?;
                    for &(phone, p) in probabilities {
                        if p != 0.0 {
                            let sum = phones.entry(phone).or_insert(0.0);
                            *sum = weight.mul_add(p, *sum);
                        }
                    }
                }
                Ok(phones.into_iter().collect())
            })
            .collect()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_scale_post, m)?)?;
    m.add_function(wrap_pyfunction!(_post_weights, m)?)?;
    m.add_function(wrap_pyfunction!(_weight_post, m)?)?;
    m.add_function(wrap_pyfunction!(_sum_post, m)?)?;
    m.add_function(wrap_pyfunction!(_map_transition_post, m)?)?;
    m.add_class::<_PdfPhoneMapper>()
}
