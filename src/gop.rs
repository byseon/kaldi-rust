// SPDX-License-Identifier: Apache-2.0
// Adapted from Kaldi bin/compute-gop.cc (upstream commit e02e35f),
// Copyright 2019 Junbo Zhang, 2024 Jiun-Ting Li (National Taiwan Normal University).

use crate::phone_alignment::{Posterior, TransitionModel};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const SKIP_PHONE_FRAME_LPP: f32 = -10.0;

#[pyclass(name = "_GopComputer", module = "kaldi_rust")]
pub(crate) struct GopComputer {
    pdf2phones: Vec<Vec<usize>>,
    phone_map: Option<Vec<i32>>,
    skip_phones: Vec<usize>,
    skip_mask: Vec<bool>,
    phone_num: usize,
    log_applied: bool,
}

fn map_phone(phone: usize, phone_map: Option<&[i32]>) -> Result<usize, String> {
    match phone_map {
        Some(map) => {
            let &mapped = map.get(phone).ok_or_else(|| {
                format!(
                    "phone {phone} is out of bounds for phone_map of length {}",
                    map.len()
                )
            })?;
            if mapped < 0 {
                return Err(format!("phone {phone} is unmapped ({mapped}) in phone_map"));
            }
            Ok(mapped as usize)
        }
        None => {
            i32::try_from(phone).map_err(|_| format!("phone ID {phone} exceeds i32::MAX"))?;
            Ok(phone)
        }
    }
}

impl GopComputer {
    fn from_pdf_phone_pairs<I>(
        pairs: I,
        phone_map: Option<Vec<i32>>,
        skip_phones: Vec<usize>,
        log_applied: bool,
    ) -> Result<Self, String>
    where
        I: IntoIterator<Item = (usize, usize)>,
    {
        if let Some(ref map) = phone_map {
            for (old_phone, &mapped) in map.iter().enumerate() {
                if mapped < -1 {
                    return Err(format!(
                        "phone_map[{old_phone}] has invalid negative phone ID {mapped}"
                    ));
                }
            }
        }

        let pairs: Vec<(usize, usize)> = pairs.into_iter().collect();
        if pairs.is_empty() {
            return Err("transition model contains no transitions".to_string());
        }

        let num_pdfs = pairs
            .iter()
            .map(|&(pdf, _)| pdf)
            .max()
            .and_then(|max_pdf| max_pdf.checked_add(1))
            .ok_or_else(|| "PDF index overflow in transition model".to_string())?;

        let mut pdf2phones = vec![Vec::new(); num_pdfs];
        for (pdf, phone) in pairs {
            let mapped = map_phone(phone, phone_map.as_deref())?;
            pdf2phones[pdf].push(mapped);
        }

        for phones in &mut pdf2phones {
            phones.sort_unstable();
            phones.dedup();
        }

        // Upstream compute-gop uses trans_model.NumPhones() when unmapped while
        // ComputeLpps sizes columns to max(phone) + 1, causing a width mismatch
        // on 1-based or sparse phone IDs. Always sizing to max(mapped phone) + 1
        // keeps unmapped and explicit-map paths consistent and bounds-safe.
        let phone_num = pdf2phones
            .iter()
            .filter_map(|phones| phones.last().copied())
            .max()
            .and_then(|max_phone| max_phone.checked_add(1))
            .ok_or_else(|| "transition model contains no phones".to_string())?;
        phone_num
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| format!("phone count {phone_num} is too large"))?;

        let mut skip_phones = skip_phones;
        skip_phones.sort_unstable();
        skip_phones.dedup();
        let mut skip_mask = vec![false; phone_num];
        for &ph in &skip_phones {
            if ph >= phone_num {
                return Err(format!(
                    "skip phone {ph} is out of bounds for phone count {phone_num}"
                ));
            }
            skip_mask[ph] = true;
        }

        Ok(Self {
            pdf2phones,
            phone_map,
            skip_phones,
            skip_mask,
            phone_num,
            log_applied,
        })
    }

    fn resolve_alignment_phone(&self, raw_phone: usize) -> Result<usize, String> {
        let phone = map_phone(raw_phone, self.phone_map.as_deref())?;
        if phone >= self.phone_num {
            return Err(format!(
                "alignment phone {raw_phone} (mapped to {phone}) is out of bounds for phone count {}",
                self.phone_num
            ));
        }
        Ok(phone)
    }

    fn compute_inner(
        &self,
        rows: &[Vec<f32>],
        phone_alignment: &[usize],
        phone_lengths: &[(usize, usize)],
    ) -> Result<(Posterior, Vec<Vec<f32>>), String> {
        if rows.is_empty() {
            return Err("probability matrix must not be empty".to_string());
        }
        if phone_alignment.is_empty() {
            return Err("phone_alignment must not be empty".to_string());
        }

        let num_pdfs = self.pdf2phones.len();
        let num_cols = rows[0].len();
        if num_cols == 0 || num_cols > num_pdfs {
            return Err(format!(
                "probability matrix has {num_cols} columns, expected 1..={num_pdfs}"
            ));
        }
        for (row_idx, row) in rows.iter().enumerate().skip(1) {
            if row.len() != num_cols {
                return Err(format!(
                    "probability matrix row {row_idx} has {} columns, expected {num_cols}",
                    row.len()
                ));
            }
        }

        let frame_num = phone_alignment.len().min(rows.len());

        let mut total_length: usize = 0;
        for (seg_idx, &(_seg_phone, seg_len)) in phone_lengths.iter().enumerate() {
            if seg_len == 0 {
                return Err(format!("phone_lengths segment {seg_idx} has zero length"));
            }
            total_length = total_length
                .checked_add(seg_len)
                .ok_or_else(|| "phone_lengths total length overflow".to_string())?;
        }
        if total_length < frame_num {
            return Err(format!(
                "phone_lengths total frames ({total_length}) is less than used frames ({frame_num})"
            ));
        }

        let phone_num = self.phone_num;
        let feat_dim = 1 + phone_num * 2;

        let mut frame_lpp = vec![0.0_f32; phone_num];
        let mut lpp_acc = vec![0.0_f32; phone_num];
        let capacity = phone_lengths.len().min(frame_num);
        let mut posterior_gop: Posterior = Vec::with_capacity(capacity);
        let mut features: Vec<Vec<f32>> = Vec::with_capacity(capacity);

        let mut seg_start = 0usize;
        for &(_seg_phone, seg_len) in phone_lengths {
            if seg_start >= frame_num {
                break;
            }
            let seg_end = (seg_start + seg_len).min(frame_num);
            let duration = seg_end - seg_start;

            lpp_acc.fill(0.0_f32);
            for row in &rows[seg_start..seg_end] {
                frame_lpp.fill(0.0_f32);
                for (pdf, &val) in row.iter().enumerate() {
                    let phones = &self.pdf2phones[pdf];
                    if phones.is_empty() {
                        continue;
                    }
                    let prob = if self.log_applied { val.exp() } else { val };
                    for &ph in phones {
                        frame_lpp[ph] += prob;
                    }
                }
                for lpp in &mut frame_lpp {
                    *lpp = lpp.ln();
                }
                for &skip_ph in &self.skip_phones {
                    frame_lpp[skip_ph] = SKIP_PHONE_FRAME_LPP;
                }
                for (acc, &lpp) in lpp_acc.iter_mut().zip(&frame_lpp) {
                    *acc += lpp;
                }
            }

            let phone_id = self.resolve_alignment_phone(phone_alignment[seg_end - 1])?;
            if !self.skip_mask[phone_id] {
                let scale = (1.0_f64 / (duration as f64)) as f32;
                for lpp in &mut lpp_acc {
                    *lpp *= scale;
                }

                let target_lpp = lpp_acc[phone_id];
                let mut max_lpp = f32::NEG_INFINITY;
                for &lpp in &lpp_acc {
                    if lpp > max_lpp {
                        max_lpp = lpp;
                    }
                }
                let gop = target_lpp - max_lpp;

                let mut feat = Vec::with_capacity(feat_dim);
                feat.push(phone_id as f32);
                feat.extend_from_slice(&lpp_acc);
                for &lpp in &lpp_acc {
                    feat.push(target_lpp - lpp);
                }

                features.push(feat);
                posterior_gop.push(vec![(phone_id as i32, gop)]);
            }

            seg_start = seg_end;
        }

        Ok((posterior_gop, features))
    }
}

#[pymethods]
impl GopComputer {
    #[new]
    #[pyo3(signature = (model, phone_map, skip_phones, log_applied))]
    fn new(
        model: &TransitionModel,
        phone_map: Option<std::collections::HashMap<usize, i32>>,
        skip_phones: Vec<usize>,
        log_applied: bool,
    ) -> PyResult<Self> {
        let num_tids = model.num_transition_ids();
        let mut pairs = Vec::with_capacity(num_tids);
        for tid in 1..=num_tids {
            let t = model.transition(tid)?;
            pairs.push((t.pdf, t.phone));
        }
        // Size the lookup to model phones; a map can also list disambiguation symbols.
        let phone_map = phone_map.map(|entries| {
            let max_phone = pairs.iter().map(|&(_, phone)| phone).max().unwrap_or(0);
            (0..=max_phone)
                .map(|phone| entries.get(&phone).copied().unwrap_or(-1))
                .collect()
        });
        Self::from_pdf_phone_pairs(pairs, phone_map, skip_phones, log_applied)
            .map_err(PyValueError::new_err)
    }

    fn compute(
        &self,
        py: Python<'_>,
        rows: Vec<Vec<f32>>,
        phone_alignment: Vec<usize>,
        phone_lengths: Vec<(usize, usize)>,
    ) -> PyResult<(Posterior, Vec<Vec<f32>>)> {
        py.detach(|| self.compute_inner(&rows, &phone_alignment, &phone_lengths))
            .map_err(PyValueError::new_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_pdfs(log: bool, skip: Vec<usize>) -> GopComputer {
        GopComputer::from_pdf_phone_pairs([(0, 1), (1, 2)], None, skip, log).unwrap()
    }

    #[test]
    fn deduplicate_pdf_phones_after_mapping_and_preserve_shared_pdfs() {
        // PDF 0 contributes once to phone 1; PDF 1 contributes to both phones.
        let pairs = [(0, 1), (0, 2), (1, 1), (1, 3), (2, 3)];
        let gop = GopComputer::from_pdf_phone_pairs(pairs, Some(vec![-1, 1, 1, 2]), vec![0], false)
            .unwrap();
        let (post, feats) = gop
            .compute_inner(&[vec![0.2, 0.3, 0.5]], &[1], &[(1, 1)])
            .unwrap();
        let (target, best) = (0.5_f32.ln(), 0.8_f32.ln());
        assert_eq!(post, vec![vec![(1, target - best)]]);
        assert_eq!(
            feats[0],
            vec![1., -10., target, best, target + 10., 0., target - best]
        );
    }

    #[test]
    fn use_last_consumed_label_and_preserve_adjacent_equal_phones() {
        let gop = two_pdfs(false, vec![0]);
        let rows = vec![
            vec![0.9, 0.1],
            vec![0.8, 0.2],
            vec![0.3, 0.7],
            vec![0.4, 0.6],
        ];
        let expected = gop
            .compute_inner(&rows[..3], &[1, 1, 1], &[(1, 2), (1, 1)])
            .unwrap();
        assert_eq!(
            expected.0,
            vec![vec![(1, 0.)], vec![(1, 0.3_f32.ln() - 0.7_f32.ln())]]
        );
        for (matrix, phones) in [
            (&rows[..], &[99, 1, 1][..]),
            (&rows[..3], &[99, 1, 1, 99][..]),
        ] {
            assert_eq!(
                gop.compute_inner(matrix, phones, &[(1, 2), (1, 2)])
                    .unwrap(),
                expected
            );
        }
    }

    #[test]
    fn skipped_phones_participate_in_the_maximum_with_minus_ten() {
        let gop = two_pdfs(false, vec![0, 2]);
        let (post, feats) = gop
            .compute_inner(
                &[vec![1e-6, 1.], vec![0.1, 0.9]],
                &[1, 2],
                &[(1, 1), (2, 1)],
            )
            .unwrap();
        assert_eq!(post, vec![vec![(1, 1e-6_f32.ln() + 10.)]]);
        assert_eq!(feats.len(), 1);
    }

    #[test]
    fn omitted_pdfs_have_zero_mass_in_both_input_domains() {
        for (log, value) in [(false, 0.5_f32), (true, 0.5_f32.ln())] {
            let gop = two_pdfs(log, vec![0]);
            let (post, feats) = gop.compute_inner(&[vec![value]], &[2], &[(2, 1)]).unwrap();
            assert_eq!(post, vec![vec![(2, f32::NEG_INFINITY)]]);
            assert_eq!(feats[0][2], 0.5_f32.ln());
            assert_eq!(feats[0][3], f32::NEG_INFINITY);
            assert!(feats[0][6].is_nan()); // target minus itself with zero mass
        }
    }

    #[test]
    fn validate_sparse_maps_and_frame_coverage() {
        let sparse =
            GopComputer::from_pdf_phone_pairs([(0, 2), (1, 5)], None, vec![0], false).unwrap();
        assert_eq!(sparse.phone_num, 6);
        assert!(
            GopComputer::from_pdf_phone_pairs([(0, 2)], Some(vec![-1, 1]), vec![0], false).is_err()
        );
        let rows = [vec![0.3, 0.7], vec![0.4, 0.6]];
        assert!(sparse.compute_inner(&rows, &[2, 5], &[(2, 1)]).is_err());
        assert!(sparse
            .compute_inner(&[vec![0.3], vec![0.4, 0.6]], &[2, 5], &[(2, 2)])
            .is_err());
        assert!(sparse
            .compute_inner(&[vec![0.2, 0.3, 0.5]], &[2], &[(2, 1)])
            .is_err());
    }
}
