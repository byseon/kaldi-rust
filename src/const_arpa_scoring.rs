//! Read Kaldi's pointer-free constant ARPA format and compose it with a word lattice.
use crate::gmm::BinaryModel;
use crate::lattice::KaldiLattice;
use crate::lattice_eval::as_compact;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use std::{collections::HashMap, path::PathBuf};

fn tagged_long(r: &mut BinaryModel<'_>) -> PyResult<i64> {
    r.expect(&[8])?;
    Ok(i64::from_le_bytes(r.take(8)?.try_into().unwrap()))
}

fn addresses(r: &mut BinaryModel<'_>, old: bool, nstates: usize) -> PyResult<Vec<Option<usize>>> {
    let count = r.size()?;
    if count > r.0.len() / (8 + usize::from(old)) {
        return Err(invalid("truncated LM addresses"));
    }
    let mut result = Vec::with_capacity(count);
    for _ in 0..count {
        if old {
            r.expect(&[8])?;
        }
        let value = i64::from_le_bytes(r.take(8)?.try_into().unwrap());
        let offset = usize::try_from(value).map_err(invalid)?.checked_sub(1);
        if offset.is_some_and(|i| i >= nstates) {
            return Err(invalid("invalid LM state address"));
        }
        result.push(offset);
    }
    Ok(result)
}

#[pyclass(frozen)]
pub(crate) struct ConstArpaLm {
    data: Vec<u8>,
    base: usize,
    count: usize,
    stride: usize,
    unigrams: Vec<Option<usize>>,
    overflow: Vec<Option<usize>>,
    bos: u32,
    eos: u32,
    unk: Option<u32>,
    order: usize,
}

impl ConstArpaLm {
    fn parse(data: Vec<u8>) -> PyResult<Self> {
        let mut r = BinaryModel(&data);
        r.expect(b"\0B")?;
        let old = r.0.first() == Some(&4);
        if !old {
            r.expect(b"<ConstArpaLm> <LmInfo> ")?;
        }
        let bos = u32::try_from(r.integer()?).map_err(invalid)?;
        let eos = u32::try_from(r.integer()?).map_err(invalid)?;
        let unk = r.integer()?;
        let order = r.size()?;
        if bos == 0 || eos == 0 || unk < -1 || unk == 0 || order == 0 {
            return Err(invalid("invalid LM symbols or order"));
        }
        let unk = if unk == -1 { None } else { Some(unk as u32) };
        let count = if old {
            r.size()?
        } else {
            r.expect(b"</LmInfo> <LmStates> ")?;
            usize::try_from(tagged_long(&mut r)?).map_err(invalid)?
        };
        let stride = if old { 5 } else { 4 };
        let base = data.len() - r.0.len();
        r.take(
            count
                .checked_mul(stride)
                .ok_or_else(|| invalid("LM state size overflow"))?,
        )?;
        if !old {
            r.expect(b"</LmStates> <LmUnigram> ")?;
        }
        let unigrams = addresses(&mut r, old, count)?;
        if !old {
            r.expect(b"</LmUnigram> <LmOverflow> ")?;
        }
        let overflow = addresses(&mut r, old, count)?;
        if !old {
            r.expect(b"</LmOverflow> </ConstArpaLm> ")?;
        }
        if !r.0.is_empty() {
            return Err(invalid("trailing data after constant ARPA LM"));
        }
        Ok(Self {
            data,
            base,
            count,
            stride,
            unigrams,
            overflow,
            bos,
            eos,
            unk,
            order,
        })
    }

    fn slot(&self, index: usize) -> PyResult<i32> {
        if index >= self.count {
            return Err(invalid("LM state outside encoded table"));
        }
        let pos = self.base + index * self.stride;
        if self.stride == 5 && self.data[pos] != 4 {
            return Err(invalid("invalid legacy LM state size tag"));
        }
        let end = pos + self.stride;
        Ok(i32::from_le_bytes(
            self.data[end - 4..end].try_into().unwrap(),
        ))
    }

    fn unigram(&self, word: u32) -> Option<usize> {
        self.unigrams.get(word as usize).copied().flatten()
    }

    fn child(&self, parent: usize, word: u32) -> PyResult<Option<(f32, Option<usize>)>> {
        let len = usize::try_from(self.slot(parent + 2)?).map_err(invalid)?;
        let base = parent + 3;
        if len > (self.count - base) / 2 {
            return Err(invalid("invalid LM child count"));
        }
        let (mut low, mut high) = (0, len);
        while low < high {
            let i = low + (high - low) / 2;
            let pos = base + 2 * i;
            match (self.slot(pos)? as u32).cmp(&word) {
                std::cmp::Ordering::Less => low = i + 1,
                std::cmp::Ordering::Greater => high = i,
                std::cmp::Ordering::Equal => {
                    let packed = self.slot(pos + 1)?;
                    if packed & 1 == 0 {
                        return Ok(Some((f32::from_bits(packed as u32), None)));
                    }
                    let relative = packed / 2;
                    let next = if relative > 0 {
                        parent + relative as usize
                    } else {
                        self.overflow
                            .get(relative.unsigned_abs() as usize)
                            .copied()
                            .flatten()
                            .ok_or_else(|| invalid("invalid overflow pointer in LM"))?
                    };
                    return Ok(Some((f32::from_bits(self.slot(next)? as u32), Some(next))));
                }
            }
        }
        Ok(None)
    }

    fn history(&self, words: &[u32]) -> PyResult<Option<usize>> {
        let Some((&first, rest)) = words.split_first() else {
            return Ok(None);
        };
        let Some(mut state) = self.unigram(first) else {
            return Ok(None);
        };
        for &word in rest {
            let Some((_, Some(next))) = self.child(state, word)? else {
                return Ok(None);
            };
            state = next;
        }
        Ok(Some(state))
    }

    fn probability(&self, word: u32, history: &[u32]) -> PyResult<f32> {
        let mapped = |w| {
            if self.unigram(w).is_some() {
                w
            } else {
                self.unk.unwrap_or(w)
            }
        };
        let w = mapped(word);
        let history: Vec<_> = history[history.len().saturating_sub(self.order - 1)..]
            .iter()
            .copied()
            .map(mapped)
            .collect();
        let mut backoff = Vec::new();
        let mut probability = f32::NEG_INFINITY;
        for pos in 0..=history.len() {
            if pos == history.len() {
                if let Some(node) = self.unigram(w) {
                    probability = f32::from_bits(self.slot(node)? as u32);
                }
            } else if let Some(node) = self.history(&history[pos..])? {
                if let Some((p, _)) = self.child(node, w)? {
                    probability = p;
                    break;
                }
                backoff.push(f32::from_bits(self.slot(node + 1)? as u32));
            }
        }
        for weight in backoff.into_iter().rev() {
            probability += weight;
        }
        Ok(probability)
    }

    fn next_history(&self, history: &[u32], word: u32) -> PyResult<Vec<u32>> {
        let mut result = history.to_vec();
        result.push(word);
        for pos in result.len().saturating_sub(self.order - 1)..result.len() {
            if let Some(state) = self.history(&result[pos..])? {
                if self.slot(state + 2)? > 0 {
                    return Ok(result.split_off(pos));
                }
            }
        }
        Ok(Vec::new())
    }

    fn compose(&self, lattice: &KaldiLattice, scale: f32) -> PyResult<Option<KaldiLattice>> {
        let lat = as_compact(lattice)?;
        if scale == 0. {
            return Ok(Some(lat));
        }
        if !scale.is_finite() {
            return Err(invalid("non-finite LM scale"));
        }
        let initial = (lat.start, vec![self.bos]);
        let mut indexes = HashMap::from([(initial.clone(), 0)]);
        let mut queue = vec![initial];
        let mut states = Vec::new();
        let inverse = 1. / scale;
        let mut accepting = false;
        while states.len() < queue.len() {
            let (s, hist) = queue[states.len()].clone();
            let (fin, arcs) = &lat.states[s];
            let mut final_cost = None;
            if let Some((g, a, ids)) = fin {
                let prob = self.probability(self.eos, &hist)?;
                if prob.is_finite() {
                    final_cost = Some((g * inverse - prob, *a, ids.clone()));
                    accepting = true;
                }
            }
            let mut ordered: Vec<_> = arcs.iter().collect();
            ordered.sort_by_key(|arc| arc.1);
            let mut out = Vec::new();
            for (dest, word, g, a, ids) in ordered {
                let (p, next_hist) = if *word == 0 {
                    (0., hist.clone())
                } else {
                    let p = self.probability(*word, &hist)?;
                    if !p.is_finite() {
                        continue;
                    }
                    (p, self.next_history(&hist, *word)?)
                };
                let key = (*dest, next_hist);
                let next = *indexes.entry(key).or_insert_with_key(|key| {
                    let n = queue.len();
                    queue.push(key.clone());
                    n
                });
                out.push((next, *word, g * inverse - p, *a, ids.clone()));
            }
            states.push((final_cost, out));
        }
        if !accepting {
            return Ok(None);
        }
        let expanded = KaldiLattice {
            start: 0,
            states,
            compact: true,
        };
        let mut result = expanded.determinize_words(f64::MAX, 1., 1e-6, 0)?;
        for (fin, arcs) in &mut result.states {
            if let Some((g, _, _)) = fin {
                *g *= scale;
            }
            for (_, _, g, _, _) in arcs {
                *g *= scale;
            }
        }
        Ok(Some(result))
    }
}

#[pymethods]
impl ConstArpaLm {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        py.detach(|| Self::parse(std::fs::read(path)?))
    }

    fn log_probability(&self, word: u32, history: Vec<u32>) -> PyResult<f32> {
        self.probability(word, &history)
    }

    fn rescore(
        &self,
        py: Python<'_>,
        lattice: &KaldiLattice,
        scale: f32,
    ) -> PyResult<Option<KaldiLattice>> {
        py.detach(|| self.compose(lattice, scale))
    }
}
