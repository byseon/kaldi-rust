//! Kaldi raw and compact vector lattices with separate acoustic and graph costs.
use crate::train_graph_model::invalid;
use pyo3::{exceptions::PyEOFError, prelude::*, types::PyBytes};
use std::collections::BTreeMap;

pub(crate) type Weight = (f32, f32, Vec<u32>);
pub(crate) type Arc = (usize, u32, f32, f32, Vec<u32>);
pub(crate) type State = (Option<Weight>, Vec<Arc>);
type Posterior = Vec<Vec<(u32, f32)>>;
const MAGIC: u32 = 0x7eb2fdd6;

#[pyclass(frozen)]
#[derive(Clone)]
pub(crate) struct KaldiLattice {
    pub(crate) start: usize,
    pub(crate) states: Vec<State>,
    #[pyo3(get)]
    pub(crate) compact: bool,
}

struct Input<'a>(&'a [u8]);
impl<'a> Input<'a> {
    fn take(&mut self, n: usize) -> PyResult<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| PyEOFError::new_err("truncated lattice"))?;
        self.0 = tail;
        Ok(head)
    }
    fn uint(&mut self) -> PyResult<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn long(&mut self) -> PyResult<usize> {
        usize::try_from(i64::from_le_bytes(self.take(8)?.try_into().unwrap())).map_err(invalid)
    }
    fn name(&mut self) -> PyResult<&'a [u8]> {
        let n = self.uint()?;
        self.take(n as usize)
    }
    fn weight(&mut self, compact: bool) -> PyResult<Weight> {
        let g = f32::from_bits(self.uint()?);
        let a = f32::from_bits(self.uint()?);
        let ids = if compact {
            let count = self.uint()? as usize;
            self.take(count * 4)?
                .chunks_exact(4)
                .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                .collect()
        } else {
            Vec::new()
        };
        Ok((g, a, ids))
    }
}

fn put_weight(out: &mut Vec<u8>, g: f32, a: f32, ids: &[u32], compact: bool) {
    out.extend(g.to_le_bytes());
    out.extend(a.to_le_bytes());
    if compact {
        out.extend((ids.len() as u32).to_le_bytes());
        for &id in ids {
            out.extend(id.to_le_bytes());
        }
    }
}

fn add_log(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    a.max(b) + (a.min(b) - a.max(b)).exp().ln_1p()
}

impl KaldiLattice {
    fn best_arc_trace(
        &self,
        acoustic_scale: f32,
        lm_scale: f32,
        word_penalty: f32,
    ) -> PyResult<(Vec<(usize, usize)>, usize)> {
        let order = self.order()?;
        let mut costs = vec![f64::INFINITY; order.len()];
        costs[self.start] = 0.;
        let mut pred = vec![None; order.len()];
        let mut best = (f64::INFINITY, 0);
        for s in order {
            let previous = costs[s];
            for (i, (dest, w, g, a, _)) in self.states[s].1.iter().enumerate() {
                let cost = previous
                    + f64::from(g * lm_scale + a * acoustic_scale)
                    + if *w == 0 { 0. } else { f64::from(word_penalty) };
                if cost < costs[*dest] {
                    costs[*dest] = cost;
                    pred[*dest] = Some((s, i));
                }
            }
            if let Some((g, a, _)) = &self.states[s].0 {
                let end = previous + f64::from(g * lm_scale + a * acoustic_scale);
                if end < best.0 {
                    best = (end, s);
                }
            }
        }
        if !best.0.is_finite() {
            return Err(invalid("lattice has no accepting path"));
        }
        let mut current = best.1;
        let mut trace = Vec::new();
        while let Some((s, i)) = pred[current] {
            trace.push((s, i));
            current = s;
        }
        Ok((trace, best.1))
    }

    pub(crate) fn order(&self) -> PyResult<Vec<usize>> {
        let mut incoming = vec![0usize; self.states.len()];
        for (_, arcs) in &self.states {
            for (dest, ..) in arcs {
                incoming[*dest] += 1;
            }
        }
        let mut order: Vec<_> = incoming
            .iter()
            .enumerate()
            .filter(|(_, n)| **n == 0)
            .map(|(i, _)| i)
            .collect();
        let mut i = 0;
        while i < order.len() {
            for (dest, ..) in &self.states[order[i]].1 {
                incoming[*dest] -= 1;
                if incoming[*dest] == 0 {
                    order.push(*dest);
                }
            }
            i += 1;
        }
        if order.len() != self.states.len() {
            return Err(invalid("lattice graph contains a cycle"));
        }
        Ok(order)
    }

    pub(crate) fn times(&self, order: &[usize]) -> PyResult<Vec<usize>> {
        let mut times = vec![usize::MAX; self.states.len()];
        times[self.start] = 0;
        for &s in order {
            if times[s] == usize::MAX {
                continue;
            }
            for (dest, _, _, _, ids) in &self.states[s].1 {
                let end = times[s] + ids.len();
                if times[*dest] != usize::MAX && times[*dest] != end {
                    return Err(invalid("inconsistent frame times in lattice"));
                }
                times[*dest] = end;
            }
        }
        Ok(times)
    }

    fn validate(&self) -> PyResult<()> {
        if self.start >= self.states.len() {
            return Err(invalid("empty lattice or invalid start state"));
        }
        for (final_weight, arcs) in &self.states {
            if final_weight.as_ref().is_some_and(|(g, a, ids)| {
                !g.is_finite() || !a.is_finite() || (!self.compact && !ids.is_empty())
            }) {
                return Err(invalid("invalid lattice final weight"));
            }
            for (dest, _, g, a, ids) in arcs {
                if !g.is_finite()
                    || !a.is_finite()
                    || *dest >= self.states.len()
                    || (!self.compact && ids.len() > 1)
                {
                    return Err(invalid("invalid lattice arc"));
                }
            }
        }
        Ok(())
    }
}

#[pymethods]
impl KaldiLattice {
    /// Return (word ID, start frame, duration in frames) on a word-aligned
    /// linear CompactLattice. Epsilon arcs carry optional silence duration.
    fn word_intervals(&self) -> PyResult<Vec<(u32, usize, usize)>> {
        if !self.compact {
            return Err(invalid("expected a compact lattice"));
        }
        let mut result = Vec::new();
        let mut state = self.start;
        let mut frame = 0;
        for _ in 0..self.states.len() {
            let (final_weight, arcs) = &self.states[state];
            match (final_weight, &arcs[..]) {
                (Some(_), []) => return Ok(result),
                (None, [(next, word, _, _, ids)]) => {
                    result.push((*word, frame, ids.len()));
                    frame += ids.len();
                    state = *next;
                }
                _ => return Err(invalid("expected a single-path word-aligned lattice")),
            }
        }
        Err(invalid("cycle in a word-aligned lattice"))
    }

    #[pyo3(signature=(beam=6.,acoustic_scale=1.,delta=0.0009765625,max_memory=50000000))]
    fn determinize(
        &self,
        py: Python<'_>,
        beam: f64,
        acoustic_scale: f32,
        delta: f32,
        max_memory: usize,
    ) -> PyResult<Self> {
        py.detach(|| self.determinize_words(beam, acoustic_scale, delta, max_memory))
    }

    #[pyo3(signature=(decoder,beam=6.,acoustic_scale=1.,delta=0.0009765625,max_memory=50000000))]
    fn phone_determinize(
        &self,
        py: Python<'_>,
        decoder: &Bound<'_, PyAny>,
        beam: f64,
        acoustic_scale: f32,
        delta: f32,
        max_memory: usize,
    ) -> PyResult<Self> {
        let gmm_borrow;
        let starts = if let Ok(gmm) = decoder.cast::<crate::decoder::_GmmDecoder>() {
            gmm_borrow = gmm.try_borrow()?;
            &gmm_borrow.phone_starts
        } else {
            &decoder
                .cast::<crate::nnet_decode::_MappedLatticeDecoder>()?
                .get()
                .phone_starts
        };
        py.detach(|| self.phone_pass(starts, beam, acoustic_scale, delta, max_memory))
    }

    #[pyo3(signature=(model,features,old_acoustic_scale=0.))]
    fn rescore(
        &self,
        py: Python<'_>,
        model: &crate::align_cli::_AlignmentModel,
        features: &[u8],
        old_acoustic_scale: f32,
    ) -> PyResult<Self> {
        py.detach(|| self.rescore_gmm(model, features, old_acoustic_scale))
    }

    fn pruned(&self, beam: f64, acoustic_scale: f32) -> PyResult<Self> {
        self.prune_beam(beam, acoustic_scale)
    }
    fn compacted(&self) -> PyResult<Self> {
        self.factor()
    }

    #[staticmethod]
    #[pyo3(signature=(start,states,compact=true))]
    fn from_parts(start: usize, states: Vec<State>, compact: bool) -> PyResult<Self> {
        let lat = Self {
            start,
            states,
            compact,
        };
        lat.validate()?;
        Ok(lat)
    }

    fn parts(&self) -> (usize, Vec<State>) {
        (self.start, self.states.clone())
    }

    #[staticmethod]
    fn read_prefix(data: &[u8]) -> PyResult<(Self, usize)> {
        let mut r = Input(data);
        if r.uint()? != MAGIC || r.name()? != b"vector" {
            return Err(invalid("expected a binary OpenFst vector lattice"));
        }
        let compact = match r.name()? {
            b"compactlattice44" => true,
            b"lattice4" => false,
            _ => return Err(invalid("unsupported lattice arc type")),
        };
        if r.uint()? != 2 || r.uint()? != 0 {
            return Err(invalid("unsupported vector lattice version or flags"));
        }
        r.take(8)?;
        let start = r.long()?;
        let count = r.long()?;
        r.take(8)?;
        let mut states = Vec::new();
        for _ in 0..count {
            let (g, a, final_ids) = r.weight(compact)?;
            let final_weight = if g == f32::INFINITY && a == f32::INFINITY {
                None
            } else {
                Some((g, a, final_ids))
            };
            let mut arcs = Vec::new();
            for _ in 0..r.long()? {
                let tid = r.uint()?;
                let word = r.uint()?;
                let (g, a, mut ids) = r.weight(compact)?;
                if compact && tid != word {
                    return Err(invalid("compact lattice is not an acceptor"));
                }
                if !compact && tid != 0 {
                    ids.push(tid);
                }
                let dest = r.uint()? as usize;
                arcs.push((dest, word, g, a, ids));
            }
            states.push((final_weight, arcs));
        }
        let len = data.len() - r.0.len();
        Ok((Self::from_parts(start, states, compact)?, len))
    }

    #[staticmethod]
    fn read(data: &[u8]) -> PyResult<Self> {
        let (lat, n) = Self::read_prefix(data)?;
        if n != data.len() {
            return Err(invalid("trailing bytes after lattice"));
        }
        Ok(lat)
    }

    fn bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut out = Vec::new();
        out.extend(MAGIC.to_le_bytes());
        let tag = if self.compact {
            b"compactlattice44".as_slice()
        } else {
            b"lattice4".as_slice()
        };
        for name in [b"vector".as_slice(), tag] {
            out.extend((name.len() as u32).to_le_bytes());
            out.extend(name);
        }
        out.extend(2_i32.to_le_bytes());
        out.extend(0_i32.to_le_bytes());
        out.extend(3_u64.to_le_bytes());
        for size in [self.start, self.states.len(), 0] {
            out.extend((size as i64).to_le_bytes());
        }
        for (final_weight, arcs) in &self.states {
            if let Some((g, a, ids)) = final_weight {
                put_weight(&mut out, *g, *a, ids, self.compact);
            } else {
                put_weight(&mut out, f32::INFINITY, f32::INFINITY, &[], self.compact);
            }
            out.extend((arcs.len() as i64).to_le_bytes());
            for (dest, word, g, a, ids) in arcs {
                let ilabel = if self.compact {
                    *word
                } else {
                    ids.first().copied().unwrap_or(0)
                };
                out.extend(ilabel.to_le_bytes());
                out.extend(word.to_le_bytes());
                put_weight(&mut out, *g, *a, ids, self.compact);
                out.extend((*dest as u32).to_le_bytes());
            }
        }
        PyBytes::new(py, &out)
    }

    #[pyo3(signature=(acoustic_scale=1.,lm_scale=1.,word_penalty=0.))]
    fn scaled(&self, acoustic_scale: f32, lm_scale: f32, word_penalty: f32) -> PyResult<Self> {
        let mut result = self.clone();
        for (fw, arcs) in &mut result.states {
            if let Some((g, a, _)) = fw {
                *g *= lm_scale;
                *a *= acoustic_scale;
            }
            for (_, w, g, a, _) in arcs {
                *g = *g * lm_scale + if *w == 0 { 0. } else { word_penalty };
                *a *= acoustic_scale;
            }
        }
        result.validate()?;
        Ok(result)
    }

    fn one_best_lattice(
        &self,
        acoustic_scale: f32,
        lm_scale: f32,
        word_penalty: f32,
    ) -> PyResult<Self> {
        let compact = crate::lattice_eval::as_compact(self)?;
        let (trace, last) =
            compact.best_arc_trace(acoustic_scale, lm_scale, word_penalty.max(0.0))?;
        let mut states = Vec::with_capacity(trace.len() + 1);
        for (s, i) in trace.into_iter().rev() {
            let (_, word, graph, acoustic, ids) = &compact.states[s].1[i];
            states.push((
                None,
                vec![(states.len() + 1, *word, *graph, *acoustic, ids.clone())],
            ));
        }
        states.push((compact.states[last].0.clone(), Vec::new()));
        Ok(Self {
            start: 0,
            states,
            compact: true,
        })
    }

    fn align_phones(
        &self,
        model: &crate::phone_alignment::TransitionModel,
        reorder: bool,
        replace_output_symbols: bool,
        remove_epsilon: bool,
    ) -> PyResult<(Self, bool)> {
        crate::lattice_phones::align(self, model, reorder, replace_output_symbols, remove_epsilon)
    }

    #[pyo3(signature=(acoustic_scale=1.,lm_scale=1.,word_penalty=0.))]
    pub(crate) fn best_path(
        &self,
        acoustic_scale: f32,
        lm_scale: f32,
        word_penalty: f32,
    ) -> PyResult<(Vec<u32>, Vec<u32>)> {
        let (trace, last) = self.best_arc_trace(acoustic_scale, lm_scale, word_penalty)?;
        let mut words = Vec::new();
        let mut alignment = Vec::new();
        for (s, i) in trace.into_iter().rev() {
            let (_, w, _, _, ids) = &self.states[s].1[i];
            if *w != 0 {
                words.push(*w);
            }
            alignment.extend(ids);
        }
        alignment.extend(&self.states[last].0.as_ref().unwrap().2);
        Ok((words, alignment))
    }

    #[pyo3(signature=(acoustic_scale=1.,lm_scale=1.))]
    pub(crate) fn posteriors(&self, acoustic_scale: f64, lm_scale: f64) -> PyResult<Posterior> {
        Ok(self.forward_backward(acoustic_scale, lm_scale)?.0)
    }

    #[pyo3(signature=(acoustic_scale=1.,lm_scale=1.))]
    fn forward_backward(&self, acoustic_scale: f64, lm_scale: f64) -> PyResult<(Posterior, f64)> {
        let order = self.order()?;
        let times = self.times(&order)?;
        let cost = |g: f32, a: f32| -(f64::from(g) * lm_scale + f64::from(a) * acoustic_scale);
        let mut alpha = vec![f64::NEG_INFINITY; order.len()];
        alpha[self.start] = 0.;
        let mut beta = vec![f64::NEG_INFINITY; order.len()];
        for &s in &order {
            for (dest, _, g, a, _) in &self.states[s].1 {
                alpha[*dest] = add_log(alpha[*dest], alpha[s] + cost(*g, *a));
            }
        }
        let mut frames = 0;
        for &s in order.iter().rev() {
            if let Some((g, a, ids)) = &self.states[s].0 {
                beta[s] = cost(*g, *a);
                if times[s] != usize::MAX {
                    frames = frames.max(times[s] + ids.len());
                }
            }
            for (dest, _, g, a, _) in &self.states[s].1 {
                beta[s] = add_log(beta[s], beta[*dest] + cost(*g, *a));
            }
        }
        let total = beta[self.start];
        if !total.is_finite() {
            return Err(invalid("lattice has no accepting path"));
        }
        let mut posts = vec![BTreeMap::new(); frames];
        for &s in &order {
            if !alpha[s].is_finite() {
                continue;
            }
            let mut add = |ids: &[u32], logprob: f64| {
                let p = (alpha[s] + logprob - total).exp() as f32;
                if p != 0. {
                    for (offset, &id) in ids.iter().enumerate() {
                        *posts[times[s] + offset].entry(id).or_insert(0.) += p;
                    }
                }
            };
            if let Some((g, a, ids)) = &self.states[s].0 {
                add(ids, cost(*g, *a));
            }
            for (dest, _, g, a, ids) in &self.states[s].1 {
                add(ids, cost(*g, *a) + beta[*dest]);
            }
        }
        Ok((
            posts.into_iter().map(|p| p.into_iter().collect()).collect(),
            total,
        ))
    }
}
