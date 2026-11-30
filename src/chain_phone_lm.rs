//! Unsmoothed phone LM adapted from Kaldi chain/language-model.cc.
//! Copyright 2015 Johns Hopkins University (Daniel Povey). Modified for Rust.
//! See licenses/Kaldi-COPYING.txt.
use crate::fst_tools::{save_vector, Symbols};
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use rustfst::prelude::*;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

#[derive(Default)]
struct State {
    history: Vec<u32>,
    counts: BTreeMap<u32, u64>,
    total: u64,
    with_parents: u64,
    backoff: Option<usize>,
    allowed: bool,
}

struct Estimator {
    order: usize,
    keep_order: usize,
    index: HashMap<Vec<u32>, usize>,
    states: Vec<State>,
}

fn likelihood(counts: &BTreeMap<u32, u64>, total: u64) -> f32 {
    counts
        .values()
        .map(|&n| n as f64 * (n as f64 / total as f64).ln())
        .sum::<f64>() as f32
}

impl Estimator {
    fn state(&mut self, history: &[u32]) -> usize {
        if let Some(&id) = self.index.get(history) {
            return id;
        }
        let id = self.states.len();
        self.index.insert(history.to_vec(), id);
        self.states.push(State {
            history: history.to_vec(),
            ..State::default()
        });
        if history.len() >= self.keep_order {
            self.states[id].backoff = Some(self.state(&history[1..]));
        }
        id
    }

    fn add(&mut self, phones: &[u32]) -> PyResult<()> {
        if phones.contains(&0) {
            return Err(invalid("expected positive phone labels"));
        }
        let mut history = vec![0];
        for &phone in phones.iter().chain(std::iter::once(&0)) {
            let id = self.state(&history);
            let state = &mut self.states[id];
            *state.counts.entry(phone).or_default() += 1;
            state.total += 1;
            history.push(phone);
            if history.len() == self.order {
                history.remove(0);
            }
        }
        Ok(())
    }

    fn can_back_off(&self, id: usize) -> bool {
        let s = &self.states[id];
        if s.backoff.is_none() || s.total == 0 || s.total != s.with_parents {
            return false;
        }
        if s.history.len() == self.order - 1 {
            return true;
        }
        let mut history = s.history.clone();
        history.push(0);
        for &phone in s.counts.keys().filter(|&&x| x != 0) {
            *history.last_mut().unwrap() = phone;
            if self
                .index
                .get(&history)
                .is_some_and(|&i| self.states[i].with_parents != 0)
            {
                return false;
            }
        }
        true
    }

    fn backoff_cost(&self, id: usize) -> f32 {
        let s = &self.states[id];
        let shorter = &self.states[s.backoff.unwrap()];
        if shorter.total == 0 {
            return (1.0e-15 * s.total as f64) as f32;
        }
        let mut merged = shorter.counts.clone();
        for (&phone, &n) in &s.counts {
            *merged.entry(phone).or_default() += n;
        }
        let change = likelihood(&merged, s.total + shorter.total)
            - likelihood(&s.counts, s.total)
            - likelihood(&shorter.counts, shorter.total);
        (-change).max(0.).abs()
    }

    fn prune(&mut self, extra: usize) {
        for id in 0..self.states.len() {
            let n = self.states[id].total;
            let mut parent = Some(id);
            while let Some(i) = parent {
                self.states[i].with_parents += n;
                parent = self.states[i].backoff;
            }
        }
        let initial = self.states.iter().filter(|s| s.total > 0).count();
        let target = self
            .states
            .iter()
            .filter(|s| s.history.len() == self.keep_order - 1)
            .count()
            .saturating_add(extra);
        if initial <= target {
            return;
        }
        let mut active = initial;
        for phase in 1..=4 {
            let mut queue = BinaryHeap::new();
            for id in 0..self.states.len() {
                self.states[id].allowed = self.can_back_off(id);
                if self.states[id].allowed {
                    queue.push((Reverse(self.backoff_cost(id).to_bits()), id));
                }
            }
            let phase_target = initial - (initial - target) * phase / 4;
            while active > phase_target {
                let Some((Reverse(bits), id)) = queue.pop() else {
                    break;
                };
                let old = f32::from_bits(bits);
                let cost = self.backoff_cost(id);
                if (old - cost).abs() > 0.001 * (old.abs() + cost.abs()) {
                    queue.push((Reverse(cost.to_bits()), id));
                    continue;
                }
                let shorter = self.states[id].backoff.unwrap();
                let counts = std::mem::take(&mut self.states[id].counts);
                if self.states[shorter].total != 0 {
                    active -= 1;
                }
                for (phone, count) in counts {
                    *self.states[shorter].counts.entry(phone).or_default() += count;
                    self.states[shorter].total += count;
                }
                self.states[id].total = 0;
                self.states[id].with_parents = 0;
                self.states[id].allowed = false;
                let was = self.states[shorter].allowed;
                self.states[shorter].allowed = self.can_back_off(shorter);
                if !was && self.states[shorter].allowed {
                    queue.push((Reverse(self.backoff_cost(shorter).to_bits()), shorter));
                }
            }
        }
    }

    fn active_suffix(&self, history: &[u32]) -> PyResult<usize> {
        (0..=history.len())
            .find_map(|i| {
                self.index
                    .get(&history[i..])
                    .copied()
                    .filter(|&id| self.states[id].total > 0)
            })
            .ok_or_else(|| invalid("no active phone LM suffix state"))
    }

    fn finish(&self) -> PyResult<Vec<u8>> {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let ids: Vec<_> = self
            .states
            .iter()
            .map(|s| (s.total > 0).then(|| fst.add_state()))
            .collect();
        fst.set_start(ids[self.active_suffix(&[0])?].unwrap())
            .map_err(invalid)?;
        for (s, id) in self.states.iter().zip(&ids) {
            let Some(id) = *id else {
                continue;
            };
            let mut history = s.history.clone();
            history.push(0);
            for (&phone, &n) in &s.counts {
                let weight = -((n as f64 / s.total as f64).ln() as f32);
                if phone == 0 {
                    fst.set_final(id, weight).map_err(invalid)?;
                } else {
                    *history.last_mut().unwrap() = phone;
                    let dest = ids[self.active_suffix(&history)?].unwrap();
                    fst.add_tr(id, Tr::new(phone, phone, weight, dest))
                        .map_err(invalid)?;
                }
            }
        }
        save_vector(&fst, Symbols::default())
    }
}

#[pyfunction(signature=(phones,ngram_order=4,no_prune_ngram_order=3,num_extra_lm_states=1000))]
pub(crate) fn chain_phone_lm<'py>(
    py: Python<'py>,
    phones: Vec<Vec<u32>>,
    ngram_order: usize,
    no_prune_ngram_order: usize,
    num_extra_lm_states: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    if phones.is_empty() || ngram_order < 2 || !(1..=ngram_order).contains(&no_prune_ngram_order) {
        return Err(invalid("invalid phone LM training set or n-gram orders"));
    }
    let bytes = py.detach(|| {
        let mut estimator = Estimator {
            order: ngram_order,
            keep_order: no_prune_ngram_order,
            index: HashMap::new(),
            states: Vec::new(),
        };
        for row in &phones {
            estimator.add(row)?;
        }
        estimator.prune(num_extra_lm_states);
        estimator.finish()
    })?;
    Ok(PyBytes::new(py, &bytes))
}
