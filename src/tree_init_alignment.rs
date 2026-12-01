//! Transfer alignments between trees, including reduced-frame-rate chain topology.
use crate::gmm::BinaryModel;
use crate::phone_alignment::{is_reordered, TransitionModel};
use crate::train_graph_model::{invalid, Topology, Tree};
use pyo3::prelude::*;
use std::collections::HashMap;

fn read_topology(model: &[u8]) -> PyResult<Topology> {
    let mut r = BinaryModel(model);
    r.expect(b"\0B")?;
    Topology::read(&mut r).map(|(t, _, _)| t)
}

#[pyclass(frozen)]
pub(crate) struct AlignmentConverter {
    old_model: TransitionModel,
    new_model: TransitionModel,
    old_topo: Topology,
    new_topo: Topology,
    old_ids: Vec<(usize, usize)>,
    new_bases: HashMap<(usize, usize, usize, usize), usize>,
    phone_map: Option<HashMap<usize, usize>>,
    tree: Tree,
}

#[pymethods]
impl AlignmentConverter {
    #[new]
    #[pyo3(signature=(old_model,new_model,tree,phone_map=None))]
    fn new(
        old_model: &[u8],
        new_model: &[u8],
        tree: &[u8],
        phone_map: Option<HashMap<usize, usize>>,
    ) -> PyResult<Self> {
        let old_topo = read_topology(old_model)?;
        let new_topo = read_topology(new_model)?;
        let mut old_ids = vec![(0, 0)];
        for &(p, s, _, _) in &old_topo.tuples {
            let state = old_topo
                .entry(p)?
                .get(s)
                .ok_or_else(|| invalid("invalid HMM state"))?;
            old_ids.extend((0..state.arcs.len()).map(|arc| (s, arc)));
        }
        let mut new_bases = HashMap::new();
        let mut id = 1;
        for &tuple in &new_topo.tuples {
            let (p, s, _, _) = tuple;
            let state = new_topo
                .entry(p)?
                .get(s)
                .ok_or_else(|| invalid("invalid HMM state"))?;
            new_bases.insert(tuple, id);
            id += state.arcs.len();
        }
        Ok(Self {
            old_model: TransitionModel::new(old_model)?,
            new_model: TransitionModel::new(new_model)?,
            old_topo,
            new_topo,
            old_ids,
            new_bases,
            phone_map,
            tree: Tree::read(tree)?,
        })
    }

    #[pyo3(signature=(ids, reorder, factor=1, repeat=false))]
    fn convert(
        &self,
        ids: Vec<usize>,
        reorder: bool,
        factor: usize,
        repeat: bool,
    ) -> PyResult<Option<Vec<usize>>> {
        if factor == 0 {
            return Err(invalid("frame subsampling factor must be positive"));
        }
        if factor == 1 || !repeat {
            return self.convert_shift(&ids, reorder, factor, factor - 1);
        }
        let mut runs = Vec::new();
        for shift in (0..factor).rev() {
            let Some(run) = self.convert_shift(&ids, reorder, factor, shift)? else {
                return Ok(None);
            };
            runs.push(run);
        }
        let mut out = Vec::with_capacity(ids.len());
        for i in 0..ids.len().div_ceil(factor) {
            for run in &runs {
                if let Some(&tid) = run.get(i) {
                    out.push(tid);
                }
            }
        }
        Ok(Some(out))
    }
}

impl AlignmentConverter {
    fn convert_shift(
        &self,
        ids: &[usize],
        reorder: bool,
        factor: usize,
        shift: usize,
    ) -> PyResult<Option<Vec<usize>>> {
        let (segments, valid) = self.old_model.segments(ids)?;
        if !valid {
            return Ok(None);
        }
        let path = ids
            .iter()
            .map(|&id| self.old_model.transition(id))
            .collect::<PyResult<Vec<_>>>()?;
        let change_order = is_reordered(&path)? != reorder;
        let mut phones = vec![0_u32; segments.len() + self.tree.width - 1];
        for (i, &(phone, _)) in segments.iter().enumerate() {
            let mapped = match &self.phone_map {
                Some(map) => *map
                    .get(&phone)
                    .ok_or_else(|| invalid(format!("no mapping for phone {phone}")))?,
                None => phone,
            };
            phones[i + self.tree.central] = u32::try_from(mapped).map_err(invalid)?;
        }
        let mut lengths = Vec::with_capacity(segments.len());
        let mut minimum = Vec::with_capacity(segments.len());
        let mut time = 0usize;
        for (i, &(_, duration)) in segments.iter().enumerate() {
            let next = time + duration;
            lengths.push((next + shift) / factor - (time + shift) / factor);
            let states = self
                .new_topo
                .entry(phones[i + self.tree.central] as usize)?;
            let mut steps = vec![usize::MAX; states.len()];
            steps[0] = 0;
            // Topologies can contain backward arcs; compute minimum emitting frames by relaxation.
            for _ in 0..states.len() {
                let mut changed = false;
                for (s, hmm) in states.iter().enumerate() {
                    let n = steps[s].saturating_add(usize::from(hmm.forward >= 0));
                    for &(dest, _) in &hmm.arcs {
                        if n < steps[dest] {
                            steps[dest] = n;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            minimum.push(*steps.last().ok_or_else(|| invalid("empty HMM topology"))?);
            time = next;
        }
        if !balance_lengths(&mut lengths, &minimum) {
            return Ok(None);
        }
        let mut old_start = 0;
        let mut result = Vec::with_capacity(lengths.iter().sum());
        for (i, &(old_phone, len)) in segments.iter().enumerate() {
            let ctx = &phones[i..i + self.tree.width];
            let p = ctx[self.tree.central] as usize;
            let states = self.new_topo.entry(p)?;
            let mut bases = Vec::with_capacity(states.len());
            for (s, state) in states.iter().enumerate() {
                if state.forward < 0 {
                    bases.push(0);
                    continue;
                }
                let forward = self.tree.pdf(ctx, state.forward)?;
                let looping = if state.forward == state.looping {
                    forward
                } else {
                    self.tree.pdf(ctx, state.looping)?
                };
                bases.push(
                    *self
                        .new_bases
                        .get(&(p, s, forward, looping))
                        .ok_or_else(|| invalid("new transition tuple missing"))?,
                );
            }
            let start = result.len();
            let length = lengths[i];
            if length == len && self.old_topo.entry(old_phone)? == states {
                for &id in &ids[old_start..old_start + len] {
                    let (s, arc) = self.old_ids[id];
                    result.push(bases[s] + arc);
                }
                if change_order {
                    self.change_order(&mut result[start..])?;
                }
            } else if states.len() == 2 && states[0].arcs.len() == 2 && states[1].arcs.is_empty() {
                // The chain topology has exactly one valid path of each positive duration.
                let arcs = &states[0].arcs;
                let loop_arc = arcs
                    .iter()
                    .position(|a| a.0 == 0)
                    .ok_or_else(|| invalid("missing chain self loop"))?;
                let forward = arcs
                    .iter()
                    .position(|a| a.0 == 1)
                    .ok_or_else(|| invalid("missing chain forward transition"))?;
                result.extend(std::iter::repeat_n(bases[0] + loop_arc, length - 1));
                result.push(bases[0] + forward);
                if reorder {
                    self.change_order(&mut result[start..])?;
                }
            } else {
                return Err(invalid(
                    "random alignment conversion for this target topology is unsupported",
                ));
            }
            old_start += len;
        }
        Ok(Some(result))
    }
}

impl AlignmentConverter {
    fn change_order(&self, ids: &mut [usize]) -> PyResult<()> {
        let mut start = 0;
        while start < ids.len() {
            let first = self.new_model.transition(ids[start])?;
            let mut end = start + 1;
            while end < ids.len() {
                let next = self.new_model.transition(ids[end])?;
                if next.transition_state != first.transition_state {
                    break;
                }
                if !next.self_loop {
                    if first.self_loop {
                        end += 1;
                    }
                    break;
                }
                end += 1;
            }
            ids.swap(start, end - 1);
            start = end;
        }
        Ok(())
    }
}

// Kaldi ComputeNewPhoneLengths borrows one frame from the closest phone with
// spare duration, measured in intervening frames. Equal distances favor the left.
fn balance_lengths(lengths: &mut [usize], minima: &[usize]) -> bool {
    while lengths.iter().zip(minima).any(|(n, m)| n < m) {
        for i in 0..lengths.len() {
            if lengths[i] >= minima[i] {
                continue;
            }
            let donor = |range: &mut dyn Iterator<Item = usize>| {
                let mut distance = 0;
                for j in range {
                    if lengths[j] > minima[j] {
                        return Some((distance, j));
                    }
                    distance += lengths[j];
                }
                None
            };
            let left = donor(&mut (0..i).rev());
            let right = donor(&mut (i + 1..lengths.len()));
            let Some((_, j)) = left.into_iter().chain(right).min() else {
                return false;
            };
            lengths[i] += 1;
            lengths[j] -= 1;
        }
    }
    true
}
