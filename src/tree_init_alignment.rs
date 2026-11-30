//! Transfer a frame alignment to another acoustic tree with the same HMM topology.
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

    fn convert(&self, ids: Vec<usize>, reorder: bool) -> PyResult<Option<Vec<usize>>> {
        let (segments, valid) = self.old_model.segments(&ids)?;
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
        let mut result = Vec::with_capacity(ids.len());
        for (i, &(old_phone, len)) in segments.iter().enumerate() {
            let ctx = &phones[i..i + self.tree.width];
            let p = ctx[self.tree.central] as usize;
            let states = self.new_topo.entry(p)?;
            if self.old_topo.entry(old_phone)? != states {
                return Err(invalid(
                    "alignment conversion requires matching per-phone HMM topologies",
                ));
            }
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
            for &id in &ids[start..start + len] {
                let (s, arc) = self.old_ids[id];
                result.push(bases[s] + arc);
            }
            if change_order {
                self.change_order(&mut result[start..])?;
            }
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
