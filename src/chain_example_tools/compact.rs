//! Binary OpenFst StdCompactAcceptorFst v2 as used by chain::Supervision.
use super::codec::Reader;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::VecDeque;

const PREFIX: &[u8] = b"\xd6\xfd\xb2\x7e\x10\0\0\0compact_acceptor\x08\0\0\0standard";

pub(super) struct Compact {
    header: Vec<u8>,
    offsets: Vec<u8>,
    entries: Vec<u8>,
}

fn u32_at(raw: &[u8]) -> u32 {
    u32::from_le_bytes(raw[..4].try_into().unwrap())
}
fn i64_at(raw: &[u8]) -> i64 {
    i64::from_le_bytes(raw[..8].try_into().unwrap())
}

impl Compact {
    pub(super) fn read(reader: &Reader<'_, '_>) -> PyResult<Self> {
        reader.expect(PREFIX)?;
        let header = reader.take(40)?;
        if u32_at(&header) != 2 || u32_at(&header[4..]) != 0 {
            return Err(invalid(
                "expected unaligned compact acceptor v2 without symbol tables",
            ));
        }
        let start = i64_at(&header[16..]);
        let states = i64_at(&header[24..]);
        let arcs = i64_at(&header[32..]);
        if start < 0 || start >= states || states > i64::from(i32::MAX) || arcs < 0 {
            return Err(invalid("invalid compact FST dimensions"));
        }
        let offsets = reader.take((states as usize + 1) * 4)?;
        let count = u32_at(&offsets[offsets.len() - 4..]);
        if u32_at(&offsets) != 0
            || i64::from(count) < arcs
            || i64::from(count) > arcs.saturating_add(states)
            || offsets
                .chunks_exact(4)
                .map(u32_at)
                .zip(offsets[4..].chunks_exact(4).map(u32_at))
                .any(|(a, b)| a > b)
        {
            return Err(invalid("invalid compact FST offsets"));
        }
        Ok(Self {
            header,
            offsets,
            entries: reader.take(count as usize * 12)?,
        })
    }

    pub(super) fn write(&self, out: &mut Vec<u8>) {
        for data in [PREFIX, &self.header, &self.offsets, &self.entries] {
            out.extend_from_slice(data);
        }
    }

    pub(super) fn unpack(&self, pdfs: usize) -> PyResult<VectorFst<TropicalWeight>> {
        let states = self.offsets.len() / 4 - 1;
        let mut graph = VectorFst::new();
        graph.add_states(states);
        graph
            .set_start(i64_at(&self.header[16..]) as u32)
            .map_err(invalid)?;
        for (s, (begin, end)) in self
            .offsets
            .chunks_exact(4)
            .map(u32_at)
            .zip(self.offsets[4..].chunks_exact(4).map(u32_at))
            .enumerate()
        {
            for (i, entry) in self.entries[begin as usize * 12..end as usize * 12]
                .chunks_exact(12)
                .enumerate()
            {
                let label = u32_at(entry);
                let weight = f32::from_le_bytes(entry[4..8].try_into().unwrap());
                let dst = u32_at(&entry[8..]);
                if label == u32::MAX && dst == u32::MAX && i == 0 {
                    graph.set_final(s as u32, weight).map_err(invalid)?;
                } else if (dst as usize) < states && (label as usize) <= pdfs && weight.is_finite()
                {
                    graph
                        .add_tr(s as u32, Tr::new(label, label, weight, dst))
                        .map_err(invalid)?;
                } else {
                    return Err(invalid("invalid supervision FST arc"));
                }
            }
        }
        Ok(graph)
    }

    pub(super) fn pack(graph: &VectorFst<TropicalWeight>) -> PyResult<Self> {
        let mut header = Vec::new();
        header.extend(2u32.to_le_bytes());
        header.extend(0u32.to_le_bytes());
        // OpenFst permits unspecified properties. Set the intrinsic properties
        // of the compact type and let readers compute other properties on demand.
        header.extend(0x0001_0001u64.to_le_bytes());
        header.extend(
            i64::from(graph.start().ok_or_else(|| invalid("empty merged FST"))?).to_le_bytes(),
        );
        header.extend((graph.num_states() as i64).to_le_bytes());
        let mut offsets = Vec::new();
        let mut entries = Vec::new();
        let mut arcs = 0i64;
        for state in graph.states_iter() {
            offsets.extend(
                u32::try_from(entries.len() / 12)
                    .map_err(invalid)?
                    .to_le_bytes(),
            );
            if let Some(weight) = graph.final_weight(state).map_err(invalid)? {
                entries.extend((-1i32).to_le_bytes());
                entries.extend(weight.value().to_le_bytes());
                entries.extend((-1i32).to_le_bytes());
            }
            for arc in graph.get_trs(state).map_err(invalid)?.trs() {
                entries.extend(arc.ilabel.to_le_bytes());
                entries.extend(arc.weight.value().to_le_bytes());
                entries.extend(arc.nextstate.to_le_bytes());
                arcs += 1;
            }
        }
        offsets.extend(
            u32::try_from(entries.len() / 12)
                .map_err(invalid)?
                .to_le_bytes(),
        );
        header.extend(arcs.to_le_bytes());
        Ok(Self {
            header,
            offsets,
            entries,
        })
    }

    pub(super) fn concatenate<'a>(
        fsts: impl Iterator<Item = &'a Compact>,
        pdfs: usize,
    ) -> PyResult<Self> {
        // Append graphs in sequence order, linking each final state to the next
        // start. Track only the last graph's final states for linear construction.
        let mut combined = VectorFst::<TropicalWeight>::new();
        let mut finals = Vec::new();
        for fst in fsts {
            let graph = fst.unpack(pdfs)?;
            let offset = u32::try_from(combined.num_states()).map_err(invalid)?;
            let start = graph
                .start()
                .unwrap()
                .checked_add(offset)
                .ok_or_else(|| invalid("too many merged states"))?;
            combined.add_states(graph.num_states());
            if offset == 0 {
                combined.set_start(start).map_err(invalid)?;
            }
            for (s, w) in finals.drain(..) {
                combined
                    .add_tr(s, Tr::new(0, 0, w, start))
                    .map_err(invalid)?;
            }
            for s in graph.states_iter() {
                let src = s + offset;
                if let Some(weight) = graph.final_weight(s).map_err(invalid)? {
                    finals.push((src, weight));
                }
                for arc in graph.get_trs(s).map_err(invalid)?.trs() {
                    combined
                        .add_tr(
                            src,
                            Tr::new(arc.ilabel, arc.olabel, arc.weight, arc.nextstate + offset),
                        )
                        .map_err(invalid)?;
                }
            }
        }
        for (s, w) in finals {
            combined.set_final(s, w).map_err(invalid)?;
        }
        rm_epsilon::rm_epsilon(&mut combined).map_err(invalid)?;
        breadth_first_sort(&mut combined)?;
        Self::pack(&combined)
    }
}

pub(super) fn breadth_first_sort(combined: &mut VectorFst<TropicalWeight>) -> PyResult<()> {
    let start = combined
        .start()
        .ok_or_else(|| invalid("empty merged FST"))?;
    let mut order = vec![u32::MAX; combined.num_states()];
    order[start as usize] = 0;
    let mut next_id = 1;
    let mut queue = VecDeque::from([start]);
    while let Some(s) = queue.pop_front() {
        for arc in combined.get_trs(s).map_err(invalid)?.trs() {
            let id = &mut order[arc.nextstate as usize];
            if *id == u32::MAX {
                *id = next_id;
                next_id += 1;
                queue.push_back(arc.nextstate);
            }
        }
    }
    if next_id as usize != order.len() {
        return Err(invalid("disconnected merged supervision"));
    }
    state_sort(combined, &order).map_err(invalid)?;
    Ok(())
}
