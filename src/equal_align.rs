//! Evenly distribute the spare frames on emitting self-loops of a transcript graph.
use crate::feature_archive::codec::Header;
use crate::kaldi_random::Random;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustfst::prelude::*;

fn invalid(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

#[pyfunction]
pub(crate) fn equal_alignment(
    key: &str,
    graph: &[u8],
    features: &[u8],
) -> PyResult<Option<Vec<u32>>> {
    let length = Header::parse(features).map_err(invalid)?.rows;
    let fst = VectorFst::<TropicalWeight>::load(graph).map_err(invalid)?;
    let Some(start) = fst.start() else {
        return Ok(None);
    };
    let seed = key.bytes().fold(0u32, |hash, b| {
        hash.wrapping_mul(7853).wrapping_add((b as i8) as u32)
    });
    let mut rng = Random(seed);
    let budget = fst.num_states().saturating_mul(1024).saturating_add(length);
    for _ in 0..10 {
        let mut path = Vec::new();
        let mut state = start;
        let mut num_emitting = 0;
        let mut finished = false;
        for _ in 0..budget {
            let arcs = fst.get_trs(state).map_err(invalid)?;
            let arcs = arcs.trs();
            let final_state = fst.final_weight(state).map_err(invalid)?.is_some();
            let choices = arcs.len() + usize::from(final_state);
            if choices == 0 {
                return Err(invalid("dead end in training graph"));
            }
            let index = if choices == 1 {
                0
            } else {
                rng.next() % choices
            };
            let label = if index == arcs.len() {
                0
            } else {
                let arc = &arcs[index];
                if arc.nextstate == state {
                    continue;
                }
                num_emitting += usize::from(arc.ilabel != 0);
                arc.ilabel
            };
            let loop_id = arcs
                .iter()
                .find(|a| a.nextstate == state && a.ilabel != 0)
                .map(|a| a.ilabel);
            path.push((loop_id, label));
            if index == arcs.len() {
                finished = true;
                break;
            }
            state = arcs[index].nextstate;
        }
        if !finished || num_emitting > length {
            continue;
        }
        let extra = length - num_emitting;
        let loops = path.iter().filter(|(l, _)| l.is_some()).count();
        if extra > 0 && loops == 0 {
            return Ok(None);
        }
        let mut remaining = extra.checked_rem(loops).unwrap_or(0);
        let each = extra.checked_div(loops).unwrap_or(0);
        let mut output = Vec::with_capacity(length);
        for (loop_id, label) in path {
            if let Some(id) = loop_id {
                output.extend(std::iter::repeat_n(id, each + usize::from(remaining > 0)));
                remaining = remaining.saturating_sub(1);
            }
            if label != 0 {
                output.push(label);
            }
        }
        return Ok(Some(output));
    }
    Ok(None)
}
