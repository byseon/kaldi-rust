//! Per-frame depth, acoustic/graph scaling, and raw/compact lattice conversion.
use crate::lattice::{KaldiLattice, State};
use crate::train_graph_model::invalid;
use pyo3::prelude::*;

pub(crate) fn as_compact(lat: &KaldiLattice) -> PyResult<KaldiLattice> {
    if lat.compact {
        return Ok(lat.clone());
    }
    let order = lat.order()?;
    let n = lat.states.len();
    let mut incoming = vec![0; n];
    for (_, arcs) in &lat.states {
        for (dst, ..) in arcs {
            incoming[*dst] += 1;
        }
    }
    // Factor non-branching chains until a final, initial, or word-output state.
    let mut mapping = vec![usize::MAX; n];
    let mut count = 0;
    for &s in &order {
        let (fin, arcs) = &lat.states[s];
        if s == lat.start || fin.is_some() || incoming[s] != 1 || arcs.len() != 1 || arcs[0].1 != 0
        {
            mapping[s] = count;
            count += 1;
        }
    }
    let mut states: Vec<State> = vec![(None, Vec::new()); count];
    for &s in &order {
        if mapping[s] == usize::MAX {
            continue;
        }
        let (fin, edges) = &lat.states[s];
        let (final_cost, out) = &mut states[mapping[s]];
        *final_cost = fin.clone();
        for (dst, word, graph, acoustic, ids) in edges {
            let (mut d, mut g, mut a, mut labels) = (*dst, *graph, *acoustic, ids.clone());
            while mapping[d] == usize::MAX {
                let next = &lat.states[d].1[0];
                d = next.0;
                g += next.2;
                a += next.3;
                labels.extend_from_slice(&next.4);
            }
            out.push((mapping[d], *word, g, a, labels));
        }
    }
    Ok(KaldiLattice {
        start: mapping[lat.start],
        states,
        compact: true,
    })
}

pub(crate) fn as_raw(lat: &KaldiLattice) -> KaldiLattice {
    if !lat.compact {
        return lat.clone();
    }
    let mut states: Vec<State> = vec![(None, Vec::new()); lat.states.len()];
    for (s, (final_cost, edges)) in lat.states.iter().enumerate() {
        if let Some((g, a, ids)) = final_cost {
            let mut cur = s;
            for (i, tid) in ids.iter().enumerate() {
                let next = states.len();
                states.push((None, Vec::new()));
                let (graph, acoustic) = if i == 0 { (*g, *a) } else { (0., 0.) };
                states[cur].1.push((next, 0, graph, acoustic, vec![*tid]));
                cur = next;
            }
            states[cur].0 = Some(if ids.is_empty() {
                (*g, *a, vec![])
            } else {
                (0., 0., vec![])
            });
        }
        for (dst, word, graph, acoustic, ids) in edges {
            let mut cur = s;
            for i in 0..ids.len().max(1) {
                let next = if i + 1 < ids.len() {
                    states.push((None, Vec::new()));
                    states.len() - 1
                } else {
                    *dst
                };
                let (w, g, a) = if i == 0 {
                    (*word, *graph, *acoustic)
                } else {
                    (0, 0., 0.)
                };
                states[cur]
                    .1
                    .push((next, w, g, a, ids.get(i).copied().into_iter().collect()));
                cur = next;
            }
        }
    }
    KaldiLattice {
        start: lat.start,
        states,
        compact: false,
    }
}

#[pyfunction]
pub(crate) fn lattice_rescale(
    lat: &KaldiLattice,
    scales: [f32; 4],
    penalty: f32,
    compact: bool,
) -> PyResult<KaldiLattice> {
    if scales.iter().any(|f| !f.is_finite()) || !penalty.is_finite() {
        return Err(invalid("lattice scales and penalties must be finite"));
    }
    let mut out = if compact {
        as_compact(lat)?
    } else {
        as_raw(lat)
    };
    let scale = |g: &mut f32, a: &mut f32| {
        let (graph, acoustic) = (f64::from(*g), f64::from(*a));
        *g = (graph * f64::from(scales[0]) + acoustic * f64::from(scales[1])) as f32;
        *a = (graph * f64::from(scales[2]) + acoustic * f64::from(scales[3])) as f32;
    };
    for (fin, arcs) in &mut out.states {
        if let Some((g, a, _)) = fin {
            scale(g, a);
        }
        for (_, word, g, a, _) in arcs {
            scale(g, a);
            if *word != 0 {
                *g += penalty;
            }
        }
    }
    Ok(out)
}

#[pyfunction]
pub(crate) fn lattice_depth(lat: &KaldiLattice) -> PyResult<Vec<i32>> {
    // An arc contributes one active path on each frame spanned by its string.
    // Accumulate endpoints so the cost is proportional to arcs plus frames.
    let order = lat.order()?;
    let times = lat.times(&order)?;
    let mut changes = vec![0_i32];
    for &s in &order {
        let begin = times[s];
        if begin == usize::MAX {
            continue;
        }
        let (fin, arcs) = &lat.states[s];
        for n in arcs
            .iter()
            .map(|arc| arc.4.len())
            .chain(fin.iter().map(|weight| weight.2.len()))
        {
            let end = begin + n;
            if end >= changes.len() {
                changes.resize(end + 1, 0);
            }
            changes[begin] += 1;
            changes[end] -= 1;
        }
    }
    changes.pop();
    let mut active = 0;
    for delta in &mut changes {
        active += *delta;
        *delta = active;
    }
    Ok(changes)
}
