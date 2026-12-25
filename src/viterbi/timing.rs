//! Exhaustive alignment only needs a transition path. Store each predecessor
//! as an index into the previous frame's active list, never a global offset.
//! Sparse graphs pay for reachable tokens only, even for long recordings.
use super::{epsilon_closure, Alignment, Scratch, State, Token};
use pyo3::{exceptions::PyValueError, prelude::*};

pub(crate) fn align_tiles(
    states: &[State],
    frames: usize,
    scale: f64,
    tile: usize,
    score: impl FnMut(usize, &mut [Vec<f32>]) -> PyResult<()>,
) -> PyResult<Alignment> {
    let max_id = states
        .iter()
        .flat_map(|s| &s.emitting)
        .map(|arc| arc.transition)
        .max()
        .unwrap_or(0)
        .max(states.len() - 1);
    if u16::try_from(max_id).is_ok() {
        run::<u16>(states, frames, scale, tile, score)
    } else if u32::try_from(max_id).is_ok() {
        run::<u32>(states, frames, scale, tile, score)
    } else {
        run::<usize>(states, frames, scale, tile, score)
    }
}

fn run<T: Copy + TryFrom<usize> + TryInto<usize>>(
    states: &[State],
    frames: usize,
    scale: f64,
    tile: usize,
    mut score: impl FnMut(usize, &mut [Vec<f32>]) -> PyResult<()>,
) -> PyResult<Alignment> {
    let mut scratch = Scratch::default();
    let mut active = vec![Token::ABSENT; states.len()];
    let mut next = active.clone();
    let mut ids = vec![0];
    let mut next_ids = Vec::new();
    let mut hash_size = 1000;
    active[0].cost = 0.0;
    epsilon_closure(
        states,
        &mut active,
        &mut ids,
        f64::INFINITY,
        hash_size,
        None,
        &mut scratch,
    )
    .map_err(PyValueError::new_err)?;
    let no_path = || PyValueError::new_err("no final path for this utterance within the beam");
    let mut trace = Vec::with_capacity(frames);
    let mut rows = vec![Vec::new(); tile.min(frames)];
    for start in (0..frames).step_by(tile) {
        let batch = &mut rows[..tile.min(frames - start)];
        score(start, batch)?;
        for frame in batch {
            hash_size = hash_size.max(2 * ids.len());
            next.fill(Token::ABSENT);
            next_ids.clear();
            for (parent, &s) in ids.iter().enumerate() {
                let base = active[s].cost;
                for arc in &states[s].emitting {
                    let cost = base + arc.cost - scale * f64::from(frame[arc.pdf]);
                    let dest = &mut next[arc.dest];
                    if cost < dest.cost {
                        if !dest.cost.is_finite() {
                            next_ids.push(arc.dest);
                        }
                        *dest = Token {
                            cost,
                            back: parent,
                            transition: arc.transition,
                            ..Token::ABSENT
                        };
                    }
                }
            }
            if next_ids.is_empty() {
                return Err(no_path());
            }
            epsilon_closure(
                states,
                &mut next,
                &mut next_ids,
                f64::INFINITY,
                hash_size,
                None,
                &mut scratch,
            )
            .map_err(PyValueError::new_err)?;
            // Both indices are bounded by max_id in align_tiles. Keeping
            // separate rows avoids reallocating the entire history as it grows.
            let mut row = Vec::new();
            row.try_reserve_exact(next_ids.len()).map_err(|_| {
                pyo3::exceptions::PyMemoryError::new_err("cannot allocate traceback row")
            })?;
            for &s in &next_ids {
                let token = next[s];
                row.push((
                    T::try_from(token.back).ok().expect("bounded parent"),
                    T::try_from(token.transition)
                        .ok()
                        .expect("bounded transition"),
                ));
            }
            trace.push(row);
            std::mem::swap(&mut active, &mut next);
            std::mem::swap(&mut ids, &mut next_ids);
        }
    }
    let (cost, mut node) = ids
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| {
            let cost = active[s].cost + states[s].final_cost?;
            cost.is_finite().then_some((cost, i))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .ok_or_else(no_path)?;
    let mut path = Vec::with_capacity(frames);
    for row in trace.iter().rev() {
        let (parent, transition) = row[node];
        path.push(transition.try_into().ok().expect("stored usize"));
        node = parent.try_into().ok().expect("stored usize");
    }
    path.reverse();
    Ok((path, -cost))
}
