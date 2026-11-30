//! Kaldi's local epsilon removal. Combining labels across adjacent arcs is
//! possible when at least one label is epsilon on each side of the transducer.
use crate::fst_tools::{load_vector, save_vector};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use rustfst::prelude::*;

fn invalid(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

type Arc = Tr<TropicalWeight>;
const DEAD: StateId = StateId::MAX;

struct State {
    arcs: Vec<Arc>,
    final_cost: f32,
    incoming: usize, // includes the initial-state marker
    outgoing: usize, // includes a finite final weight
}

fn plus(a: f32, b: f32, log: bool) -> f32 {
    if !log || a == f32::INFINITY || b == f32::INFINITY {
        return a.min(b);
    }
    a.min(b) - (-(a - b).abs()).exp().ln_1p()
}

fn join(a: &Arc, b: &Arc) -> Option<Arc> {
    if (a.ilabel != 0 && b.ilabel != 0) || (a.olabel != 0 && b.olabel != 0) {
        return None;
    }
    Some(Arc::new(
        a.ilabel.max(b.ilabel),
        a.olabel.max(b.olabel),
        *a.weight.value() + *b.weight.value(),
        b.nextstate,
    ))
}

struct EpsilonRemoval {
    states: Vec<State>,
    log: bool,
    log_mass: bool,
}

impl EpsilonRemoval {
    fn delete(&mut self, s: usize, pos: usize) {
        let dest = self.states[s].arcs[pos].nextstate as usize;
        self.states[dest].incoming -= 1;
        self.states[s].outgoing -= 1;
        self.states[s].arcs[pos].nextstate = DEAD;
    }

    fn add(&mut self, s: usize, arc: Arc) {
        self.states[arc.nextstate as usize].incoming += 1;
        self.states[s].outgoing += 1;
        self.states[s].arcs.push(arc);
    }

    fn add_final(&mut self, s: usize, cost: f32) {
        let state = &mut self.states[s];
        if state.final_cost == f32::INFINITY {
            state.outgoing += 1;
        }
        state.final_cost = plus(state.final_cost, cost, self.log);
    }

    fn clear_final(&mut self, s: usize) {
        self.states[s].final_cost = f32::INFINITY;
        self.states[s].outgoing -= 1;
    }

    fn single_exit(&mut self, s: usize, pos: usize, first: &Arc) {
        let dest = first.nextstate as usize;
        let unique = self.states[dest].incoming == 1;
        let final_cost = self.states[dest].final_cost;
        if final_cost != f32::INFINITY {
            if first.ilabel != 0 || first.olabel != 0 {
                return;
            }
            self.add_final(s, first.weight.value() + final_cost);
            if unique {
                self.clear_final(dest);
            }
        } else {
            let Some((j, arc)) = self.states[dest]
                .arcs
                .iter()
                .enumerate()
                .find(|(_, a)| a.nextstate != DEAD)
            else {
                return;
            };
            let Some(combined) = join(first, arc) else {
                return;
            };
            if unique {
                self.delete(dest, j);
            }
            self.add(s, combined);
        }
        self.delete(s, pos);
    }

    fn single_entry(&mut self, s: usize, pos: usize, first: &Arc) {
        let dest = first.nextstate as usize;
        let (mut removed, mut kept) = (f32::INFINITY, f32::INFINITY);
        let mut combined = Vec::new();
        for j in 0..self.states[dest].arcs.len() {
            let arc = &self.states[dest].arcs[j];
            if arc.nextstate == DEAD {
                continue;
            }
            if let Some(next) = join(first, arc) {
                removed = plus(removed, *arc.weight.value(), self.log_mass);
                self.delete(dest, j);
                combined.push(next);
            } else {
                kept = plus(kept, *arc.weight.value(), self.log_mass);
            }
        }
        let fin = self.states[dest].final_cost;
        if fin != f32::INFINITY {
            if first.ilabel == 0 && first.olabel == 0 {
                removed = plus(removed, fin, self.log_mass);
                self.add_final(s, first.weight.value() + fin);
                self.clear_final(dest);
            } else {
                kept = plus(kept, fin, self.log_mass);
            }
        }
        if removed != f32::INFINITY {
            if kept == f32::INFINITY {
                self.delete(s, pos);
            } else {
                let shift = kept - plus(removed, kept, self.log_mass);
                self.states[s].arcs[pos].weight = TropicalWeight::new(first.weight.value() + shift);
                for arc in &mut self.states[dest].arcs {
                    if arc.nextstate != DEAD {
                        arc.weight = TropicalWeight::new(arc.weight.value() - shift);
                    }
                }
                self.states[dest].final_cost -= shift;
            }
        }
        for arc in combined {
            self.add(s, arc);
        }
    }

    fn run(&mut self) {
        for s in 0..self.states.len() {
            // Newly appended arcs may admit further reductions.
            let mut pos = 0;
            while pos < self.states[s].arcs.len() {
                let first = self.states[s].arcs[pos].clone();
                let dest = first.nextstate as usize;
                if first.nextstate != DEAD && dest != s {
                    let next = &self.states[dest];
                    if next.incoming == 1 && next.outgoing > 1 {
                        self.single_entry(s, pos, &first);
                    } else if next.outgoing == 1 {
                        self.single_exit(s, pos, &first);
                    }
                }
                pos += 1;
            }
        }
    }
}

#[pyfunction]
pub(crate) fn fst_rm_eps_local<'py>(
    py: Python<'py>,
    data: &[u8],
    log: bool,
    log_mass: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    if log && !log_mass {
        return Err(PyValueError::new_err(
            "log equivalence requires log stochasticity",
        ));
    }
    let bytes = py.detach(|| {
        let (mut fst, symbols) = load_vector(data)?;
        let Some(start) = fst.start() else {
            return save_vector(&fst, symbols);
        };
        let mut states = Vec::with_capacity(fst.num_states());
        for s in 0..fst.num_states() as StateId {
            let final_cost = fst
                .final_weight(s)
                .map_err(invalid)?
                .map_or(f32::INFINITY, |w| *w.value());
            let arcs = fst.pop_trs(s).map_err(invalid)?;
            states.push(State {
                incoming: usize::from(s == start),
                outgoing: arcs.len() + usize::from(final_cost != f32::INFINITY),
                final_cost,
                arcs,
            });
        }
        for s in 0..states.len() {
            for i in 0..states[s].arcs.len() {
                let t = states[s].arcs[i].nextstate as usize;
                states
                    .get_mut(t)
                    .ok_or_else(|| PyValueError::new_err("invalid destination state"))?
                    .incoming += 1;
            }
        }
        let mut graph = EpsilonRemoval {
            states,
            log,
            log_mass,
        };
        graph.run();
        for (i, state) in graph.states.into_iter().enumerate() {
            let s = i as StateId;
            if state.final_cost == f32::INFINITY {
                fst.delete_final_weight(s).map_err(invalid)?;
            } else {
                fst.set_final(s, state.final_cost).map_err(invalid)?;
            }
            for arc in state.arcs {
                if arc.nextstate != DEAD {
                    fst.add_tr(s, arc).map_err(invalid)?;
                }
            }
        }
        connect(&mut fst).map_err(invalid)?;
        save_vector(&fst, symbols)
    })?;
    Ok(PyBytes::new(py, &bytes))
}
