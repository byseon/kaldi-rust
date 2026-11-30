//! OpenFst's tuple encoding and cyclic acceptor minimization. OpenFst merges
//! into the first member of each Hopcroft partition. The libc++ predecessor
//! queue order and front-inserted lists preserve that representative and its
//! resulting state number when equivalent suffixes have identical costs.
//!
//! Adapted in Rust from OpenFst's encode and minimize algorithms.
//! Copyright 2005-2024 Google LLC. See licenses/OpenFst-COPYING.txt (Apache-2.0).
use pyo3::{exceptions::PyValueError, PyResult};
use rustfst::prelude::*;
use std::collections::HashMap;

type Fst = VectorFst<TropicalWeight>;
const NONE: StateId = StateId::MAX;

fn invalid(err: impl ToString) -> pyo3::PyErr {
    PyValueError::new_err(err.to_string())
}

pub(super) type Tuple = (Label, Label, TropicalWeight);

// OpenFst encodes a final weight as (-1, -1, w), keeping it distinct
// from a real epsilon (0, 0, w) even if the two weights quantize equally.
pub(super) fn encode(fst: &mut Fst) -> PyResult<Vec<Tuple>> {
    let mut tuples = Vec::new();
    if fst.start().is_none() {
        return Ok(tuples);
    }
    let mut index = HashMap::new();
    let mut intern = |tuple: Tuple| {
        // TropicalWeight's Eq is approximate. OpenFst's tuple equality uses
        // exact float equality, including +0 == -0.
        let value = *tuple.2.value();
        let bits = if value == 0.0 { 0 } else { value.to_bits() };
        *index.entry((tuple.0, tuple.1, bits)).or_insert_with(|| {
            tuples.push(tuple);
            tuples.len() as Label
        })
    };
    let superfinal = fst.add_state();
    fst.set_final(superfinal, TropicalWeight::one())
        .map_err(invalid)?;
    for s in 0..superfinal {
        for arc in fst.pop_trs(s).map_err(invalid)? {
            let label = intern((arc.ilabel, arc.olabel, arc.weight));
            fst.add_tr(s, Tr::new(label, label, 0., arc.nextstate))
                .map_err(invalid)?;
        }
        if let Some(weight) = fst.final_weight(s).map_err(invalid)? {
            let label = intern((Label::MAX, Label::MAX, weight));
            fst.add_tr(s, Tr::new(label, label, 0., superfinal))
                .map_err(invalid)?;
            fst.delete_final_weight(s).map_err(invalid)?;
        }
    }
    Ok(tuples)
}

pub(super) fn decode(fst: &mut Fst, tuples: &[Tuple]) -> PyResult<()> {
    for s in fst.states_range() {
        for arc in fst.pop_trs(s).map_err(invalid)? {
            let (i, o, w) = &tuples[arc.ilabel as usize - 1];
            let (i, o) = if *i == Label::MAX { (0, 0) } else { (*i, *o) };
            fst.add_tr(s, Tr::new(i, o, *w, arc.nextstate))
                .map_err(invalid)?;
        }
    }
    rustfst::algorithms::rm_final_epsilon(fst).map_err(invalid)
}

#[derive(Clone, Copy)]
struct Incoming {
    label: Label,
    from: StateId,
}

#[derive(Clone, Copy)]
struct Cursor {
    state: StateId,
    offset: usize,
    label: Label,
}

// A min-heap of iterators, ordered only by their current input label. Equal
// labels stay in place on push. Pop moves the hole to a leaf, preferring the
// left child on ties, before sifting the former last element back up.
#[derive(Default)]
struct ArcQueue(Vec<Cursor>);

impl ArcQueue {
    fn sift_up(&mut self, mut hole: usize, cursor: Cursor) {
        while hole > 0 {
            let parent = (hole - 1) / 2;
            if self.0[parent].label <= cursor.label {
                break;
            }
            self.0[hole] = self.0[parent];
            hole = parent;
        }
        self.0[hole] = cursor;
    }

    fn push(&mut self, cursor: Cursor) {
        let hole = self.0.len();
        self.0.push(cursor);
        self.sift_up(hole, cursor);
    }

    fn pop(&mut self) -> Option<Cursor> {
        let root = self.0.first().copied()?;
        let len = self.0.len();
        let mut hole = 0;
        while 2 * hole + 1 < len {
            let left = 2 * hole + 1;
            let child = if left + 1 < len && self.0[left + 1].label < self.0[left].label {
                left + 1
            } else {
                left
            };
            self.0[hole] = self.0[child];
            hole = child;
        }
        let last = self.0.pop().unwrap();
        if hole < self.0.len() {
            self.sift_up(hole, last);
        }
        Some(root)
    }
}

struct Member {
    class: StateId,
    prev: StateId,
    next: StateId,
    generation: usize,
}
struct Class {
    head: StateId,
    count: usize,
    marked: StateId,
    marked_count: usize,
}

impl Class {
    fn new(head: StateId, count: usize) -> Self {
        Self {
            head,
            count,
            marked: NONE,
            marked_count: 0,
        }
    }
}

struct Partition {
    members: Vec<Member>,
    classes: Vec<Class>,
    visited: Vec<StateId>,
    generation: usize,
}

impl Partition {
    fn new(fst: &Fst) -> PyResult<Self> {
        let mut members: Vec<Member> = Vec::with_capacity(fst.num_states());
        let mut classes: Vec<Class> = Vec::new();
        let mut initial = HashMap::new();
        for state in fst.states_iter() {
            let mut previous = NONE;
            let mut hash = 433024223_u64;
            for arc in fst.get_trs(state).map_err(invalid)?.trs() {
                if arc.ilabel != previous {
                    hash = hash.wrapping_mul(7603).wrapping_add(u64::from(arc.ilabel));
                    previous = arc.ilabel;
                }
            }
            let id = *initial
                .entry((hash, fst.is_final(state).map_err(invalid)?))
                .or_insert_with(|| {
                    classes.push(Class::new(NONE, 0));
                    (classes.len() - 1) as StateId
                });
            let class = &mut classes[id as usize];
            if class.head != NONE {
                members[class.head as usize].prev = state;
            }
            members.push(Member {
                class: id,
                prev: NONE,
                next: class.head,
                generation: 0,
            });
            class.head = state;
            class.count += 1;
        }
        Ok(Self {
            members,
            classes,
            visited: Vec::new(),
            generation: 1,
        })
    }

    fn mark(&mut self, state: StateId) {
        let m = &self.members[state as usize];
        let id = m.class;
        let class = &mut self.classes[id as usize];
        if class.count == 1 || m.generation == self.generation {
            return;
        }
        let (prev, next) = (m.prev, m.next);
        if prev == NONE {
            class.head = next;
        } else {
            self.members[prev as usize].next = next;
        }
        if next != NONE {
            self.members[next as usize].prev = prev;
        }
        if class.marked == NONE {
            self.visited.push(id);
        } else {
            self.members[class.marked as usize].prev = state;
        }
        let m = &mut self.members[state as usize];
        m.prev = NONE;
        m.next = class.marked;
        m.generation = self.generation;
        class.marked = state;
        class.marked_count += 1;
    }

    fn split(&mut self, work: &mut Vec<StateId>) {
        for id in self.visited.drain(..) {
            let c = &mut self.classes[id as usize];
            let marked_count = std::mem::take(&mut c.marked_count);
            let marked = std::mem::replace(&mut c.marked, NONE);
            let unmarked_count = c.count - marked_count;
            if unmarked_count == 0 {
                c.head = marked;
                continue;
            }
            let (new_head, new_count) = if unmarked_count < marked_count {
                let old_head = std::mem::replace(&mut c.head, marked);
                c.count = marked_count;
                (old_head, unmarked_count)
            } else {
                c.count = unmarked_count;
                (marked, marked_count)
            };
            let new_id = self.classes.len() as StateId;
            self.classes.push(Class::new(new_head, new_count));
            work.push(new_id);
            let mut item = new_head;
            while item != NONE {
                let m = &mut self.members[item as usize];
                m.class = new_id;
                item = m.next;
            }
        }
        self.generation += 1;
    }
}

pub(super) fn cyclic_minimize(fst: &mut Fst) -> PyResult<()> {
    let Some(start) = fst.start() else {
        return Ok(());
    };
    let mut incoming = vec![Vec::new(); fst.num_states()];
    for state in fst.states_iter() {
        for arc in fst.get_trs(state).map_err(invalid)?.trs() {
            incoming[arc.nextstate as usize].push(Incoming {
                label: arc.ilabel,
                from: state,
            });
        }
    }
    for arcs in &mut incoming {
        arcs.sort_by_key(|a| a.label);
    }
    let mut part = Partition::new(fst)?;
    let mut work: Vec<_> = (0..part.classes.len() as StateId).collect();
    let mut queue = ArcQueue::default();
    while let Some(id) = work.pop() {
        let mut state = part.classes[id as usize].head;
        while state != NONE {
            if let Some(arc) = incoming[state as usize].first() {
                queue.push(Cursor {
                    state,
                    offset: 0,
                    label: arc.label,
                });
            }
            state = part.members[state as usize].next;
        }
        let mut label = NONE;
        while let Some(mut cursor) = queue.pop() {
            if cursor.label != label {
                part.split(&mut work);
            }
            let arcs = &incoming[cursor.state as usize];
            part.mark(arcs[cursor.offset].from);
            label = cursor.label;
            cursor.offset += 1;
            if let Some(next) = arcs.get(cursor.offset) {
                cursor.label = next.label;
                queue.push(cursor);
            }
        }
        part.split(&mut work);
    }
    drop(incoming);
    let mut minimized = Fst::new();
    let mut mapped = vec![NONE; part.classes.len()];
    for state in fst.states_iter() {
        let id = part.members[state as usize].class as usize;
        if state == part.classes[id].head {
            mapped[id] = minimized.add_state();
        }
    }
    minimized
        .set_start(mapped[part.members[start as usize].class as usize])
        .map_err(invalid)?;
    for (id, class) in part.classes.iter().enumerate() {
        let out = mapped[id];
        if let Some(weight) = fst.final_weight(class.head).map_err(invalid)? {
            minimized.set_final(out, weight).map_err(invalid)?;
        }
        let mut item = class.head;
        while item != NONE {
            for mut arc in fst.pop_trs(item).map_err(invalid)? {
                arc.nextstate = mapped[part.members[arc.nextstate as usize].class as usize];
                minimized.add_tr(out, arc).map_err(invalid)?;
            }
            item = part.members[item as usize].next;
        }
    }
    tr_unique(&mut minimized);
    *fst = minimized;
    Ok(())
}
