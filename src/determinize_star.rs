//! Kaldi's weighted subsequential determinization with input-epsilon closure.
//! See upstream fstext/determinize-star-inl.h (Apache-2.0).
//!
//! Rust adaptation of the Kaldi C++ implementation.
//! Copyright 2009-2011 Microsoft Corporation, Jan Silovsky. Copyright 2015 Hainan Xu.
//! The upstream notices and Apache License 2.0 are in licenses/Kaldi-COPYING.txt.
mod buckets;
use crate::fst_tools::{load_vector, log_plus, save_vector};
use buckets::Buckets;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use rustfst::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

type Fst = VectorFst<TropicalWeight>;
const ABSENT: StateId = StateId::MAX;
const LONG: Label = 1 << (Label::BITS - 1);
const MAX_INLINE: Label = (1 << 30) - 1;

fn invalid(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

#[derive(Clone, Copy)]
struct Options {
    log: bool,
    delta: f32,
    limit: i32,
}

impl Options {
    fn plus(self, a: f32, b: f32) -> f32 {
        if self.log {
            log_plus(a, b)
        } else {
            a.min(b)
        }
    }

    fn equal(self, a: f32, b: f32) -> bool {
        a <= b + self.delta && b <= a + self.delta
    }

    fn over_limit(self, count: usize) -> bool {
        self.limit > 0 && count > self.limit as usize
    }
}

// The common empty and singleton output strings need no allocation or lookup.
#[derive(Default)]
struct Strings {
    values: Vec<Rc<[Label]>>,
    ids: HashMap<Rc<[Label]>, Label>,
}

impl Strings {
    fn labels<'a>(&'a self, id: &'a Label) -> &'a [Label] {
        if *id == 0 {
            &[]
        } else if id & LONG == 0 {
            std::slice::from_ref(id)
        } else {
            &self.values[(id ^ LONG) as usize]
        }
    }

    fn intern(&mut self, labels: &[Label]) -> Label {
        match labels {
            [] => 0,
            [label] if *label <= MAX_INLINE => *label,
            _ => {
                if let Some(id) = self.ids.get(labels) {
                    return *id;
                }
                let id = self.values.len() as Label | LONG;
                let value: Rc<[Label]> = Rc::from(labels);
                self.values.push(value.clone());
                self.ids.insert(value, id);
                id
            }
        }
    }

    fn append(&mut self, id: Label, label: Label) -> Label {
        if id == 0 {
            self.intern(&[label])
        } else if label == 0 {
            id
        } else {
            let mut seq = self.labels(&id).to_vec();
            seq.push(label);
            self.intern(&seq)
        }
    }

    fn strip(&mut self, id: Label, prefix_len: usize) -> Label {
        if prefix_len == 0 {
            return id;
        }
        match &self.labels(&id)[prefix_len..] {
            [] => 0,
            [label] if *label <= MAX_INLINE => *label,
            rest => {
                let rest = rest.to_vec();
                self.intern(&rest)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Element {
    state: StateId,
    output: Label,
    weight: f32,
}

struct ClosureEntry {
    elem: Element,
    pending: f32,
    queued: bool,
}

fn same_output(a: Label, b: Label) -> PyResult<()> {
    if a != b {
        Err(invalid(
            "FST was not functional: conflicting output strings",
        ))
    } else {
        Ok(())
    }
}

fn epsilon_closure(
    fst: &Fst,
    subset: &[Element],
    strings: &mut Strings,
    opts: Options,
) -> PyResult<Vec<Element>> {
    // Kaldi expands the initial subset once before the work queue is populated.
    // Contributions below delta are retained in the total but not propagated
    // until more weight arrives. This matters for cyclic log-semiring inputs.
    let mut pending = Vec::new();
    for elem in subset {
        for arc in fst.get_trs(elem.state).map_err(invalid)?.trs() {
            if arc.ilabel == 0 {
                pending.push(Element {
                    state: arc.nextstate,
                    output: strings.append(elem.output, arc.olabel),
                    weight: elem.weight + arc.weight.value(),
                });
            }
        }
    }
    if pending.is_empty() {
        return Ok(subset.to_vec());
    }
    let mut entries: HashMap<StateId, ClosureEntry> = subset
        .iter()
        .map(|elem| {
            (
                elem.state,
                ClosureEntry {
                    elem: Element {
                        weight: f32::INFINITY,
                        ..*elem
                    },
                    pending: elem.weight,
                    queued: false,
                },
            )
        })
        .collect();
    let mut queue = VecDeque::new();
    let mut visits = 0;
    loop {
        for elem in pending.drain(..) {
            let entry = entries.entry(elem.state).or_insert(ClosureEntry {
                elem: Element {
                    weight: f32::INFINITY,
                    ..elem
                },
                pending: f32::INFINITY,
                queued: false,
            });
            same_output(elem.output, entry.elem.output)?;
            entry.pending = opts.plus(entry.pending, elem.weight);
            if !entry.queued
                && !opts.equal(
                    opts.plus(entry.elem.weight, entry.pending),
                    entry.elem.weight,
                )
            {
                entry.queued = true;
                queue.push_back(elem.state);
            }
        }
        let Some(state) = queue.pop_front() else {
            break;
        };
        if opts.over_limit(visits) {
            return Err(invalid("exceeded --max-states in epsilon closure"));
        }
        visits += 1;
        let entry = entries.get_mut(&state).unwrap();
        let contribution = entry.pending;
        entry.elem.weight = opts.plus(entry.elem.weight, contribution);
        entry.pending = f32::INFINITY;
        entry.queued = false;
        for arc in fst.get_trs(state).map_err(invalid)?.trs() {
            if arc.ilabel == 0 {
                pending.push(Element {
                    state: arc.nextstate,
                    output: strings.append(entry.elem.output, arc.olabel),
                    weight: contribution + arc.weight.value(),
                });
            }
        }
    }
    let mut closed: Vec<_> = entries
        .into_values()
        .map(|entry| Element {
            weight: opts.plus(entry.elem.weight, entry.pending),
            ..entry.elem
        })
        .collect();
    closed.sort_unstable_by_key(|elem| elem.state);
    Ok(closed)
}

struct OutputArc {
    input: Label,
    output: Label,
    weight: f32,
    dest: StateId, // ABSENT denotes a final weight and optional residual output.
}

enum Seed {
    Single(StateId),
    Many(Rc<[Element]>),
}

// Kaldi's string repository puts long strings in its low index range,
// reserves max/2 for the empty sequence, and stores singleton labels above it.
fn subset_hash(elems: &[Element]) -> u64 {
    let mut value = 0_u64;
    let mut factor = 1_u64;
    for elem in elems {
        let id = match elem.output {
            0 => (i32::MAX / 2) as u32,
            id if id & LONG == 0 => id + (1 << 30),
            id => id ^ LONG,
        };
        value = value
            .wrapping_mul(factor)
            .wrapping_add(u64::from(elem.state) + 103333 * u64::from(id));
        factor = factor.wrapping_mul(23531);
    }
    value
}

struct Subsets {
    singles: Vec<StateId>,
    saved: Vec<Option<Rc<[Element]>>>,
    buckets: Buckets,
    work: Vec<(StateId, Seed)>,
    arcs: Vec<Vec<OutputArc>>,
}

impl Subsets {
    fn new(count: usize) -> Self {
        Self {
            singles: vec![ABSENT; count],
            saved: Vec::new(),
            buckets: Buckets::new(count),
            work: Vec::new(),
            arcs: Vec::new(),
        }
    }

    fn intern(&mut self, elems: &[Element], opts: Options) -> StateId {
        let next = self.arcs.len() as StateId;
        let hash = subset_hash(elems);
        let seed = if elems.len() == 1 {
            let state = elems[0].state;
            let id = &mut self.singles[state as usize];
            if *id != ABSENT {
                return *id;
            }
            *id = next;
            self.saved.push(None);
            Seed::Single(state)
        } else {
            for id in self.buckets.candidates(hash) {
                let Some(known) = &self.saved[id as usize] else {
                    continue;
                };
                if known.len() == elems.len()
                    && known.iter().zip(elems).all(|(a, b)| {
                        a.state == b.state && a.output == b.output && opts.equal(a.weight, b.weight)
                    })
                {
                    return id;
                }
            }
            let values: Rc<[Element]> = Rc::from(elems);
            self.saved.push(Some(values.clone()));
            Seed::Many(values)
        };
        self.buckets.insert(hash);
        self.arcs.push(Vec::new());
        self.work.push((next, seed));
        next
    }
}

fn transition(
    subset: &[(Label, Element)],
    opts: Options,
    strings: &mut Strings,
    index: &mut Subsets,
) -> PyResult<OutputArc> {
    let input = subset[0].0;
    if let [(_, elem)] = subset {
        let single = Element {
            state: elem.state,
            output: 0,
            weight: 0.,
        };
        return Ok(OutputArc {
            input,
            output: elem.output,
            weight: elem.weight,
            dest: index.intern(std::slice::from_ref(&single), opts),
        });
    }
    let mut merged: Vec<Element> = Vec::with_capacity(subset.len());
    for &(_, elem) in subset {
        if let Some(last) = merged.last_mut().filter(|e| e.state == elem.state) {
            same_output(last.output, elem.output)?;
            last.weight = opts.plus(last.weight, elem.weight);
        } else {
            merged.push(elem);
        }
    }
    let mut common = strings.labels(&merged[0].output);
    let mut total = merged[0].weight;
    for elem in &merged[1..] {
        let length = common
            .iter()
            .zip(strings.labels(&elem.output))
            .take_while(|(a, b)| a == b)
            .count();
        common = &common[..length];
        total = opts.plus(total, elem.weight);
    }
    let length = common.len();
    let output = match common {
        [] => 0,
        [label] if *label <= MAX_INLINE => *label,
        many => {
            let copy = many.to_vec();
            strings.intern(&copy)
        }
    };
    for elem in &mut merged {
        elem.weight -= total;
        elem.output = strings.strip(elem.output, length);
    }
    Ok(OutputArc {
        input,
        output,
        weight: total,
        dest: index.intern(&merged, opts),
    })
}

fn emit(arcs: Vec<Vec<OutputArc>>, strings: &Strings) -> PyResult<Fst> {
    let mut output = Fst::new();
    output.add_states(arcs.len());
    output.set_start(0).map_err(invalid)?;
    for (state, state_arcs) in arcs.into_iter().enumerate() {
        for arc in state_arcs {
            let labels = strings.labels(&arc.output);
            let mut from = state as StateId;
            let mut weight = arc.weight;
            let mut input = arc.input;
            for (i, &label) in labels.iter().enumerate() {
                let last = i + 1 == labels.len() && arc.dest != ABSENT;
                let dest = if last { arc.dest } else { output.add_state() };
                output
                    .add_tr(from, Tr::new(input, label, weight, dest))
                    .map_err(invalid)?;
                from = dest;
                weight = 0.;
                input = 0;
            }
            if arc.dest == ABSENT {
                output.set_final(from, weight).map_err(invalid)?;
            } else if labels.is_empty() {
                output
                    .add_tr(from, Tr::new(input, 0, weight, arc.dest))
                    .map_err(invalid)?;
            }
        }
    }
    Ok(output)
}

fn determinize(fst: Fst, opts: Options) -> PyResult<Fst> {
    let Some(start) = fst.start() else {
        return Ok(Fst::new());
    };
    if start as usize >= fst.num_states() {
        return Err(invalid("invalid start state"));
    }
    for state in fst.states_iter() {
        if fst
            .get_trs(state)
            .map_err(invalid)?
            .trs()
            .iter()
            .any(|arc| {
                arc.nextstate as usize >= fst.num_states()
                    || arc.olabel >= LONG
                    || arc.ilabel >= LONG
                    || arc.weight.value().is_nan()
                    || *arc.weight.value() == f32::NEG_INFINITY
            })
        {
            return Err(invalid("invalid transition state, label or weight"));
        }
    }
    let mut strings = Strings::default();
    let mut index = Subsets::new(fst.num_states());
    index.intern(
        &[Element {
            state: start,
            output: 0,
            weight: 0.,
        }],
        opts,
    );
    while let Some((state, seed)) = index.work.pop() {
        let single;
        let subset = match &seed {
            Seed::Single(s) => {
                single = Element {
                    state: *s,
                    output: 0,
                    weight: 0.,
                };
                std::slice::from_ref(&single)
            }
            Seed::Many(elems) => elems,
        };
        let closed = epsilon_closure(&fst, subset, &mut strings, opts)?;
        let mut final_arc: Option<OutputArc> = None;
        let mut outgoing = Vec::new();
        for elem in closed {
            if let Some(weight) = fst.final_weight(elem.state).map_err(invalid)? {
                let cost = elem.weight + weight.value();
                if let Some(arc) = &mut final_arc {
                    same_output(arc.output, elem.output)?;
                    arc.weight = opts.plus(arc.weight, cost);
                } else {
                    final_arc = Some(OutputArc {
                        input: 0,
                        output: elem.output,
                        weight: cost,
                        dest: ABSENT,
                    });
                }
            }
            for arc in fst.get_trs(elem.state).map_err(invalid)?.trs() {
                if arc.ilabel != 0 && *arc.weight.value() != f32::INFINITY {
                    outgoing.push((
                        arc.ilabel,
                        Element {
                            state: arc.nextstate,
                            output: strings.append(elem.output, arc.olabel),
                            weight: elem.weight + arc.weight.value(),
                        },
                    ));
                }
            }
        }
        let mut arcs = Vec::new();
        arcs.extend(final_arc);
        outgoing.sort_by_key(|(input, e)| (*input, e.state));
        for group in outgoing.chunk_by(|a, b| a.0 == b.0) {
            arcs.push(transition(group, opts, &mut strings, &mut index)?);
        }
        index.arcs[state as usize] = arcs;
        if opts.over_limit(index.arcs.len()) {
            return Err(invalid("determinization exceeded --max-states"));
        }
    }
    drop(fst);
    drop(index.buckets);
    drop(index.saved);
    drop(index.singles);
    emit(index.arcs, &strings)
}

#[pyfunction]
pub(crate) fn fst_determinize_star(
    py: Python<'_>,
    data: &[u8],
    log: bool,
    delta: f32,
    max_states: i32,
) -> PyResult<Py<PyBytes>> {
    if !(delta.is_finite() && delta >= 0.0) {
        return Err(invalid("delta must be finite and nonnegative"));
    }
    let output = py.detach(|| {
        let (input, symbols) = load_vector(data)?;
        let fst = determinize(
            input,
            Options {
                log,
                delta,
                limit: max_states,
            },
        )?;
        save_vector(&fst, symbols)
    })?;
    Ok(PyBytes::new(py, &output).unbind())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fst_determinize_star, module)?)?;
    Ok(())
}
