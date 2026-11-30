//! Initialize a context-independent Gaussian HMM and its ContextDependency.
//! Mirrors Kaldi gmm-init-mono and the shared-phone GetStubMap construction.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::{BTreeMap, BTreeSet};
use std::str::{FromStr, SplitWhitespace};

fn invalid(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

pub(crate) struct State {
    pub(crate) forward: i32,
    pub(crate) self_loop: i32,
    pub(crate) arcs: Vec<(i32, f32)>,
}

struct Entry {
    states: Vec<State>,
    n_pdf_classes: i32,
}

pub(crate) struct Topology {
    entries: Vec<Entry>,
    phones: BTreeMap<i32, usize>,
    hmm: bool,
}

struct Tokens<'a>(std::iter::Peekable<SplitWhitespace<'a>>);

impl Tokens<'_> {
    fn expect(&mut self, tag: &str) -> PyResult<()> {
        if self.0.next() != Some(tag) {
            return Err(invalid(format!("expected {tag} in topology")));
        }
        Ok(())
    }
    fn number<T: FromStr>(&mut self) -> PyResult<T> {
        self.0
            .next()
            .and_then(|word| word.parse().ok())
            .ok_or_else(|| invalid("invalid topology number"))
    }
}

impl Topology {
    pub(crate) fn classes_per_phone(&self) -> BTreeMap<i32, i32> {
        self.phones
            .iter()
            .map(|(&phone, &entry)| (phone, self.entries[entry].n_pdf_classes))
            .collect()
    }

    pub(crate) fn read(text: &str) -> PyResult<Self> {
        let mut t = Tokens(text.split_whitespace().peekable());
        let mut entries = Vec::new();
        let mut phones = BTreeMap::new();
        let mut hmm = true;
        t.expect("<Topology>")?;
        while t.0.peek() == Some(&"<TopologyEntry>") {
            t.0.next();
            t.expect("<ForPhones>")?;
            let mut nphones = 0;
            while t.0.peek() != Some(&"</ForPhones>") {
                let p = t.number::<i32>()?;
                if p <= 0 || phones.insert(p, entries.len()).is_some() {
                    return Err(invalid("invalid or duplicate phone ID"));
                }
                nphones += 1;
            }
            t.expect("</ForPhones>")?;
            let mut states = Vec::new();
            let mut classes = BTreeSet::new();
            while t.0.peek() == Some(&"<State>") {
                t.0.next();
                if t.number::<usize>()? != states.len() {
                    return Err(invalid("expected consecutive state IDs"));
                }
                let (forward, self_loop) = match t.0.peek().copied() {
                    Some("<PdfClass>") => {
                        t.0.next();
                        let pdf = t.number()?;
                        (pdf, pdf)
                    }
                    Some("<ForwardPdfClass>") => {
                        t.0.next();
                        let forward = t.number()?;
                        t.expect("<SelfLoopPdfClass>")?;
                        (forward, t.number()?)
                    }
                    _ => (-1, -1),
                };
                if forward < -1 || self_loop < -1 || (forward == -1) != (self_loop == -1) {
                    return Err(invalid("invalid pdf class"));
                }
                if forward >= 0 {
                    classes.insert(forward);
                    classes.insert(self_loop);
                }
                hmm &= forward == self_loop;
                let mut arcs = Vec::new();
                let mut seen = BTreeSet::new();
                while t.0.peek() == Some(&"<Transition>") {
                    t.0.next();
                    let dest: i32 = t.number()?;
                    let prob: f32 = t.number()?;
                    if dest < 0 || !prob.is_finite() || prob <= 0.0 || !seen.insert(dest) {
                        return Err(invalid("invalid topology arc or probability"));
                    }
                    arcs.push((dest, prob));
                }
                t.expect("</State>")?;
                states.push(State {
                    forward,
                    self_loop,
                    arcs,
                });
            }
            t.expect("</TopologyEntry>")?;
            if nphones == 0
                || states.len() < 2
                || classes.is_empty()
                || classes.iter().copied().ne(0..classes.len() as i32)
            {
                return Err(invalid(
                    "empty topology entry or nonconsecutive pdf classes",
                ));
            }
            for (i, state) in states.iter().enumerate() {
                let final_state = i + 1 == states.len();
                if state.arcs.is_empty() != final_state
                    || (final_state && state.forward >= 0)
                    || state
                        .arcs
                        .iter()
                        .any(|(dest, _)| *dest as usize >= states.len())
                {
                    return Err(invalid("invalid topology state or destination"));
                }
            }
            entries.push(Entry {
                states,
                n_pdf_classes: classes.len() as i32,
            });
        }
        t.expect("</Topology>")?;
        if t.0.next().is_some() || entries.is_empty() {
            return Err(invalid("invalid or empty topology"));
        }
        Ok(Self {
            entries,
            phones,
            hmm,
        })
    }

    pub(crate) fn states(&self, phone: i32) -> &[State] {
        &self.entries[self.phones[&phone]].states
    }

    pub(crate) fn write_transitions(
        &self,
        model: &mut Output,
        topology: &str,
        tuples: &[(i32, i32, i32, i32)],
    ) -> PyResult<()> {
        model.token("<TransitionModel>");
        self.write(model, topology)?;
        let mut logprobs = vec![0.0];
        model.token(if self.hmm { "<Triples>" } else { "<Tuples>" });
        model.int(tuples.len() as i32);
        for &(phone, state, pdf, loop_pdf) in tuples {
            logprobs.extend(
                self.states(phone)[state as usize]
                    .arcs
                    .iter()
                    .map(|(_, p)| p.ln()),
            );
            model.int(phone);
            model.int(state);
            model.int(pdf);
            if !self.hmm {
                model.int(loop_pdf);
            }
        }
        model.token(if self.hmm { "</Triples>" } else { "</Tuples>" });
        model.token("<LogProbs>");
        model.dense(&logprobs, false);
        model.token("</LogProbs>");
        model.token("</TransitionModel>");
        Ok(())
    }

    pub(crate) fn write(&self, out: &mut Output, original_text: &str) -> PyResult<()> {
        if !out.binary {
            out.token(original_text.trim());
            return Ok(());
        }
        out.token("<Topology>");
        let ids: Vec<_> = self.phones.keys().copied().collect();
        out.integer_vector(&ids);
        // The on-disk phone-to-entry array is indexed by raw phone ID.
        let highest = *ids.last().unwrap() as usize;
        let mut index = Vec::new();
        index.try_reserve_exact(highest + 1).map_err(invalid)?;
        index.resize(highest + 1, -1);
        for (&phone, &entry) in &self.phones {
            index[phone as usize] = entry as i32;
        }
        out.integer_vector(&index);
        if !self.hmm {
            out.int(-1);
        }
        out.int(self.entries.len() as i32);
        for entry in &self.entries {
            out.int(entry.states.len() as i32);
            for state in &entry.states {
                out.int(state.forward);
                if !self.hmm {
                    out.int(state.self_loop);
                }
                out.int(state.arcs.len() as i32);
                for &(dest, prob) in &state.arcs {
                    out.int(dest);
                    out.float(prob);
                }
            }
        }
        out.token("</Topology>");
        Ok(())
    }
}

pub(crate) struct Output {
    pub(crate) bytes: Vec<u8>,
    binary: bool,
}

impl Output {
    pub(crate) fn new(binary: bool) -> Self {
        Self {
            bytes: if binary { b"\0B".to_vec() } else { Vec::new() },
            binary,
        }
    }
    pub(crate) fn token(&mut self, tag: &str) {
        self.bytes.extend_from_slice(tag.as_bytes());
        self.bytes.push(b' ');
    }
    pub(crate) fn int(&mut self, n: i32) {
        if self.binary {
            self.bytes.push(4);
            self.bytes.extend(n.to_le_bytes());
        } else {
            self.token(&n.to_string());
        }
    }
    pub(crate) fn uint(&mut self, n: u32) {
        if self.binary {
            self.bytes.push(252);
            self.bytes.extend(n.to_le_bytes());
        } else {
            self.token(&n.to_string());
        }
    }
    fn float(&mut self, f: f32) {
        if self.binary {
            self.bytes.push(4);
            self.bytes.extend(f.to_le_bytes());
        } else {
            self.token(&f.to_string());
        }
    }
    pub(crate) fn integer_vector(&mut self, values: &[i32]) {
        if self.binary {
            self.int(values.len() as i32);
            for v in values {
                self.bytes.extend(v.to_le_bytes());
            }
        } else {
            self.token("[");
            for v in values {
                self.int(*v);
            }
            self.token("]");
        }
    }
    pub(crate) fn dense(&mut self, row: &[f32], matrix: bool) {
        if self.binary {
            self.token(if matrix { "FM" } else { "FV" });
            if matrix {
                self.int(1);
            }
            self.int(row.len() as i32);
            for &v in row {
                self.bytes.extend(v.to_le_bytes());
            }
        } else {
            self.token("[");
            for &v in row {
                self.float(v);
            }
            self.token("]");
            self.bytes.push(b'\n');
        }
    }
}

struct Group {
    phones: Vec<i32>,
    first_pdf: i32,
    n_pdf_classes: i32,
}

fn groups(
    topo: &Topology,
    shared: Option<&str>,
) -> PyResult<(Vec<Group>, BTreeMap<i32, i32>, i32)> {
    let sets: Vec<Vec<i32>> = if let Some(text) = shared {
        text.lines()
            .map(|l| {
                l.split_whitespace()
                    .map(|w| w.parse::<i32>().map_err(invalid))
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?
    } else {
        topo.phones.keys().map(|&p| vec![p]).collect()
    };
    let mut groups = Vec::new();
    let mut bases = BTreeMap::new();
    let mut next_pdf = 0i32;
    for mut phones in sets {
        phones.sort_unstable();
        if phones.is_empty() {
            return Err(invalid("empty shared-phone set"));
        }
        let mut n = 0;
        for &phone in &phones {
            let entry = topo
                .phones
                .get(&phone)
                .ok_or_else(|| invalid("unknown phone in shared-phone set"))?;
            if bases.insert(phone, next_pdf).is_some() {
                return Err(invalid("phone appears twice in shared-phone sets"));
            }
            n = n.max(topo.entries[*entry].n_pdf_classes);
        }
        groups.push(Group {
            phones,
            first_pdf: next_pdf,
            n_pdf_classes: n,
        });
        next_pdf = next_pdf
            .checked_add(n)
            .ok_or_else(|| invalid("too many pdfs"))?;
    }
    if bases.len() != topo.phones.len() {
        return Err(invalid("shared-phone sets must cover all phones"));
    }
    Ok((groups, bases, next_pdf))
}

fn write_tree(out: &mut Output, groups: &[Group]) {
    if let [group] = groups {
        out.token("TE");
        out.int(-1);
        out.uint(group.n_pdf_classes as u32);
        out.token("(");
        for id in group.first_pdf..group.first_pdf + group.n_pdf_classes {
            out.token("CE");
            out.int(id);
        }
        out.token(")");
    } else if groups.iter().all(|g| g.phones.len() == 1) {
        let sorted: BTreeMap<i32, &Group> = groups.iter().map(|g| (g.phones[0], g)).collect();
        let last = *sorted.keys().next_back().unwrap();
        out.token("TE");
        out.int(0);
        out.uint(last as u32 + 1);
        out.token("(");
        for i in 0..=last {
            if let Some(group) = sorted.get(&i) {
                write_tree(out, std::slice::from_ref(*group));
            } else {
                out.token("NULL");
            }
        }
        out.token(")");
    } else {
        let (yes, no) = groups.split_at(groups.len() / 2);
        let mut members: Vec<_> = yes.iter().flat_map(|g| &g.phones).copied().collect();
        members.sort_unstable();
        out.token("SE");
        out.int(0);
        out.integer_vector(&members);
        out.token("{");
        write_tree(out, yes);
        write_tree(out, no);
        out.token("}");
    }
}

fn initial_gaussian(
    dim: usize,
    features: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<f32>, Vec<f32>)> {
    let Some(matrices) = features else {
        return Ok((vec![1.0; dim], vec![1.0; dim]));
    };
    let mut sums = vec![0.0; dim];
    let mut squares = vec![0.0; dim];
    let mut count = 0;
    for utterance in matrices.try_iter()? {
        let matrix: Vec<Vec<f64>> = utterance?.extract()?;
        for row in matrix {
            if row.len() != dim {
                return Err(invalid("feature dimension differs from model dimension"));
            }
            for (i, x) in row.into_iter().enumerate() {
                sums[i] += x;
                squares[i] += x * x;
            }
            count += 1usize;
        }
    }
    if count == 0 {
        return Err(invalid("no training frames"));
    }
    let scale = 1.0 / (count as f64);
    let mut means = Vec::with_capacity(dim);
    let mut inverse = Vec::with_capacity(dim);
    for (&sum, &sq) in sums.iter().zip(&squares) {
        let m = sum * scale;
        let var = sq * scale - m * m;
        let inv = (1.0 / var) as f32;
        if !inv.is_finite() || inv <= 0.0 || !(m as f32).is_finite() {
            return Err(invalid("invalid training feature variance"));
        }
        inverse.push(inv);
        means.push(m as f32 * inv);
    }
    Ok((means, inverse))
}

type ModelBytes = (Py<PyBytes>, Py<PyBytes>);

#[pyfunction]
#[pyo3(signature=(topology, dimension, *, shared=None, features=None, binary=true))]
fn initialize_mono(
    py: Python<'_>,
    topology: &str,
    dimension: usize,
    shared: Option<&str>,
    features: Option<&Bound<'_, PyAny>>,
    binary: bool,
) -> PyResult<ModelBytes> {
    if !(1..10000).contains(&dimension) {
        return Err(invalid("dimension must be between 1 and 9999"));
    }
    let topo = Topology::read(topology)?;
    let (groups, bases, num_pdfs) = groups(&topo, shared)?;
    let (means_invvars, inverse) = initial_gaussian(dimension, features)?;
    let mut tree = Output::new(binary);
    tree.token("ContextDependency");
    tree.int(1);
    tree.int(0);
    tree.token("ToPdf");
    write_tree(&mut tree, &groups);
    tree.token("EndContextDependency");
    let mut model = Output::new(binary);
    let mut tuples = Vec::new();
    for (&phone, &entry) in &topo.phones {
        for (i, state) in topo.entries[entry].states.iter().enumerate() {
            if state.forward >= 0 {
                tuples.push((
                    phone,
                    i as i32,
                    bases[&phone] + state.forward,
                    bases[&phone] + state.self_loop,
                ));
            }
        }
    }
    topo.write_transitions(&mut model, topology, &tuples)?;
    model.token("<DIMENSION>");
    model.int(dimension as i32);
    model.token("<NUMPDFS>");
    model.int(num_pdfs);
    for _ in 0..num_pdfs {
        write_gaussian(&mut model, &means_invvars, &inverse);
    }
    Ok((
        PyBytes::new(py, &model.bytes).unbind(),
        PyBytes::new(py, &tree.bytes).unbind(),
    ))
}

pub(crate) fn write_gaussian(model: &mut Output, means_invvars: &[f32], inverse: &[f32]) {
    let mut gc = (-0.5 * std::f64::consts::TAU.ln() * inverse.len() as f64) as f32;
    for (&m, &v) in means_invvars.iter().zip(inverse) {
        gc = (f64::from(gc)
            + (0.5 * f64::from(v.ln()) - 0.5 * f64::from(m) * f64::from(m) / f64::from(v)))
            as f32;
    }
    model.token("<DiagGMM>");
    model.token("<GCONSTS>");
    model.dense(&[gc], false);
    model.token("<WEIGHTS>");
    model.dense(&[1.0], false);
    model.token("<MEANS_INVVARS>");
    model.dense(means_invvars, true);
    model.token("<INV_VARS>");
    model.dense(inverse, true);
    model.token("</DiagGMM>");
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(initialize_mono, module)?)
}
