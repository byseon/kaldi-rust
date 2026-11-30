//! Transition rescoring and composition of two-cost Kaldi lattices with
//! lexicons, ordinary language models, and phi/rho-matched backoff FSTs.
use crate::align_cli::Transition;
use crate::fst_tools::load_vector;
use crate::gmm::BinaryModel;
use crate::lattice::{KaldiLattice, State};
use crate::lattice_eval::{as_compact, as_raw};
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::HashMap;

#[pyclass(frozen, name = "_LatticeTransitions")]
pub(crate) struct LatticeTransitions(Vec<Transition>);

impl LatticeTransitions {
    fn get(&self, tid: u32) -> PyResult<&Transition> {
        tid.checked_sub(1)
            .and_then(|i| self.0.get(i as usize))
            .ok_or_else(|| invalid("invalid transition ID on lattice"))
    }
    fn end_phones(&self, tids: &mut Vec<u32>) -> PyResult<()> {
        let mut n = 0;
        for i in 0..tids.len() {
            let t = self.get(tids[i])?;
            if t.final_transition {
                tids[n] = t.phone as u32;
                n += 1;
            }
        }
        tids.truncate(n);
        Ok(())
    }
}
#[pymethods]
impl LatticeTransitions {
    #[new]
    #[pyo3(signature=(model,transition_scale=1.,self_loop_scale=1.))]
    fn new(model: &[u8], transition_scale: f32, self_loop_scale: f32) -> PyResult<Self> {
        if !transition_scale.is_finite() || !self_loop_scale.is_finite() {
            return Err(invalid("invalid transition scales"));
        }
        let mut reader = BinaryModel(
            model
                .strip_prefix(b"\0B")
                .ok_or_else(|| invalid("expected a binary transition model"))?,
        );
        Ok(Self(reader.transitions(transition_scale, self_loop_scale)?))
    }
    fn phones(
        &self,
        py: Python<'_>,
        lat: &KaldiLattice,
        replace_words: bool,
    ) -> PyResult<KaldiLattice> {
        py.detach(|| {
            if replace_words {
                let mut out = as_raw(lat);
                for (_, arcs) in &mut out.states {
                    for (_, word, _, _, ids) in arcs {
                        *word = 0;
                        if let Some(&tid) = ids.first() {
                            let t = self.get(tid)?;
                            if t.hmm_state == 0 && !t.self_loop {
                                *word = t.phone as u32;
                            }
                        }
                    }
                }
                as_compact(&out)
            } else {
                let mut out = as_compact(lat)?;
                for (fin, arcs) in &mut out.states {
                    if let Some((_, _, ids)) = fin {
                        self.end_phones(ids)?;
                    }
                    for (_, _, _, _, ids) in arcs {
                        self.end_phones(ids)?;
                    }
                }
                Ok(out)
            }
        })
    }
    fn add_probs(&self, py: Python<'_>, lat: &KaldiLattice) -> PyResult<KaldiLattice> {
        py.detach(|| {
            let mut raw = as_raw(lat);
            for (_, arcs) in &mut raw.states {
                for (_, _, g, _, ids) in arcs {
                    if let Some(&tid) = ids.first() {
                        *g += self.get(tid)?.cost as f32;
                    }
                }
            }
            as_compact(&raw)
        })
    }
}

#[derive(Clone, Copy)]
struct Edge {
    input: u32,
    output: u32,
    dest: u32,
    graph: f32,
    acoustic: f32,
}
type Costs = (f32, f32);
#[pyclass(frozen, name = "_LatticeComposeFst")]
pub(crate) struct ComposeFst {
    start: Option<u32>,
    offsets: Vec<usize>,
    arcs: Vec<Edge>,
    finals: Vec<Option<Costs>>,
    phi: Option<u32>,
    rho: Option<u32>,
    acceptor: bool,
}
impl ComposeFst {
    fn empty(start: Option<u32>, phi: i32, rho: i32) -> PyResult<Self> {
        if (phi != -1 && phi <= 0) || (rho != -1 && rho <= 0) || (phi > 0 && rho > 0) {
            return Err(invalid("invalid phi/rho matcher labels"));
        }
        Ok(Self {
            start,
            offsets: vec![0],
            arcs: vec![],
            finals: vec![],
            phi: u32::try_from(phi).ok(),
            rho: u32::try_from(rho).ok(),
            acceptor: true,
        })
    }
    fn add_state(&mut self, final_cost: Option<Costs>, arcs: impl Iterator<Item = Edge>) {
        let start = self.arcs.len();
        self.arcs.extend(arcs);
        let new = &mut self.arcs[start..];
        self.acceptor &= new.iter().all(|a| a.input == a.output);
        if !new.windows(2).all(|a| a[0].input <= a[1].input) {
            new.sort_by_key(|a| a.input);
        }
        self.offsets.push(self.arcs.len());
        self.finals.push(final_cost);
    }
    fn matches(&self, state: u32, label: u32) -> &[Edge] {
        let s = state as usize;
        let arcs = &self.arcs[self.offsets[s]..self.offsets[s + 1]];
        let lo = arcs.partition_point(|x| x.input < label);
        let n = arcs[lo..].partition_point(|x| x.input == label);
        &arcs[lo..lo + n]
    }
    fn propagate_finals(&mut self) -> PyResult<()> {
        let Some(phi) = self.phi else {
            return Ok(());
        };
        let mut done = vec![false; self.finals.len()];
        let mut visiting = vec![false; self.finals.len()];
        let mut path = Vec::new();
        for start in 0..done.len() {
            let mut s = start;
            while !done[s] && self.finals[s].is_none() {
                if visiting[s] {
                    return Err(invalid("cycle of phi backoff arcs"));
                }
                let edges = self.matches(s as u32, phi);
                if edges.len() > 1 {
                    return Err(invalid("multiple phi arcs from a state"));
                }
                let Some(e) = edges.first().filter(|e| e.dest as usize != s) else {
                    break;
                };
                visiting[s] = true;
                path.push((s, e.graph, e.acoustic));
                s = e.dest as usize;
            }
            let mut cost = self.finals[s];
            done[s] = true;
            while let Some((state, g, a)) = path.pop() {
                cost = cost.map(|(fg, fa)| (fg + g, fa + a));
                self.finals[state] = cost;
                done[state] = true;
                visiting[state] = false;
            }
        }
        Ok(())
    }
    fn matching(&self, state: u32, word: u32, mut emit: impl FnMut(Edge)) -> PyResult<()> {
        if Some(word) == self.phi || Some(word) == self.rho {
            return Err(invalid("special matcher symbol occurs in lattice output"));
        }
        let mut current = state;
        let mut graph = 0.;
        let mut acoustic = 0.;
        let mut visited = 0;
        loop {
            let matches = self.matches(current, word);
            if !matches.is_empty() {
                for &a in matches {
                    emit(Edge {
                        graph: graph + a.graph,
                        acoustic: acoustic + a.acoustic,
                        ..a
                    });
                }
                break;
            }
            if let Some(phi) = self.phi {
                let backoff = self.matches(current, phi);
                if backoff.len() > 1 {
                    return Err(invalid("multiple phi arcs from a state"));
                }
                let Some(&a) = backoff.first() else { break };
                if a.dest == current {
                    break;
                }
                current = a.dest;
                graph += a.graph;
                acoustic += a.acoustic;
                visited += 1;
                if visited > self.finals.len() {
                    return Err(invalid("cycle of phi backoff arcs"));
                }
            } else {
                if let Some(rho) = self.rho {
                    for &a in self.matches(current, rho) {
                        emit(Edge {
                            output: if self.acceptor { word } else { a.output },
                            ..a
                        });
                    }
                }
                break;
            }
        }
        Ok(())
    }
    fn product(&self, lat: &KaldiLattice) -> PyResult<Option<KaldiLattice>> {
        let Some(start) = self.start else {
            return Ok(None);
        };
        let mut queue = vec![(lat.start, start, false)];
        let mut index = HashMap::from([(queue[0], 0usize)]);
        let mut states = Vec::<State>::new();
        let mut pos = 0;
        while let Some(&(s, t, after_right_epsilon)) = queue.get(pos) {
            pos += 1;
            let (fin, left) = &lat.states[s];
            let fin = fin
                .as_ref()
                .zip(self.finals[t as usize])
                .map(|((g, a, ids), (fg, fa))| (g + fg, a + fa, ids.clone()));
            let mut edges = Vec::new();
            let mut emit = |key, word, g, a, ids: &[u32]| {
                let d = *index.entry(key).or_insert_with(|| {
                    let d = queue.len();
                    queue.push(key);
                    d
                });
                edges.push((d, word, g, a, ids.to_vec()));
            };
            // SequenceComposeFilter orders the two independent epsilon runs
            // left first. This keeps each pair of paths exactly once.
            let noeps = left.iter().all(|a| a.1 != 0);
            let alleps = left.iter().all(|a| a.1 == 0) && lat.states[s].0.is_none();
            if !alleps {
                for a in self.matches(t, 0) {
                    emit((s, a.dest, !noeps), a.output, a.graph, a.acoustic, &[]);
                }
            }
            for (d, w, g, a, ids) in left {
                if *w == 0 {
                    if !after_right_epsilon {
                        emit((*d, t, false), 0, *g, *a, ids);
                    }
                } else {
                    self.matching(t, *w, |right| {
                        emit(
                            (*d, right.dest, false),
                            right.output,
                            g + right.graph,
                            a + right.acoustic,
                            ids,
                        )
                    })?;
                }
            }
            states.push((fin, edges));
        }
        // Every product state is accessible. Trim branches that cannot reach
        // a final after the lexicon/LM constraints, as OpenFst Connect does.
        let mut reverse = vec![Vec::new(); states.len()];
        let mut ready = Vec::new();
        let mut live = vec![false; states.len()];
        for (s, (f, arcs)) in states.iter().enumerate() {
            if f.is_some() {
                live[s] = true;
                ready.push(s);
            }
            for (d, ..) in arcs {
                reverse[*d].push(s);
            }
        }
        while let Some(s) = ready.pop() {
            for &p in &reverse[s] {
                if !live[p] {
                    live[p] = true;
                    ready.push(p);
                }
            }
        }
        if !live[0] {
            return Ok(None);
        }
        let mut count = 0;
        let remap: Vec<_> = live
            .iter()
            .map(|&v| {
                let i = count;
                count += usize::from(v);
                i
            })
            .collect();
        let states = states
            .into_iter()
            .zip(&live)
            .filter_map(|((f, mut arcs), &keep)| {
                if !keep {
                    return None;
                }
                arcs.retain_mut(|a| {
                    let old = a.0;
                    a.0 = remap[old];
                    live[old]
                });
                Some((f, arcs))
            })
            .collect();
        Ok(Some(KaldiLattice {
            start: 0,
            states,
            compact: lat.compact,
        }))
    }
}
#[pymethods]
impl ComposeFst {
    #[new]
    #[pyo3(signature=(fst,phi=-1,rho=-1))]
    fn new(py: Python<'_>, fst: &[u8], phi: i32, rho: i32) -> PyResult<Self> {
        py.detach(|| {
            let (fst, _) = load_vector(fst)?;
            let mut graph = Self::empty(fst.start(), phi, rho)?;
            for s in fst.states_iter() {
                let fin = fst
                    .final_weight(s)
                    .map_err(invalid)?
                    .map(|w| (*w.value(), 0.));
                let arcs = fst.get_trs(s).map_err(invalid)?;
                graph.add_state(
                    fin,
                    arcs.trs().iter().map(|a| Edge {
                        input: a.ilabel,
                        output: a.olabel,
                        dest: a.nextstate,
                        graph: *a.weight.value(),
                        acoustic: 0.,
                    }),
                );
            }
            graph.propagate_finals()?;
            Ok(graph)
        })
    }
    #[staticmethod]
    fn from_lattice(lat: &KaldiLattice, phi: i32, rho: i32) -> PyResult<Self> {
        let raw = as_raw(lat);
        let mut graph = Self::empty(Some(raw.start as u32), phi, rho)?;
        for (fin, arcs) in raw.states {
            graph.add_state(
                fin.map(|(g, a, _)| (g, a)),
                arcs.into_iter().map(|(d, o, g, a, ids)| Edge {
                    input: ids.first().copied().unwrap_or(0),
                    output: o,
                    dest: d as u32,
                    graph: g,
                    acoustic: a,
                }),
            );
        }
        graph.propagate_finals()?;
        Ok(graph)
    }
    fn compose(
        &self,
        py: Python<'_>,
        lat: &KaldiLattice,
        compact: bool,
    ) -> PyResult<Option<KaldiLattice>> {
        py.detach(|| {
            let raw = as_raw(lat);
            let result = self.product(&raw)?;
            if compact {
                result.as_ref().map(as_compact).transpose()
            } else {
                Ok(result)
            }
        })
    }
    fn lm_rescore(
        &self,
        py: Python<'_>,
        lat: &KaldiLattice,
        scale: f32,
    ) -> PyResult<Option<KaldiLattice>> {
        py.detach(|| {
            if !scale.is_finite() {
                return Err(invalid("LM scale must be finite"));
            }
            if scale == 0. {
                return as_compact(lat).map(Some);
            }
            // A compact arc's alignment is a sequence of left-input labels.
            // Keeping the sequence on the word arc commutes with composition
            // on the word side and avoids frame-state expansions for large LMs.
            let mut scaled = lat.clone();
            let scale_graph = |lat: &mut KaldiLattice, scale: f32| {
                for (f, arcs) in &mut lat.states {
                    if let Some((g, _, _)) = f {
                        *g *= scale;
                    }
                    for (_, _, g, _, _) in arcs {
                        *g *= scale;
                    }
                }
            };
            scale_graph(&mut scaled, 1. / scale);
            let Some(composed) = self.product(&scaled)? else {
                return Ok(None);
            };
            let mut det = composed.determinize_words(f64::MAX, 1., 1. / 1024., 0)?;
            scale_graph(&mut det, scale);
            Ok(Some(det))
        })
    }
}
