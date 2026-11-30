//! Compile a fixed transcript through L, the context tree, and the HMM topology.
use crate::gmm::BinaryModel;
use crate::train_graph_model::{invalid, Topology, Tree};
use pyo3::{prelude::*, types::PyBytes};
use rustfst::prelude::*;
use std::collections::{HashMap, HashSet};

#[path = "train_graph_determinize.rs"]
mod determinization;
#[path = "hmm_graph_tools.rs"]
pub(crate) mod hmm_graph_tools;

type Fst = VectorFst<TropicalWeight>;
#[derive(Clone, Copy)]
struct Edge {
    label: u32,
    cost: f32,
    dest: usize,
}
struct Node {
    progress: usize,
    arcs: Vec<Edge>,
    final_cost: f32,
}
#[derive(Default)]
struct Network(Vec<Node>);

impl Network {
    fn state(&mut self, progress: usize) -> usize {
        self.0.push(Node {
            progress,
            arcs: Vec::new(),
            final_cost: f32::INFINITY,
        });
        self.0.len() - 1
    }
    fn edge(&mut self, src: usize, dest: usize, label: u32, cost: f32) {
        self.0[src].arcs.push(Edge { dest, label, cost });
    }
}

struct Hmm {
    topo: Topology,
    first_id: HashMap<(usize, usize, usize, usize), usize>,
    // Index by transition ID, with an unused slot zero.
    forward_cost: Vec<f32>,
    loop_for_id: Vec<u32>,
    transition_state: Vec<u32>,
    state_loop: Vec<u32>,
    loop_cost: Vec<f32>,
    leave_cost: Vec<f32>,
    scale: f32,
}

impl Hmm {
    fn read(data: &[u8], scale: f32, loop_scale: f32) -> PyResult<Self> {
        let mut r = BinaryModel(data);
        r.expect(b"\0B")?;
        let (topo, probs, _) = Topology::read(&mut r)?;
        let mut first_id = HashMap::new();
        let mut forward_cost = vec![0.0];
        let mut loop_for_id = vec![0];
        let mut transition_state = vec![0];
        let mut state_loop = vec![0];
        let mut loop_cost = vec![0.0];
        let mut leave_cost = vec![0.0];
        for &tuple @ (phone, state, _, _) in &topo.tuples {
            let first = forward_cost.len();
            if first_id.insert(tuple, first).is_some() {
                return Err(invalid("duplicate transition tuple"));
            }
            let arcs = &topo
                .entry(phone)?
                .get(state)
                .ok_or_else(|| invalid("invalid HMM state"))?
                .arcs;
            let group = probs
                .get(first..first + arcs.len())
                .ok_or_else(|| invalid("missing transition probabilities"))?;
            let idx = arcs.iter().position(|&(d, _)| d == state);
            let tid = idx.map_or(0, |i| (first + i) as u32);
            let log_loop = idx.map_or(0., |i| group[i] as f32);
            let log_leave = if idx.is_some() {
                (1. - log_loop.exp()).max(1e-10).ln()
            } else {
                0.
            };
            let class = state_loop.len() as u32;
            state_loop.push(tid);
            for &logp in group {
                transition_state.push(class);
                forward_cost.push(-scale * (logp as f32 - log_leave));
                loop_for_id.push(tid);
                loop_cost.push(-loop_scale * log_loop);
                leave_cost.push(-loop_scale * log_leave);
            }
        }
        if forward_cost.len() != probs.len() {
            return Err(invalid("inconsistent transition count"));
        }
        Ok(Self {
            topo,
            first_id,
            forward_cost,
            loop_for_id,
            transition_state,
            state_loop,
            loop_cost,
            leave_cost,
            scale,
        })
    }

    fn expand(
        &self,
        net: &mut Network,
        src: usize,
        dst: usize,
        cost: f32,
        ctx: &[u32],
        tree: &Tree,
    ) -> PyResult<()> {
        let phone = ctx[tree.central] as usize;
        let entry = self.topo.entry(phone)?;
        let progress = net.0[dst].progress;
        let states: Vec<_> = entry.iter().map(|_| net.state(progress)).collect();
        net.edge(src, states[0], 0, cost);
        for (state, spec) in entry.iter().enumerate() {
            let first = if spec.forward >= 0 {
                let forward = tree.pdf(ctx, spec.forward)?;
                let looping = tree.pdf(ctx, spec.looping)?;
                Some(
                    *self
                        .first_id
                        .get(&(phone, state, forward, looping))
                        .ok_or_else(|| invalid("tree selected a missing HMM transition tuple"))?,
                )
            } else {
                None
            };
            for (index, &(dest, prob)) in spec.arcs.iter().enumerate() {
                if state == dest {
                    continue;
                } // Restored after minimization.
                let (tid, price) = first.map_or((0, -prob.ln() * self.scale), |first| {
                    ((first + index) as u32, self.forward_cost[first + index])
                });
                net.edge(states[state], states[dest], tid, price);
            }
        }
        net.edge(*states.last().unwrap(), dst, 0, 0.);
        Ok(())
    }
}

#[derive(Hash, Eq, PartialEq, Clone)]
struct Product {
    lex: StateId,
    pos: usize,
    history: Vec<u32>,
}

#[pyclass(frozen, name = "_TrainingGraphCompiler")]
pub(crate) struct TrainingGraphCompiler {
    lexicon: Fst,
    tree: Tree,
    hmm: Hmm,
    disambig: HashSet<u32>,
    rm_eps: bool,
}

impl TrainingGraphCompiler {
    fn consume(
        &self,
        net: &mut Network,
        src: usize,
        dst: usize,
        cost: f32,
        window: &[u32],
    ) -> PyResult<()> {
        if window[self.tree.central] == 0 {
            // With right context Kaldi reserves #-1 to keep the initial
            // lookahead and word-disambiguation symbols in the same order.
            let pseudo_eps = if self.disambig.is_empty() {
                0
            } else {
                self.hmm.forward_cost.len() as u32
            };
            net.edge(src, dst, pseudo_eps, cost);
        } else {
            self.hmm.expand(net, src, dst, cost, window, &self.tree)?;
        }
        Ok(())
    }

    fn network(&self, words: &[u32]) -> PyResult<Network> {
        let lex = &self.lexicon;
        let mut net = Network::default();
        let start = Product {
            lex: lex.start().ok_or_else(|| invalid("empty lexicon"))?,
            pos: 0,
            history: vec![0; self.tree.width - 1],
        };
        let mut products = vec![(start.clone(), net.state(0))];
        let mut assigned = HashMap::from([(start, 0)]);
        let mut index = 0;
        while let Some((current, src)) = products.get(index).cloned() {
            index += 1;
            let arcs = lex.get_trs(current.lex).map_err(invalid)?;
            let arcs = arcs.trs();
            for output in std::iter::once(0).chain(words.get(current.pos).copied()) {
                let first = arcs.partition_point(|a| a.olabel < output);
                for arc in arcs[first..].iter().take_while(|a| a.olabel == output) {
                    let mut next = Product {
                        lex: arc.nextstate,
                        pos: current.pos + usize::from(output != 0),
                        history: current.history.clone(),
                    };
                    let phone = arc.ilabel;
                    let consume = phone != 0 && !self.disambig.contains(&phone);
                    let mut window = current.history.clone();
                    if consume {
                        window.push(phone);
                        next.history.copy_from_slice(&window[1..]);
                    }
                    let dst = *assigned.entry(next.clone()).or_insert_with(|| {
                        let id = net.state(next.pos);
                        products.push((next, id));
                        id
                    });
                    let cost = *arc.weight.value();
                    if consume {
                        self.consume(&mut net, src, dst, cost, &window)?;
                    } else {
                        let label = if phone == 0 {
                            0
                        } else {
                            phone
                                .checked_add(self.hmm.forward_cost.len() as u32)
                                .ok_or_else(|| invalid("disambiguation label overflow"))?
                        };
                        net.edge(src, dst, label, cost);
                    }
                }
            }
            if current.pos == words.len() {
                if let Some(weight) = lex.final_weight(current.lex).map_err(invalid)? {
                    let mut history = current.history;
                    let mut prev = src;
                    for _ in 0..self.tree.width - 1 - self.tree.central {
                        history.push(0);
                        let dst = net.state(current.pos);
                        self.consume(&mut net, prev, dst, 0., &history)?;
                        history.remove(0);
                        prev = dst;
                    }
                    net.0[prev].final_cost = *weight.value();
                }
            }
        }
        Ok(net)
    }
}

#[pymethods]
impl TrainingGraphCompiler {
    #[new]
    fn new(
        py: Python<'_>,
        tree: &[u8],
        model: &[u8],
        lexicon: &[u8],
        disambig: Vec<u32>,
        scales: (f32, f32),
        rm_eps: bool,
    ) -> PyResult<Self> {
        py.detach(|| {
            let (transition_scale, self_loop_scale) = scales;
            if !transition_scale.is_finite() || !self_loop_scale.is_finite() {
                return Err(invalid("nonfinite transition scale"));
            }
            let hmm = Hmm::read(model, transition_scale, self_loop_scale)?;
            let disambig: HashSet<_> = disambig.into_iter().collect();
            if disambig
                .iter()
                .any(|&p| p == 0 || hmm.topo.entry(p as usize).is_ok())
            {
                return Err(invalid("disambiguation symbol is a phone or epsilon"));
            }
            let mut lexicon = Fst::load(lexicon).map_err(invalid)?;
            tr_sort(&mut lexicon, OLabelCompare {});
            Ok(Self {
                hmm,
                tree: Tree::read(tree)?,
                lexicon,
                disambig,
                rm_eps,
            })
        })
    }

    #[pyo3(signature=(words, reorder=true))]
    fn compile(
        &self,
        py: Python<'_>,
        words: Vec<u32>,
        reorder: bool,
    ) -> PyResult<Option<Py<PyBytes>>> {
        let out = py.detach(|| -> PyResult<Option<Vec<u8>>> {
            if words.contains(&0) {
                return Err(invalid("zero word ID in transcript"));
            }
            let network = self.network(&words)?;
            let mut fst = determinization::determinize(&network, &words)?;
            if fst.start().is_none() {
                return Ok(None);
            }
            determinization::finish(&mut fst, &self.hmm, self.rm_eps, reorder)?;
            let mut bytes = Vec::new();
            fst.store(&mut bytes).map_err(invalid)?;
            Ok(Some(bytes))
        })?;
        Ok(out.map(|bytes| PyBytes::new(py, &bytes).unbind()))
    }
}
