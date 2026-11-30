//! Determinize a pruned, acyclic lattice in the word domain while retaining the
//! best transition string and separate graph/acoustic costs for each word path.
use crate::lattice::{KaldiLattice, State};
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

#[derive(Clone)]
struct Item {
    state: usize,
    graph: f32,
    ac: f32,
    ids: Vec<u32>,
}

struct Subsets<'a> {
    input: &'a KaldiLattice,
    ranks: Vec<usize>,
    back: Vec<f64>,
    scale: f32,
    limit: f64,
}

impl Subsets<'_> {
    fn cost(&self, g: f32, a: f32) -> f64 {
        f64::from(g) + f64::from(a)
    }
    fn better(&self, new: &Item, old: &Item) -> bool {
        let a = new.graph + new.ac;
        let b = old.graph + old.ac;
        a < b
            || (a == b
                && (new.graph < old.graph
                    || (new.graph == old.graph
                        && (new.ids.len(), Reverse(&new.ids))
                            < (old.ids.len(), Reverse(&old.ids)))))
    }
    /// Divide a nonempty subset by its best weight and remove its common output prefix.
    fn normalize(&self, items: &mut [Item]) -> (f32, f32, Vec<u32>) {
        let best = items
            .iter()
            .min_by(|a, b| {
                (a.graph + a.ac)
                    .total_cmp(&(b.graph + b.ac))
                    .then(a.graph.total_cmp(&b.graph))
            })
            .unwrap();
        let (g, a) = (best.graph, best.ac);
        let mut length = items[0].ids.len();
        for item in &items[1..] {
            length = items[0].ids[..length]
                .iter()
                .zip(&item.ids)
                .take_while(|(a, b)| a == b)
                .count();
        }
        let prefix = items[0].ids[..length].to_vec();
        for item in items {
            item.graph -= g;
            item.ac -= a;
            item.ids.drain(..length);
        }
        (g, a, prefix)
    }
    fn closure(&self, seeds: Vec<Item>) -> Vec<Item> {
        let mut pool: HashMap<usize, Item> = HashMap::new();
        let mut queue = BinaryHeap::new();
        let offer = |item: Item,
                     pool: &mut HashMap<usize, Item>,
                     queue: &mut BinaryHeap<Reverse<(usize, usize)>>| {
            if let Some(prev) = pool.get_mut(&item.state) {
                if self.better(&item, prev) {
                    *prev = item;
                }
            } else {
                queue.push(Reverse((self.ranks[item.state], item.state)));
                pool.insert(item.state, item);
            }
        };
        for item in seeds {
            offer(item, &mut pool, &mut queue);
        }
        let mut result = Vec::new();
        while let Some(Reverse((_, s))) = queue.pop() {
            let from = pool.remove(&s).unwrap();
            let mut useful = self.input.states[s].0.is_some();
            for (dest, w, g, a, ids) in &self.input.states[s].1 {
                if *w != 0 {
                    useful = true;
                    continue;
                }
                let mut trace = from.ids.clone();
                trace.extend(ids);
                offer(
                    Item {
                        state: *dest,
                        graph: from.graph + g,
                        ac: from.ac + a * self.scale,
                        ids: trace,
                    },
                    &mut pool,
                    &mut queue,
                );
            }
            if useful {
                result.push(from);
            }
        }
        result.sort_unstable_by_key(|v| v.state);
        result
    }
}

// Kaldi's subset equality compares total scaled costs within delta. Structural
// keys omit weights so numerically close subsets land in the same bucket.
type Key = Vec<(usize, Vec<u32>)>;
type Buckets = HashMap<Key, Vec<(usize, Vec<f32>)>>;
fn signature(items: &[Item]) -> (Key, Vec<f32>) {
    (
        items.iter().map(|i| (i.state, i.ids.clone())).collect(),
        items.iter().map(|i| i.graph + i.ac).collect(),
    )
}

impl KaldiLattice {
    pub(crate) fn phone_pass(
        &self,
        phones: &[u32],
        beam: f64,
        scale: f32,
        delta: f32,
        max_memory: usize,
    ) -> PyResult<Self> {
        if self.compact {
            return Err(invalid(
                "phone determinization requires a raw transition lattice",
            ));
        }
        let mut input = self.clone();
        let first = input
            .states
            .iter()
            .flat_map(|(_, arcs)| arcs.iter().map(|e| e.1))
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| invalid("word label overflow"))?;
        let mut extra = Vec::new();
        let original_states = input.states.len();
        for (s, (_, arcs)) in input.states.iter_mut().enumerate() {
            if s == input.start {
                continue;
            }
            for (d, word, _, _, ids) in arcs {
                let Some(&tid) = ids.first() else {
                    continue;
                };
                let phone = *phones
                    .get((tid as usize).wrapping_sub(1))
                    .ok_or_else(|| invalid("unknown phone transition ID"))?;
                if phone == 0 {
                    continue;
                }
                let phone_label = first
                    .checked_add(phone)
                    .ok_or_else(|| invalid("phone label overflow"))?;
                if *word == 0 {
                    *word = phone_label;
                } else {
                    let next = original_states + extra.len();
                    extra.push((None, vec![(*d, phone_label, 0., 0., Vec::new())]));
                    *d = next;
                }
            }
        }
        input.states.extend(extra);
        let mut det = input.determinize_words(beam, scale, delta, max_memory)?;
        for (_, arcs) in &mut det.states {
            for (_, word, ..) in arcs {
                if *word >= first {
                    *word = 0;
                }
            }
        }
        Ok(det)
    }

    pub(crate) fn determinize_words(
        &self,
        beam: f64,
        acoustic_scale: f32,
        delta: f32,
        max_memory: usize,
    ) -> PyResult<Self> {
        if !beam.is_finite()
            || beam <= 0.
            || !acoustic_scale.is_finite()
            || acoustic_scale <= 0.
            || !delta.is_finite()
            || delta <= 0.
        {
            return Err(invalid(
                "invalid lattice determinization beam, scale or delta",
            ));
        }
        let order = self.order()?;
        let mut ranks = vec![0; order.len()];
        for (i, &s) in order.iter().enumerate() {
            ranks[s] = i;
        }
        let mut subsets = Subsets {
            input: self,
            ranks,
            back: vec![f64::INFINITY; order.len()],
            scale: acoustic_scale,
            limit: 0.,
        };
        for &s in order.iter().rev() {
            let mut bound = self.states[s]
                .0
                .as_ref()
                .map_or(f64::INFINITY, |(g, a, _)| {
                    subsets.cost(*g, *a * acoustic_scale)
                });
            for (dest, _, g, a, _) in &self.states[s].1 {
                bound = bound.min(subsets.cost(*g, *a * acoustic_scale) + subsets.back[*dest]);
            }
            subsets.back[s] = bound;
        }
        subsets.limit = subsets.back[self.start] + beam + 1e-5;
        if !subsets.limit.is_finite() {
            return Err(invalid("lattice has no accepting path"));
        }
        let initial = subsets.closure(vec![Item {
            state: self.start,
            graph: 0.,
            ac: 0.,
            ids: Vec::new(),
        }]);
        let mut index = Buckets::new();
        let (signature0, weights0) = signature(&initial);
        index.insert(signature0, vec![(0, weights0)]);
        let mut todo = vec![(initial, 0.)];
        let mut states: Vec<State> = vec![(None, Vec::new())];
        let mut estimated = 0usize;
        let mut pending = BinaryHeap::from([Reverse((0, 0))]);
        while let Some(Reverse((_, current))) = pending.pop() {
            let (items, prefix) = std::mem::take(&mut todo[current]);
            let mut groups: BTreeMap<u32, Vec<Item>> = BTreeMap::new();
            let mut finish: Option<Item> = None;
            for i in &items {
                if let Some((g, a, ids)) = &self.states[i.state].0 {
                    let mut trace = i.ids.clone();
                    trace.extend(ids);
                    let terminal = Item {
                        state: 0,
                        graph: i.graph + g,
                        ac: i.ac + a * acoustic_scale,
                        ids: trace,
                    };
                    if prefix + subsets.cost(terminal.graph, terminal.ac) <= subsets.limit
                        && finish.as_ref().is_none_or(|v| subsets.better(&terminal, v))
                    {
                        finish = Some(terminal);
                    }
                }
                for (dest, word, g, a, ids) in &self.states[i.state].1 {
                    if *word == 0 {
                        continue;
                    }
                    let g = i.graph + g;
                    let ac = i.ac + a * acoustic_scale;
                    let mut trace = i.ids.clone();
                    trace.extend(ids);
                    groups.entry(*word).or_default().push(Item {
                        state: *dest,
                        graph: g,
                        ac,
                        ids: trace,
                    });
                }
            }
            states[current].0 = finish.map(|v| (v.graph, v.ac / acoustic_scale, v.ids));
            for (word, seeds) in groups {
                let best_completion = seeds
                    .iter()
                    .map(|v| subsets.cost(v.graph, v.ac) + subsets.back[v.state])
                    .fold(f64::INFINITY, f64::min);
                if prefix + best_completion > subsets.limit {
                    continue;
                }
                let mut unique: BTreeMap<usize, Item> = BTreeMap::new();
                for seed in seeds {
                    match unique.entry(seed.state) {
                        std::collections::btree_map::Entry::Vacant(e) => {
                            e.insert(seed);
                        }
                        std::collections::btree_map::Entry::Occupied(mut e) => {
                            if subsets.better(&seed, e.get()) {
                                e.insert(seed);
                            }
                        }
                    }
                }
                let mut seeds: Vec<_> = unique.into_values().collect();
                let (seed_graph, seed_ac, mut common) = subsets.normalize(&mut seeds);
                let mut next = subsets.closure(seeds);
                if next.is_empty() {
                    continue;
                }
                let (remainder_graph, remainder_ac, remainder_ids) = subsets.normalize(&mut next);
                let g = seed_graph + remainder_graph;
                let a = seed_ac + remainder_ac;
                common.extend(remainder_ids);
                let (shape, weights) = signature(&next);
                let size = shape.iter().map(|v| 64 + v.1.len() * 8).sum::<usize>();
                let bucket = index.entry(shape).or_default();
                let equivalent = bucket.iter().find(|(_, other)| {
                    other
                        .iter()
                        .zip(&weights)
                        .all(|(a, b)| (a - b).abs() <= delta)
                });
                let forward = prefix + subsets.cost(g, a);
                let dest = if let Some((id, _)) = equivalent {
                    todo[*id].1 = todo[*id].1.min(forward);
                    *id
                } else {
                    let id = todo.len();
                    estimated += size;
                    if max_memory > 0 && estimated > max_memory {
                        return Err(invalid("lattice determinization exceeded the memory limit"));
                    }
                    bucket.push((id, weights));
                    let rank = next.iter().map(|i| subsets.ranks[i.state]).min().unwrap();
                    pending.push(Reverse((rank, id)));
                    todo.push((next, forward));
                    states.push((None, Vec::new()));
                    id
                };
                states[current]
                    .1
                    .push((dest, word, g, a / acoustic_scale, common));
            }
        }
        Ok(KaldiLattice {
            start: 0,
            states,
            compact: true,
        })
    }
}
