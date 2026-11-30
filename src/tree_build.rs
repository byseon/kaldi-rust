//! Maximum-likelihood decision-tree splitting and Gaussian leaf clustering.
use crate::mono::Output;
use crate::train_graph_model::{invalid, Event as Map};
use crate::tree_questions::{read_questions, KeyQuestions};
use crate::tree_stats::{Event, GaussianStats, TreeStats};
use pyo3::{prelude::*, types::PyBytes};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

type Stats = Vec<(Event, GaussianStats)>;
type Roots = Vec<(bool, bool, Vec<i32>)>;
fn value(event: &Event, key: i32) -> Option<i32> {
    event
        .binary_search_by_key(&key, |v| v.0)
        .ok()
        .map(|i| event[i].1)
}

struct Decision {
    gain: f32,
    key: i32,
    yes: Vec<i32>,
}
impl Default for Decision {
    fn default() -> Self {
        Self {
            gain: 0.,
            key: 0,
            yes: Vec::new(),
        }
    }
}

fn refine(groups: &BTreeMap<i32, GaussianStats>, mut split: Decision, iters: usize) -> Decision {
    let max = *groups.keys().next_back().unwrap();
    let example = groups.values().next().unwrap();
    let mut ids: Vec<_> = (0..=max)
        .map(|v| usize::from(split.yes.binary_search(&v).is_ok()))
        .collect();
    let mut sums = [example.zero(), example.zero()];
    for (&v, g) in groups {
        sums[ids[v as usize]].combine(g, 1.);
    }
    for _ in 0..iters {
        let mut moved = false;
        for (&v, g) in groups {
            let old = ids[v as usize];
            let new = 1 - old;
            let minus = sums[old].combined(g, -1.);
            let plus = sums[new].combined(g, 1.);
            let gain = plus.objf() + minus.objf() - sums[new].objf() - sums[old].objf();
            if gain > 0. {
                ids[v as usize] = new;
                sums[old] = minus;
                sums[new] = plus;
                moved = true;
                split.gain += gain;
            }
        }
        if !moved {
            break;
        }
    }
    split.yes = ids
        .into_iter()
        .enumerate()
        .filter(|(_, v)| *v == 1)
        .map(|(i, _)| i as i32)
        .collect();
    split
}

fn choose(points: &[usize], stats: &Stats, questions: &BTreeMap<i32, KeyQuestions>) -> Decision {
    let mut best = Decision::default();
    if points.len() < 2 {
        return best;
    }
    for (&key, options) in questions {
        let mut groups: BTreeMap<i32, GaussianStats> = BTreeMap::new();
        let mut defined = true;
        for &i in points {
            let (event, g) = &stats[i];
            let Some(v) = value(event, key) else {
                defined = false;
                break;
            };
            groups.entry(v).or_insert_with(|| g.zero()).combine(g, 1.);
        }
        if !defined || groups.len() < 2 {
            continue;
        }
        let mut total = stats[points[0]].1.zero();
        for g in groups.values() {
            total.combine(g, 1.);
        }
        let base = total.objf();
        let mut split = Decision {
            key,
            ..Decision::default()
        };
        for q in &options.questions {
            let included: Vec<_> = q.iter().filter_map(|v| groups.get(v)).collect();
            if included.is_empty() || included.len() == groups.len() {
                continue;
            }
            let mut yes = total.zero();
            let mut no = total.zero();
            // Like AddToClustersOptimized, accumulate the smaller partition
            // and subtract those same points from the overall statistics.
            if included.len() * 2 < groups.len() {
                no = total.clone();
                for g in included {
                    yes.combine(g, 1.);
                    no.combine(g, -1.);
                }
            } else if included.len() * 2 > groups.len() {
                yes = total.clone();
                for (v, g) in &groups {
                    if q.binary_search(v).is_err() {
                        no.combine(g, 1.);
                        yes.combine(g, -1.);
                    }
                }
            } else {
                for (v, g) in &groups {
                    if q.binary_search(v).is_ok() {
                        yes.combine(g, 1.);
                    } else {
                        no.combine(g, 1.);
                    }
                }
            }
            let gain = (no.objf() + yes.objf()) - base;
            if gain > split.gain {
                split.gain = gain;
                split.yes = q.clone();
            }
        }
        if options.refine > 0 {
            split = refine(&groups, split, options.refine);
        }
        if split.gain > best.gain {
            best = split;
        }
    }
    best
}

struct Leaf {
    rows: Vec<usize>,
    root: usize,
    path: Vec<u8>,
    node: usize,
    best: Decision,
}
enum Node {
    Leaf(usize),
    Split(i32, Vec<i32>, usize, usize),
}

fn make_map(nodes: &[Node], id: usize, remap: &[usize]) -> Map {
    match &nodes[id] {
        Node::Leaf(index) => Map::Leaf(remap[*index]),
        Node::Split(key, question, y, n) => Map::Split(
            *key,
            question.clone(),
            Box::new((make_map(nodes, *y, remap), make_map(nodes, *n, remap))),
        ),
    }
}

// Build the same sparse-table/binary split hierarchy as GetStubMap. The
// previously trained subtrees replace its original constant leaves.
fn stub(
    roots: &[(bool, bool, Vec<i32>)],
    center: i32,
    subtrees: &mut std::vec::IntoIter<Map>,
    classes: &BTreeMap<i32, i32>,
) -> Map {
    if let [(shared, _, phones)] = roots {
        if *shared {
            return subtrees.next().unwrap();
        }
        let n = phones.iter().map(|p| classes[p]).max().unwrap();
        return Map::Table(-1, subtrees.take(n as usize).collect());
    }
    if roots.iter().all(|x| x.2.len() == 1) {
        let max = roots.iter().map(|x| x.2[0]).max().unwrap();
        let mut kids: Vec<_> = (0..=max).map(|_| Map::Empty).collect();
        for group in roots {
            kids[group.2[0] as usize] =
                stub(std::slice::from_ref(group), center, subtrees, classes);
        }
        return Map::Table(center, kids);
    }
    let (a, b) = roots.split_at(roots.len() / 2);
    let mut q: Vec<_> = a.iter().flat_map(|g| g.2.iter().copied()).collect();
    q.sort_unstable();
    Map::Split(
        center,
        q,
        Box::new((
            stub(a, center, subtrees, classes),
            stub(b, center, subtrees, classes),
        )),
    )
}

fn cluster(
    leaves: &[Leaf],
    stats: &Stats,
    remap: &[usize],
    thresh: f32,
    max_merge: usize,
) -> (Vec<usize>, usize) {
    let mut groups: BTreeMap<usize, BTreeMap<usize, GaussianStats>> = BTreeMap::new();
    for (i, leaf) in leaves.iter().enumerate() {
        for &row in &leaf.rows {
            let g = &stats[row].1;
            groups
                .entry(leaf.root)
                .or_default()
                .entry(remap[i])
                .or_insert_with(|| g.zero())
                .combine(g, 1.);
        }
    }
    // The queue orders tied distances first by original compartment, then by
    // the two within-compartment leaf indices. Old pairs expire after merging.
    let mut sums: BTreeMap<usize, GaussianStats> = BTreeMap::new();
    let mut components = BTreeMap::new();
    let mut queue = BinaryHeap::new();
    let mut version = vec![0; leaves.len()];
    let mut parent: Vec<_> = (0..leaves.len()).collect();
    let push =
        |q: &mut BinaryHeap<_>, s: &BTreeMap<usize, GaussianStats>, v: &[u32], root, a, b| {
            let (a, b) = if a > b { (a, b) } else { (b, a) };
            let dist = (s[&a].objf() + s[&b].objf() - s[&a].combined(&s[&b], 1.).objf()).max(0.);
            if dist <= thresh {
                q.push(Reverse((dist.to_bits(), root, a, b, v[a], v[b])));
            }
        };
    for (root, items) in groups {
        let ids: Vec<_> = items.keys().copied().collect();
        sums.extend(items);
        for (ith, &i) in ids.iter().enumerate() {
            for &j in &ids[..ith] {
                push(&mut queue, &sums, &version, root, i, j);
            }
        }
        components.insert(root, ids);
    }
    let mut count = 0;
    while let Some(Reverse((_, root, a, b, va, vb))) = queue.pop() {
        if count == max_merge {
            break;
        }
        if version[a] != va || version[b] != vb {
            continue;
        }
        let removed = sums.remove(&b).unwrap();
        sums.get_mut(&a).unwrap().combine(&removed, 1.);
        parent[b] = a;
        version[a] += 1;
        version[b] += 1;
        for &other in &components[&root] {
            if other != a && sums.contains_key(&other) {
                push(&mut queue, &sums, &version, root, a, other);
            }
        }
        count += 1;
    }
    // Native clustering numbers surviving groups in surviving-index order,
    // then chooses consecutive *original* PDF IDs for their representatives.
    let mut mapped = BTreeMap::new();
    for indices in components.values() {
        let mut rep = indices.iter();
        for &index in indices {
            if sums.contains_key(&index) {
                mapped.insert(index, *rep.next().unwrap());
            }
        }
    }
    let result = remap
        .iter()
        .map(|&i| {
            let mut j = i;
            while parent[j] != j {
                j = parent[j];
            }
            mapped.get(&j).copied().unwrap_or(j)
        })
        .collect();
    (result, count)
}

#[pyfunction]
pub(crate) fn build_tree<'py>(
    py: Python<'py>,
    data: &[u8],
    roots: Roots,
    questions: &[u8],
    topology: &[u8],
    context: (i32, i32),
    options: (i32, f32, f32, bool, bool),
) -> PyResult<(Bound<'py, PyBytes>, usize)> {
    let (bytes, count) = py.detach(|| {
        let (width, center) = context;
        let (max_leaves, thresh, cluster_thresh, round, binary) = options;
        if roots.is_empty()
            || width <= 0
            || !(0..width).contains(&center)
            || !thresh.is_finite()
            || thresh < 0.
            || !cluster_thresh.is_finite()
        {
            return Err(invalid(
                "invalid roots, width, central position or splitting thresholds",
            ));
        }
        let classes = crate::tree_questions::topology_classes(topology)?;
        let questions = read_questions(questions)?;
        let stats: Stats = TreeStats::from_bytes(data)?.entries.into_iter().collect();
        let dim = stats
            .first()
            .ok_or_else(|| invalid("empty tree statistics"))?
            .1
            .first
            .len();
        if stats
            .iter()
            .any(|(ev, s)| s.first.len() != dim || ev.iter().any(|x| x.1 < 0))
        {
            return Err(invalid("inconsistent dimensions or negative event values"));
        }
        let mut roots = roots;
        let mut root_for_phone = BTreeMap::new();
        let mut leaves = Vec::new();
        let mut nodes = Vec::new();
        let mut flags = Vec::new();
        for (shared, allow_split, phones) in &mut roots {
            if phones.is_empty() {
                return Err(invalid("empty root phone set"));
            }
            phones.sort_unstable();
            let first = leaves.len();
            for &phone in phones.iter() {
                if !classes.contains_key(&phone)
                    || root_for_phone.insert(phone, (first, *shared)).is_some()
                {
                    return Err(invalid("duplicate or unknown phone in roots"));
                }
            }
            let len = if *shared {
                1
            } else {
                phones.iter().map(|p| classes[p]).max().unwrap() as usize
            };
            for id in first..first + len {
                nodes.push(Node::Leaf(id));
                leaves.push(Leaf {
                    rows: Vec::new(),
                    root: id,
                    path: Vec::new(),
                    node: id,
                    best: Decision::default(),
                });
                flags.push(*allow_split);
            }
        }
        let nroots = leaves.len();
        for (i, (event, _)) in stats.iter().enumerate() {
            let p = value(event, center).ok_or_else(|| invalid("missing central phone"))?;
            let &(base, shared) = root_for_phone
                .get(&p)
                .ok_or_else(|| invalid("phone in tree statistics has no root"))?;
            let class = value(event, -1).ok_or_else(|| invalid("missing pdf class"))?;
            if class >= classes[&p] {
                return Err(invalid("pdf class exceeds topology"));
            }
            let id = if shared { base } else { base + class as usize };
            leaves[id].rows.push(i);
        }
        for (i, leaf) in leaves.iter_mut().enumerate() {
            if flags[i] {
                leaf.best = choose(&leaf.rows, &stats, &questions);
            }
        }
        let mut smallest = 1e20;
        while max_leaves <= 0 || leaves.len() < (max_leaves as usize) {
            let (index, leaf) = leaves
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    a.best
                        .gain
                        .total_cmp(&b.best.gain)
                        .then(a.root.cmp(&b.root))
                        .then_with(|| b.path.cmp(&a.path))
                })
                .unwrap();
            if leaf.best.gain <= thresh {
                break;
            }
            smallest = leaf.best.gain;
            let yes_id = nodes.len();
            let no_id = yes_id + 1;
            let next = leaves.len();
            let leaf = &mut leaves[index];
            let decision = std::mem::take(&mut leaf.best);
            let (yes, no): (Vec<_>, Vec<_>) =
                std::mem::take(&mut leaf.rows).into_iter().partition(|&i| {
                    let v = value(&stats[i].0, decision.key).unwrap();
                    decision.yes.binary_search(&v).is_ok()
                });
            nodes[leaf.node] = Node::Split(decision.key, decision.yes, yes_id, no_id);
            nodes.push(Node::Leaf(index));
            nodes.push(Node::Leaf(next));
            let root = leaf.root;
            let mut no_path = leaf.path.clone();
            no_path.push(1);
            leaf.path.push(0);
            leaf.node = yes_id;
            leaf.best = choose(&yes, &stats, &questions);
            leaf.rows = yes;
            leaves.push(Leaf {
                root,
                path: no_path,
                node: no_id,
                best: choose(&no, &stats, &questions),
                rows: no,
            });
        }
        let mut remap: Vec<_> = (0..leaves.len()).collect();
        let cutoff = if cluster_thresh < 0. {
            smallest
        } else {
            cluster_thresh
        };
        let mut count = leaves.len();
        if cutoff > 0. {
            let (new, n) = cluster(&leaves, &stats, &remap, cutoff, usize::MAX);
            remap = new;
            count -= n;
        }
        if round && count % 8 != 0 && count - count % 8 >= nroots {
            let (new, n) = cluster(&leaves, &stats, &remap, f32::INFINITY, count % 8);
            remap = new;
            count -= n;
        }
        let unique: BTreeSet<_> = remap.iter().copied().collect();
        let numbering: BTreeMap<_, _> = unique
            .into_iter()
            .enumerate()
            .map(|(id, old)| (old, id))
            .collect();
        for v in &mut remap {
            *v = numbering[v];
        }
        let subtrees: Vec<_> = (0..nroots).map(|i| make_map(&nodes, i, &remap)).collect();
        let tree = stub(&roots, center, &mut subtrees.into_iter(), &classes);
        let mut out = Output::new(binary);
        out.token("ContextDependency");
        out.int(width);
        out.int(center);
        out.token("ToPdf");
        tree.write(&mut out);
        out.token("EndContextDependency");
        Ok((out.bytes, count))
    })?;
    Ok((PyBytes::new(py, &bytes), count))
}
