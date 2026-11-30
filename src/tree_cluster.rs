//! Top-down clustering of phone groups with the Gaussian ML objective.
use crate::kaldi_random::Random;
use crate::train_graph_model::invalid;
use crate::tree_stats::{GaussianStats, TreeStats};
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashSet};

impl GaussianStats {
    pub(crate) fn zero(&self) -> Self {
        Self {
            weight: 0.,
            first: vec![0.; self.first.len()],
            second: vec![0.; self.second.len()],
            floor: self.floor,
        }
    }
    pub(crate) fn combine(&mut self, other: &Self, sign: f64) {
        self.weight += other.weight * sign;
        for (sum, x) in self.first.iter_mut().zip(&other.first) {
            *sum += x * sign;
        }
        for (sum, x) in self.second.iter_mut().zip(&other.second) {
            *sum += x * sign;
        }
    }
    pub(crate) fn objf(&self) -> f32 {
        if self.weight <= 0. {
            return 0.;
        }
        let mut logdet = 0.;
        let mut ratio = 0.;
        for (&sum, &square) in self.first.iter().zip(&self.second) {
            let mean = sum / self.weight;
            let var = square / self.weight - mean * mean;
            let floored = var.max(self.floor);
            logdet += floored.ln();
            ratio += var / floored;
        }
        (-0.5
            * self.weight
            * (ratio + logdet + self.first.len() as f64 * (2. * std::f64::consts::PI).ln()))
            as f32
    }
    pub(crate) fn combined(&self, other: &Self, sign: f64) -> Self {
        let mut item = self.clone();
        item.combine(other, sign);
        item
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn kmeans(
    groups: &[usize],
    data: &[GaussianStats],
    k: usize,
    tries: usize,
    rng: &mut Random,
) -> (f32, Vec<usize>) {
    let n = groups.len();
    let mut best = f32::NEG_INFINITY;
    let mut chosen = Vec::new();
    for _ in 0..tries {
        let mut skip = 1 + rng.next() % (n - 1);
        while gcd(skip, n) != 1 {
            skip += 1;
        }
        let mut sums = vec![data[0].zero(); k];
        let mut assignments = vec![0; n];
        for count in 0..n {
            let i = (count * skip) % n;
            let c = count % k;
            sums[c].combine(&data[groups[i]], 1.);
            assignments[i] = c;
        }
        let initial = sums.iter().map(GaussianStats::objf).sum::<f32>();
        let mut total = data[0].zero();
        for g in &sums {
            total.combine(g, 1.);
        }
        let mut improvement = initial - total.objf();
        // RefineClusters keeps the nearest five candidates (including the
        // current cluster), recomputing the set after each major iteration.
        for _ in 0..20 {
            let mut candidates = Vec::with_capacity(n);
            for (&index, &current) in groups.iter().zip(&assignments) {
                let point = &data[index];
                let mut others: Vec<_> = (0..k)
                    .filter(|&j| j != current)
                    .map(|j| (sums[j].objf() - sums[j].combined(point, 1.).objf(), j))
                    .collect();
                others.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                candidates.push(
                    others
                        .into_iter()
                        .take(4)
                        .map(|x| x.1)
                        .chain(std::iter::once(current))
                        .collect::<Vec<_>>(),
                );
            }
            let mut gain = 0.;
            for _ in 0..100 {
                let mut moved = false;
                for (i, &index) in groups.iter().enumerate() {
                    let old = assignments[i];
                    let point = &data[index];
                    let minus = sums[old].combined(point, -1.);
                    for &new in &candidates[i] {
                        if old == new {
                            continue;
                        }
                        let plus = sums[new].combined(point, 1.);
                        let diff = plus.objf() + minus.objf() - sums[new].objf() - sums[old].objf();
                        if diff > 0. {
                            sums[old] = minus;
                            sums[new] = plus;
                            assignments[i] = new;
                            gain += diff;
                            moved = true;
                            break;
                        }
                    }
                }
                if !moved {
                    break;
                }
            }
            improvement += gain;
            if gain == 0. {
                break;
            }
        }
        if improvement > best {
            best = improvement;
            chosen = assignments;
        }
    }
    (best, chosen)
}

fn question_sets(sets: &[Vec<i32>], stats: &[GaussianStats], rng: &mut Random) -> Vec<Vec<i32>> {
    let make = |group: Vec<usize>, rng: &mut Random| {
        let (gain, assignment) = if group.len() <= 1 {
            (0., Vec::new())
        } else {
            kmeans(&group, stats, 2, 10, rng)
        };
        (group, gain, assignment)
    };
    let mut leaves = vec![make((0..sets.len()).collect(), rng)];
    let mut output = Vec::new();
    let members = |groups: &[usize]| {
        let mut phones: Vec<i32> = groups
            .iter()
            .flat_map(|&g| sets[g].iter().copied())
            .collect();
        phones.sort_unstable();
        phones
    };
    while let Some((split, _)) = leaves
        .iter()
        .enumerate()
        .filter(|(_, g)| g.1 > 0.)
        .max_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
    {
        let (group, _, assignment) = &leaves[split];
        // The C++ question writer omits the artificial root containing all phones.
        if leaves.len() > 1 {
            output.push(members(group));
        }
        let mut a = Vec::new();
        let mut b = Vec::new();
        for (&g, &idx) in group.iter().zip(assignment) {
            if idx == 0 {
                a.push(g);
            } else {
                b.push(g);
            }
        }
        if a.is_empty() || b.is_empty() {
            leaves[split].1 = 0.;
            continue;
        }
        leaves[split] = make(a, rng);
        leaves.push(make(b, rng));
    }
    output.extend(leaves.iter().rev().map(|(groups, _, _)| members(groups)));
    output.extend_from_slice(sets);
    let mut seen = HashSet::new();
    output.retain(|s| !s.is_empty() && seen.insert(s.clone()));
    output
}

#[pyfunction]
pub(crate) fn cluster_phones(
    py: Python<'_>,
    data: &[u8],
    mut sets: Vec<Vec<i32>>,
    classes: Vec<i32>,
    center: i32,
    k: Option<usize>,
) -> PyResult<Vec<Vec<i32>>> {
    py.detach(|| {
        let objects = TreeStats::from_bytes(data)?;
        let example = objects
            .entries
            .values()
            .next()
            .ok_or_else(|| invalid("empty training statistics"))?;
        if sets.is_empty() || sets.iter().any(Vec::is_empty) || classes.is_empty() {
            return Err(invalid("empty phone sets or pdf classes"));
        }
        let mut seen = HashSet::new();
        for set in &mut sets {
            set.sort_unstable();
            if set.iter().any(|&p| p <= 0 || !seen.insert(p)) {
                return Err(invalid("duplicate or nonpositive phone in phone groups"));
            }
        }
        let mut phones: BTreeMap<i32, GaussianStats> = BTreeMap::new();
        for (event, value) in &objects.entries {
            if event
                .iter()
                .any(|&(key, v)| key == -1 && classes.contains(&v))
            {
                let phone = event
                    .iter()
                    .find(|(key, _)| *key == center)
                    .ok_or_else(|| invalid("missing central phone"))?
                    .1;
                if example.first.len() != value.first.len() {
                    return Err(invalid("inconsistent feature dimensions"));
                }
                phones
                    .entry(phone)
                    .or_insert_with(|| example.zero())
                    .combine(value, 1.);
            }
        }
        let stats: Vec<_> = sets
            .iter()
            .map(|set| {
                let mut sum = example.zero();
                for p in set {
                    if let Some(g) = phones.get(p) {
                        sum.combine(g, 1.);
                    }
                }
                sum
            })
            .collect();
        let mut rng = Random(1);
        if let Some(k) = k {
            if k < 2 || k > sets.len() {
                return Err(invalid("invalid number of k-means classes"));
            }
            let (_, ids) = kmeans(&(0..sets.len()).collect::<Vec<_>>(), &stats, k, 2, &mut rng);
            let mut groups = vec![Vec::new(); k];
            for (set, id) in sets.into_iter().zip(ids) {
                groups[id].extend(set);
            }
            for g in &mut groups {
                g.sort_unstable();
            }
            Ok(groups)
        } else {
            Ok(question_sets(&sets, &stats, &mut rng))
        }
    })
}
