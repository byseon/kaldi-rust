//! Preserve the reference implementation's first match when several normalized
//! subsets differ by less than delta. Equality here is approximate and therefore
//! non-transitive. Its first match depends on bucket links, including rehashes.
use rustfst::StateId;

const NONE: StateId = StateId::MAX;

pub(super) struct Buckets {
    before: Vec<StateId>, // predecessor of each bucket's first node, or NONE
    next: Vec<StateId>,   // node zero is the list head; other nodes are state + 1
    hashes: Vec<u64>,
}

fn capacity(n: usize) -> usize {
    if n.is_power_of_two() {
        return n;
    }
    let mut candidate = n | 1;
    while (3..)
        .step_by(2)
        .take_while(|d| d * d <= candidate)
        .any(|d| candidate.is_multiple_of(d))
    {
        candidate += 2;
    }
    candidate
}

impl Buckets {
    pub(super) fn new(states: usize) -> Self {
        Self {
            before: vec![NONE; capacity(states / 2 + 3)],
            next: vec![0],
            hashes: vec![0],
        }
    }

    fn bucket(&self, hash: u64) -> usize {
        (hash % self.before.len() as u64) as usize
    }

    pub(super) fn candidates(&self, hash: u64) -> impl Iterator<Item = StateId> + '_ {
        let bucket = self.bucket(hash);
        let before = self.before[bucket];
        let node = if before == NONE {
            0
        } else {
            self.next[before as usize]
        };
        std::iter::successors(Some(node), |&i| Some(self.next[i as usize]))
            .take_while(move |&i| i != 0 && self.bucket(self.hashes[i as usize]) == bucket)
            .filter(move |&i| self.hashes[i as usize] == hash)
            .map(|i| i - 1)
    }

    fn grow(&mut self) {
        let old = self.before.len();
        let new = capacity(old * 2 + usize::from(!old.is_power_of_two()));
        self.before = vec![NONE; new];
        let mut previous = self.next[0];
        let mut prior_bucket = self.bucket(self.hashes[previous as usize]);
        self.before[prior_bucket] = 0;
        while self.next[previous as usize] != 0 {
            let node = self.next[previous as usize];
            let bucket = self.bucket(self.hashes[node as usize]);
            if bucket == prior_bucket {
                previous = node;
            } else if self.before[bucket] == NONE {
                self.before[bucket] = previous;
                previous = node;
                prior_bucket = bucket;
            } else {
                let before = self.before[bucket] as usize;
                self.next[previous as usize] = self.next[node as usize];
                self.next[node as usize] = self.next[before];
                self.next[before] = node;
            }
        }
    }

    pub(super) fn insert(&mut self, hash: u64) {
        if self.next.len() > self.before.len() {
            self.grow();
        }
        let node = self.next.len() as StateId;
        let bucket = self.bucket(hash);
        let before = self.before[bucket];
        self.hashes.push(hash);
        if before == NONE {
            let old_head = self.next[0];
            self.next.push(old_head);
            self.next[0] = node;
            self.before[bucket] = 0;
            if old_head != 0 {
                let old_bucket = self.bucket(self.hashes[old_head as usize]);
                self.before[old_bucket] = node;
            }
        } else {
            self.next.push(self.next[before as usize]);
            self.next[before as usize] = node;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growing_table_preserves_reference_order_for_ambiguous_matches() {
        let mut buckets = Buckets::new(4);
        for hash in [0, 5, 0, 3, 0] {
            buckets.insert(hash);
        }
        assert_eq!(buckets.candidates(0).collect::<Vec<_>>(), [4, 2, 0]);
        buckets.insert(11);
        assert_eq!(buckets.candidates(0).collect::<Vec<_>>(), [0, 4, 2]);
    }
}
