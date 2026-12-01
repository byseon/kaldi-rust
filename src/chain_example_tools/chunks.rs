//! Kaldi UtteranceSplitter. Chunk lengths are measured on the input time axis.
use crate::kaldi_random::Random;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use std::collections::BTreeSet;

pub(super) struct Splitter {
    primary: usize,
    overlap: usize,
    max_length: usize,
    splits: Vec<(Vec<usize>, f32)>,
    pub(super) factor: usize,
    pub(super) rng: Random,
}

impl Splitter {
    pub(super) fn new(spec: &str, factor: usize, overlap: usize, seed: i32) -> PyResult<Self> {
        if factor == 0 {
            return Err(invalid("invalid frame subsampling factor"));
        }
        if spec == "-1" {
            return Ok(Self {
                primary: 0,
                overlap,
                max_length: 0,
                splits: vec![],
                factor,
                rng: Random(seed as u32),
            });
        }
        let mut lengths = Vec::new();
        for field in spec.split(',') {
            let n = field.parse::<usize>().map_err(invalid)?;
            if n == 0 || n > i32::MAX as usize || factor > i32::MAX as usize {
                return Err(invalid("invalid --num-frames or frame-subsampling-factor"));
            }
            lengths.push(n.div_ceil(factor) * factor);
        }
        let primary = lengths[0];
        if overlap >= primary {
            return Err(invalid(
                "num-frames-overlap must be less than the primary chunk length",
            ));
        }
        let max_length = 2 * lengths.iter().max().unwrap() + primary;
        let duration = |v: &[usize]| {
            let mut d = v.iter().sum::<usize>() as f32;
            let prop = overlap as f32 / primary as f32;
            for pair in v.windows(2) {
                d -= prop * pair[0].min(pair[1]) as f32;
            }
            d
        };
        let mut unique = BTreeSet::new();
        for a in 0..lengths.len() {
            for b in 0..lengths.len() {
                let mut v = Vec::new();
                if a > 0 {
                    v.push(lengths[a]);
                }
                if b > 0 {
                    v.push(lengths[b]);
                }
                while duration(&v) <= (max_length + primary) as f32 {
                    if !v.is_empty() {
                        unique.insert(v.clone());
                    }
                    v.push(primary);
                    v.sort_unstable();
                }
            }
        }
        let splits = unique
            .into_iter()
            .map(|v| {
                let d = duration(&v);
                (v, d)
            })
            .collect();
        Ok(Self {
            primary,
            overlap,
            max_length,
            splits,
            factor,
            rng: Random(seed as u32),
        })
    }

    pub(super) fn chunks(&mut self, frames: usize) -> Vec<(usize, usize)> {
        if self.primary == 0 {
            return vec![(0, frames)];
        }
        let step = self.primary - self.overlap;
        let extra = frames.saturating_sub(self.max_length).div_ceil(step);
        let length = frames - extra * step;
        let cost = |(v, d): &(Vec<usize>, f32)| {
            if v.iter().any(|&n| n > length) {
                f32::INFINITY
            } else if *d > length as f32 {
                *d - length as f32
            } else {
                2. * (length as f32 - *d)
            }
        };
        let best = self.splits.iter().map(cost).fold(f32::INFINITY, f32::min);
        if best.is_infinite() {
            return vec![];
        }
        let candidates = self
            .splits
            .iter()
            .filter(|s| cost(s) < best + 1.9999)
            .collect::<Vec<_>>();
        let which = if candidates.len() == 1 {
            0
        } else {
            self.rng.next() % candidates.len()
        };
        let mut lengths = candidates[which].0.clone();
        lengths.extend(std::iter::repeat_n(self.primary, extra));
        lengths.sort_unstable();
        if self.rng.next().is_multiple_of(2) {
            lengths.reverse();
        }
        let reduced: Vec<_> = lengths.iter().map(|n| n / self.factor).collect();
        let num = lengths.len();
        let gap = frames.div_ceil(self.factor) as isize - reduced.iter().sum::<usize>() as isize;
        let mut gaps = vec![0isize; num + 1];
        if gap < 0 {
            let overlap = gap.unsigned_abs();
            let mags: Vec<_> = reduced.windows(2).map(|w| w[0].min(w[1])).collect();
            let total = mags.iter().sum::<usize>() as f32;
            let mut used = 0;
            for (i, &mag) in mags.iter().enumerate() {
                // Kaldi truncates the fractional remainder into an int32 before
                // sorting; equal remainders therefore break in index order.
                let n = (overlap as f32 * mag as f32 / total) as usize;
                gaps[i + 1] = -(n as isize);
                used += n;
            }
            for g in &mut gaps[1..1 + overlap - used] {
                *g -= 1;
            }
        } else {
            for (i, g) in gaps.iter_mut().enumerate() {
                *g = gap / (num + 1) as isize + isize::from(i < (gap as usize) % (num + 1));
            }
            for i in (1..gaps.len()).rev() {
                let j = self.rng.next() % (i + 1);
                gaps.swap(i, j);
            }
        }
        let mut t = 0isize;
        lengths
            .into_iter()
            .zip(gaps)
            .map(|(n, g)| {
                t += g * self.factor as isize;
                let start = t as usize;
                t += n as isize;
                (start, n)
            })
            .collect()
    }
}
