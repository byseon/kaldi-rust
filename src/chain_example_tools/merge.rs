//! Port of ExampleMergingConfig and the structure-based ChainExampleMerger.
use super::codec::{Example, Index, Input, Supervision};
use super::compact::Compact;
use crate::feature_archive::codec::{self, Matrix};
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use std::collections::{BTreeMap, VecDeque};

struct Rule {
    size: usize,
    ranges: Vec<(usize, usize)>,
}

impl Rule {
    fn largest(&self, available: usize, ended: bool) -> usize {
        if ended {
            self.ranges
                .iter()
                .filter(|(lo, _)| *lo <= available)
                .map(|(_, hi)| (*hi).min(available))
                .max()
                .unwrap_or(0)
        } else {
            let largest = self.ranges.iter().map(|(_, hi)| *hi).max().unwrap();
            if available >= largest {
                largest
            } else {
                0
            }
        }
    }
}

fn rules(spec: &str) -> PyResult<Vec<Rule>> {
    let mut rules = Vec::new();
    for rule in spec.split('/') {
        let (size, set) = match rule.split_once('=') {
            Some((k, v)) => (k.parse::<usize>().map_err(invalid)?, v),
            None if spec.contains('/') => {
                return Err(invalid("all minibatch rules must specify an example size"))
            }
            None => (0, rule),
        };
        if rules.iter().any(|r: &Rule| r.size == size) {
            return Err(invalid("duplicate example-size rule"));
        }
        let mut ranges = Vec::new();
        for s in set.split(',') {
            let (lo, hi) = s.split_once(':').unwrap_or((s, s));
            let lo = lo.parse::<usize>().map_err(invalid)?;
            let hi = hi.parse::<usize>().map_err(invalid)?;
            if lo == 0 || hi < lo || hi > i32::MAX as usize {
                return Err(invalid("invalid minibatch size"));
            }
            ranges.push((lo, hi));
        }
        rules.push(Rule { size, ranges });
    }
    Ok(rules)
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Shape {
    inputs: Vec<(String, usize, Vec<Index>)>,
    outputs: Vec<(String, Vec<Index>)>,
}

impl Shape {
    fn of(eg: &Example) -> Self {
        Self {
            inputs: eg
                .inputs
                .iter()
                .map(|i| (i.name.clone(), i.cols, i.indexes.clone()))
                .collect(),
            outputs: eg
                .outputs
                .iter()
                .map(|s| (s.name.clone(), s.indexes.clone()))
                .collect(),
        }
    }
    fn max_indexes(&self) -> usize {
        self.inputs
            .iter()
            .map(|(_, _, idx)| idx.len())
            .chain(self.outputs.iter().map(|(_, idx)| idx.len()))
            .max()
            .unwrap()
    }
}

fn merge_inputs(egs: &[Example], compress: bool) -> PyResult<Vec<Input>> {
    let mut out = Vec::new();
    for (i, first) in egs[0].inputs.iter().enumerate() {
        let mut data = Vec::new();
        let mut indexes = Vec::new();
        for (n, eg) in egs.iter().enumerate() {
            let input = &eg.inputs[i];
            let decoded = codec::decode(&input.matrix).map_err(invalid)?;
            data.extend(decoded.data);
            for &idx in &input.indexes {
                if idx.n != 0 {
                    return Err(invalid("merging already-merged chain inputs"));
                }
                indexes.push(Index { n: n as i32, ..idx });
            }
        }
        let matrix = Matrix {
            rows: indexes.len(),
            cols: first.cols,
            data,
        }
        .encode(compress, false, 1)
        .map_err(invalid)?;
        out.push(Input {
            name: first.name.clone(),
            indexes,
            cols: first.cols,
            matrix,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

fn merge(mut egs: Vec<Example>, compress: bool) -> PyResult<Example> {
    let inputs = merge_inputs(&egs, compress)?;
    if egs.len() == 1 {
        return Ok(Example {
            inputs,
            outputs: egs.pop().unwrap().outputs,
        });
    }
    let sequences = egs.len();
    let mut outputs = Vec::new();
    for (i, first) in egs[0].outputs.iter().enumerate() {
        for eg in &egs {
            let sup = &eg.outputs[i];
            if sup.sequences != 1
                || sup.pdfs != first.pdfs
                || sup.weight != first.weight
                || sup.frames != first.frames
                || sup.deriv.len() != first.deriv.len()
                || !sup.alignment.is_empty()
            {
                return Err(invalid(
                    "incompatible supervision dimensions, alignment, weights or sequence count",
                ));
            }
        }
        let fst = Compact::concatenate(egs.iter().map(|eg| &eg.outputs[i].fst), first.pdfs)?;
        let mut indexes = Vec::new();
        let mut deriv = Vec::new();
        for t in 0..first.frames {
            for (n, eg) in egs.iter().enumerate() {
                let sup = &eg.outputs[i];
                indexes.push(Index {
                    n: n as i32,
                    ..sup.indexes[t]
                });
                if !sup.deriv.is_empty() {
                    deriv.push(sup.deriv[t]);
                }
            }
        }
        outputs.push(Supervision {
            name: first.name.clone(),
            indexes,
            weight: first.weight,
            frames: first.frames,
            pdfs: first.pdfs,
            sequences,
            fst,
            alignment: vec![],
            deriv,
        });
    }
    Ok(Example { inputs, outputs })
}

struct Bucket {
    rule: usize,
    egs: VecDeque<Example>,
}
pub(super) struct Merger {
    rules: Vec<Rule>,
    groups: BTreeMap<Shape, Bucket>,
    compress: bool,
    multilingual: bool,
    pub(super) written: usize,
    pub(super) discarded: usize,
}

impl Merger {
    pub(super) fn new(spec: &str, compress: bool, multilingual: bool) -> PyResult<Self> {
        Ok(Self {
            rules: rules(spec)?,
            groups: BTreeMap::new(),
            compress,
            multilingual,
            written: 0,
            discarded: 0,
        })
    }

    fn write(&mut self, egs: Vec<Example>, write: &Bound<'_, PyAny>) -> PyResult<()> {
        let count = egs.len();
        let eg = merge(egs, self.compress)?;
        let mut key = format!("merged-{}-{count}", self.written);
        if self.multilingual {
            key.push_str("?lang=");
            key.push_str(eg.outputs[0].name.strip_prefix("output-").unwrap());
        }
        super::write_eg(write, &key, &eg)?;
        self.written += 1;
        Ok(())
    }

    pub(super) fn accept(
        &mut self,
        key: &str,
        mut eg: Example,
        write: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if self.multilingual {
            let lang = key
                .rsplit_once('?')
                .and_then(|(_, args)| args.split('&').find_map(|s| s.strip_prefix("lang=")))
                .unwrap_or("");
            eg.outputs[0].name = format!("output-{lang}");
        }
        let shape = Shape::of(&eg);
        let size = shape.max_indexes();
        let rule = self
            .rules
            .iter()
            .enumerate()
            .min_by_key(|(_, r)| r.size.abs_diff(size))
            .unwrap()
            .0;
        let bucket = self.groups.entry(shape).or_insert_with(|| Bucket {
            rule,
            egs: VecDeque::new(),
        });
        bucket.egs.push_back(eg);
        let count = self.rules[rule].largest(bucket.egs.len(), false);
        if count > 0 {
            let batch = bucket.egs.drain(..count).collect();
            self.write(batch, write)?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self, write: &Bound<'_, PyAny>) -> PyResult<()> {
        for mut bucket in std::mem::take(&mut self.groups).into_values() {
            loop {
                let count = self.rules[bucket.rule].largest(bucket.egs.len(), true);
                if count == 0 {
                    break;
                }
                self.write(bucket.egs.drain(..count).collect(), write)?;
            }
            self.discarded += bucket.egs.len();
        }
        Ok(())
    }
}
