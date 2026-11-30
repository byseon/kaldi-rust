//! Gaussian sufficient statistics keyed by phonetic context and HMM pdf class.
use crate::feature_archive::codec;
use crate::gmm::{put_size, BinaryModel};
use crate::phone_alignment::TransitionModel;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(crate) type Event = Vec<(i32, i32)>;

#[derive(Clone)]
pub(crate) struct GaussianStats {
    pub weight: f64,
    pub first: Vec<f64>,
    pub second: Vec<f64>,
    pub floor: f64,
}

fn invalid(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

#[pyclass]
#[derive(Default)]
pub(crate) struct TreeStats {
    pub entries: BTreeMap<Event, GaussianStats>,
}

fn unsigned(input: &mut BinaryModel<'_>) -> PyResult<usize> {
    input.expect(&[252])?;
    Ok(u32::from_le_bytes(input.take(4)?.try_into().unwrap()) as usize)
}

fn put_unsigned(out: &mut Vec<u8>, n: usize) -> PyResult<()> {
    out.push(252);
    out.extend(u32::try_from(n).map_err(invalid)?.to_le_bytes());
    Ok(())
}

impl TreeStats {
    pub(crate) fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let mut input = BinaryModel(data);
        input.expect(b"\0BBTS ")?;
        let count = unsigned(&mut input)?;
        let mut stats = Self::default();
        for _ in 0..count {
            input.expect(b"EV ")?;
            let length = unsigned(&mut input)?;
            let mut event = Vec::new();
            for _ in 0..length {
                event.push((input.integer()?, input.integer()?));
            }
            if event.windows(2).any(|p| p[0].0 >= p[1].0) {
                return Err(invalid("unsorted tree event keys"));
            }
            input.expect(b"TGCL ")?;
            let weight = input.scalar()?;
            let floor = input.scalar()?;
            let mut moment = input.dense(true)?;
            if moment.len() != 2
                || weight < 0.
                || floor <= 0.
                || !weight.is_finite()
                || !floor.is_finite()
                || moment.iter().flatten().any(|x| !x.is_finite())
            {
                return Err(invalid("invalid Gaussian tree statistics"));
            }
            let second = moment.pop().unwrap();
            let first = moment.pop().unwrap();
            let item = GaussianStats {
                weight,
                floor,
                first,
                second,
            };
            if stats.entries.insert(event, item).is_some() {
                return Err(invalid("duplicate tree event"));
            }
        }
        if !input.0.is_empty() {
            return Err(invalid("trailing bytes after tree statistics"));
        }
        Ok(stats)
    }
}

#[pymethods]
impl TreeStats {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn merge_bytes(&mut self, data: &[u8]) -> PyResult<()> {
        for (event, item) in Self::from_bytes(data)?.entries {
            match self.entries.entry(event) {
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(item);
                }
                std::collections::btree_map::Entry::Occupied(mut e) => {
                    let dest = e.get_mut();
                    if dest.first.len() != item.first.len() {
                        return Err(invalid("mismatched tree statistics dimensions"));
                    }
                    dest.weight += item.weight;
                    for (d, x) in dest.first.iter_mut().zip(item.first) {
                        *d += x;
                    }
                    for (d, x) in dest.second.iter_mut().zip(item.second) {
                        *d += x;
                    }
                }
            }
        }
        Ok(())
    }

    fn bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut out = b"\0BBTS ".to_vec();
        put_unsigned(&mut out, self.entries.len())?;
        for (event, stats) in &self.entries {
            out.extend(b"EV ");
            put_unsigned(&mut out, event.len())?;
            for &(k, v) in event {
                out.push(4);
                out.extend(k.to_le_bytes());
                out.push(4);
                out.extend(v.to_le_bytes());
            }
            out.extend(b"TGCL \x08");
            out.extend(stats.weight.to_le_bytes());
            out.push(8);
            out.extend(stats.floor.to_le_bytes());
            out.extend(b"DM ");
            put_size(&mut out, 2)?;
            put_size(&mut out, stats.first.len())?;
            for x in stats.first.iter().chain(&stats.second) {
                out.extend(x.to_le_bytes());
            }
        }
        Ok(PyBytes::new(py, &out))
    }
}

#[pyclass]
pub(crate) struct TreeStatsOptions {
    width: usize,
    center: usize,
    floor: f64,
    independent: HashSet<i32>,
    mapping: HashMap<usize, i32>,
}

#[pymethods]
impl TreeStatsOptions {
    #[new]
    fn new(
        width: usize,
        center: usize,
        floor: f32,
        independent: HashSet<i32>,
        mapping: HashMap<usize, i32>,
    ) -> PyResult<Self> {
        if center >= width || width > i32::MAX as usize || !floor.is_finite() || floor <= 0. {
            return Err(invalid("invalid context window or variance floor"));
        }
        Ok(Self {
            width,
            center,
            floor: floor.into(),
            independent,
            mapping,
        })
    }

    fn accumulate(
        &self,
        py: Python<'_>,
        stats: &mut TreeStats,
        model: &TransitionModel,
        features: &[u8],
        ids: Vec<usize>,
    ) -> PyResult<bool> {
        py.detach(|| {
            let feats = codec::decode(features).map_err(invalid)?;
            let (segments, valid) = model.segments(&ids)?;
            if !valid || feats.rows != ids.len() {
                return Ok(false);
            }
            let mut phones = Vec::with_capacity(segments.len());
            for &(p, _) in &segments {
                phones.push(if self.mapping.is_empty() {
                    i32::try_from(p).map_err(invalid)?
                } else {
                    *self
                        .mapping
                        .get(&p)
                        .ok_or_else(|| invalid("unmapped phone"))?
                });
            }
            let mut frame = 0;
            for (index, &(_, length)) in segments.iter().enumerate() {
                let mut event = vec![(-1, 0)];
                for j in 0..self.width {
                    if j == self.center || !self.independent.contains(&phones[index]) {
                        let phone = (index + j)
                            .checked_sub(self.center)
                            .and_then(|i| phones.get(i))
                            .copied()
                            .unwrap_or(0);
                        event.push((j as i32, phone));
                    }
                }
                // Frames often stay in the same pdf class across self-loops.
                let mut pos = frame;
                while pos < frame + length {
                    let class = model.transition(ids[pos])?.pdf_class;
                    event[0].1 = class;
                    let slot =
                        stats
                            .entries
                            .entry(event.clone())
                            .or_insert_with(|| GaussianStats {
                                weight: 0.,
                                first: vec![0.; feats.cols],
                                second: vec![0.; feats.cols],
                                floor: self.floor,
                            });
                    if slot.first.len() != feats.cols {
                        return Err(invalid("inconsistent feature dimension"));
                    }
                    loop {
                        slot.weight += 1.;
                        let row = &feats.data[pos * feats.cols..(pos + 1) * feats.cols];
                        for ((sum, square), &x) in
                            slot.first.iter_mut().zip(&mut slot.second).zip(row)
                        {
                            let f = x as f32;
                            *sum += f64::from(f);
                            *square += f64::from(f * f);
                        }
                        pos += 1;
                        if pos == frame + length || model.transition(ids[pos])?.pdf_class != class {
                            break;
                        }
                    }
                }
                frame += length;
            }
            Ok(true)
        })
    }
}
