//! Rust ports of Kaldi nnet3-chain-{copy,shuffle,merge}-egs for alignment-based
//! binary chain examples. Derived from Kaldi, Johns Hopkins University, Daniel
//! Povey and Vimal Manohar. See licenses/Kaldi-COPYING.txt.
mod chunks;
mod codec;
mod compact;
mod generate;
mod merge;
mod precondition;
mod range_fst;
use self::codec::Example;
use crate::feature_archive::codec::decode;
use crate::kaldi_random::Random;
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use std::collections::HashMap;

pub(crate) fn encode_compact_acceptor(
    graph: &rustfst::prelude::VectorFst<rustfst::prelude::TropicalWeight>,
) -> PyResult<Vec<u8>> {
    let packed = compact::Compact::pack(graph)?;
    let mut bytes = Vec::new();
    packed.write(&mut bytes);
    Ok(bytes)
}

#[pyclass]
struct ChainRecord {
    eg: Option<Example>,
}

#[pyfunction]
fn _read_chain_record(stream: &Bound<'_, PyAny>) -> PyResult<ChainRecord> {
    Ok(ChainRecord {
        eg: Some(Example::read(stream)?),
    })
}

fn unpack_record(row: &Bound<'_, PyAny>) -> PyResult<(String, Example)> {
    let (key, handle): (String, Py<ChainRecord>) = row.extract()?;
    let eg = handle
        .borrow_mut(row.py())
        .eg
        .take()
        .ok_or_else(|| invalid("chain record already consumed"))?;
    Ok((key, eg))
}

fn write_eg(write: &Bound<'_, PyAny>, key: &str, eg: &Example) -> PyResult<()> {
    write.call1((key, PyBytes::new(write.py(), &eg.bytes()?)))?;
    Ok(())
}

fn modify(
    eg: &mut Example,
    frame_shift: i32,
    left: i32,
    right: i32,
    scale: f32,
    new_name: Option<&str>,
) -> PyResult<()> {
    if scale != 1. || new_name.is_some() {
        let mut matched = false;
        for sup in &mut eg.outputs {
            if sup.name == "output" {
                matched = true;
                sup.weight *= scale;
                if let Some(name) = new_name {
                    sup.name = name.to_owned();
                }
            }
        }
        if !matched {
            return Err(invalid("no supervision named output"));
        }
    }
    if frame_shift != 0 {
        for io in eg.inputs.iter_mut().filter(|io| io.name != "ivector") {
            for idx in &mut io.indexes {
                idx.t = idx
                    .t
                    .checked_add(frame_shift)
                    .ok_or_else(|| invalid("frame shift overflow"))?;
            }
        }
        for sup in &mut eg.outputs {
            let skip = i64::from(sup.indexes[sup.sequences].t) - i64::from(sup.indexes[0].t);
            let shift = (2 * i64::from(frame_shift) + skip).div_euclid(2 * skip) * skip;
            for idx in &mut sup.indexes {
                idx.t = i32::try_from(i64::from(idx.t) + shift).map_err(invalid)?;
            }
        }
    }
    if left != -1 || right != -1 {
        if eg
            .inputs
            .iter()
            .flat_map(|i| &i.indexes)
            .any(|idx| idx.n != 0)
            || eg.outputs.iter().any(|s| s.sequences != 1)
        {
            return Err(invalid("cannot truncate context of merged chain examples"));
        }
        let sup = eg
            .outputs
            .iter()
            .find(|s| s.name == "output")
            .ok_or_else(|| invalid("no supervision named output"))?;
        let min = if left < 0 {
            i32::MIN
        } else {
            sup.indexes.first().unwrap().t.saturating_sub(left)
        };
        let max = if right < 0 {
            i32::MAX
        } else {
            sup.indexes.last().unwrap().t.saturating_add(right)
        };
        let input = eg
            .inputs
            .iter_mut()
            .find(|io| io.name == "input")
            .ok_or_else(|| invalid("no features named input"))?;
        if input
            .indexes
            .iter()
            .any(|idx| !(min..=max).contains(&idx.t))
        {
            let mut matrix = decode(&input.matrix).map_err(invalid)?;
            let mut data = Vec::new();
            for (idx, row) in input
                .indexes
                .iter()
                .zip(matrix.data.chunks_exact(matrix.cols))
            {
                if (min..=max).contains(&idx.t) {
                    data.extend_from_slice(row);
                }
            }
            input.indexes.retain(|idx| (min..=max).contains(&idx.t));
            matrix.rows = input.indexes.len();
            matrix.data = data;
            if matrix.rows == 0 {
                return Err(invalid("context truncation removed all input frames"));
            }
            input.matrix = matrix.encode(false, false, 1).map_err(invalid)?;
        }
    }
    Ok(())
}

fn with_prob(mut prob: f32, rng: &mut Random) -> bool {
    while prob > 0. && prob * (i32::MAX as f32) < 128. {
        if rng.next() >= i32::MAX as usize / 128 {
            return false;
        }
        prob *= 128.;
    }
    prob == 1. || (prob != 0. && (rng.next() as f32) < (i32::MAX as f32) * prob)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(rows, writers, seed, random, keep, shift, left, right, weights, names))]
fn _chain_copy_egs(
    rows: &Bound<'_, PyAny>,
    writers: Vec<Py<PyAny>>,
    seed: i32,
    random: bool,
    keep: f32,
    shift: i32,
    left: i32,
    right: i32,
    weights: Option<HashMap<String, f32>>,
    names: Option<HashMap<String, String>>,
) -> PyResult<(usize, usize)> {
    if writers.is_empty()
        || !keep.is_finite()
        || !(0. ..=i32::MAX as f32).contains(&keep)
        || left < -1
        || right < -1
    {
        return Err(invalid("invalid copy options"));
    }
    let mut rng = Random(seed as u32);
    let mut read = 0;
    let mut written = 0;
    for row in rows.try_iter()? {
        let (key, mut eg) = unpack_record(&row?)?;
        read += 1;
        let count = keep.floor() as usize + usize::from(with_prob(keep.fract(), &mut rng));
        let scale = match &weights {
            Some(w) => match w.get(&key) {
                Some(v) => *v,
                None => continue,
            },
            None => 1.,
        };
        let name = match &names {
            Some(n) => match n.get(&key) {
                Some(v) => Some(v.as_str()),
                None => continue,
            },
            None => None,
        };
        modify(&mut eg, shift, left, right, scale, name)?;
        for _ in 0..count {
            let index = if random { rng.next() } else { written } % writers.len();
            write_eg(writers[index].bind(rows.py()), &key, &eg)?;
            written += 1;
        }
    }
    Ok((read, written))
}

#[pyfunction]
fn _chain_shuffle_egs(
    rows: &Bound<'_, PyAny>,
    write: &Bound<'_, PyAny>,
    seed: u32,
    buffer: usize,
) -> PyResult<usize> {
    let mut rng = Random(seed);
    let mut pool: Vec<Option<(String, Example)>> = Vec::new();
    pool.try_reserve(buffer).map_err(invalid)?;
    pool.resize_with(buffer, || None);
    let mut count = 0;
    for row in rows.try_iter()? {
        let item = unpack_record(&row?)?;
        if buffer == 0 {
            pool.push(Some(item));
        } else {
            let slot = if buffer == 1 { 0 } else { rng.next() % buffer };
            if let Some((key, eg)) = pool[slot].replace(item) {
                write_eg(write, &key, &eg)?;
            }
        }
        count += 1;
    }
    if buffer == 0 {
        for i in (1..pool.len()).rev() {
            let j = rng.next() % (i + 1);
            pool.swap(i, j);
        }
    }
    for (key, eg) in pool.into_iter().flatten() {
        write_eg(write, &key, &eg)?;
    }
    Ok(count)
}

#[pyfunction]
fn _chain_merge_egs(
    rows: &Bound<'_, PyAny>,
    write: &Bound<'_, PyAny>,
    spec: &str,
    compress: bool,
    multilingual: bool,
) -> PyResult<(usize, usize)> {
    let mut merger = merge::Merger::new(spec, compress, multilingual)?;
    for row in rows.try_iter()? {
        let (key, eg) = unpack_record(&row?)?;
        merger.accept(&key, eg, write)?;
    }
    merger.finish(write)?;
    Ok((merger.written, merger.discarded))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    generate::register(m)?;
    m.add_function(wrap_pyfunction!(precondition::_chain_acc_lda, m)?)?;
    m.add_function(wrap_pyfunction!(_read_chain_record, m)?)?;
    m.add_function(wrap_pyfunction!(_chain_copy_egs, m)?)?;
    m.add_function(wrap_pyfunction!(_chain_shuffle_egs, m)?)?;
    m.add_function(wrap_pyfunction!(_chain_merge_egs, m)?)?;
    Ok(())
}
