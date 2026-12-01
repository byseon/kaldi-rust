//! Kaldi nnet3-chain-get-egs for alignment-constrained supervision.
use super::chunks::Splitter;
use super::codec::{Example, Index, Input, Reader, Supervision};
use super::compact::Compact;
use super::range_fst::{frame_range, normalize, state_times, Fst};
use crate::feature_archive::codec::{self, Header, Matrix};
use crate::fst_tools::load_vector;
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use rustfst::prelude::*;

#[pyclass]
struct UtteranceSupervision {
    value: Supervision,
}
#[pyfunction]
fn _read_utterance_supervision(stream: &Bound<'_, PyAny>) -> PyResult<UtteranceSupervision> {
    let read = stream.getattr("read")?;
    let r = Reader(&read);
    r.expect(b"\0B")?;
    let value = Supervision::read_body(&r)?;
    if value.sequences != 1 {
        return Err(invalid("expected single utterance supervision"));
    }
    Ok(UtteranceSupervision { value })
}

fn matrix_rows(object: &[u8], start: i64, rows: usize, compress: bool) -> PyResult<Vec<u8>> {
    let h = Header::parse(object).map_err(invalid)?;
    if h.rows == 0 || h.header_size + h.payload_size != object.len() || rows > i32::MAX as usize {
        return Err(invalid("invalid feature matrix or chunk dimensions"));
    }
    let selected = (0..rows).map(|i| (start + i as i64).clamp(0, h.rows as i64 - 1) as usize);
    if object.starts_with(b"\0BCM") {
        let mut out = object[..h.header_size].to_vec();
        let dim_offset = h.header_size - 8;
        out[dim_offset..dim_offset + 4].copy_from_slice(&(rows as i32).to_le_bytes());
        let payload = &object[h.header_size..];
        if object.starts_with(b"\0BCM ") {
            let (headers, values) = payload.split_at(8 * h.cols);
            out.extend(headers);
            for col in values.chunks_exact(h.rows) {
                out.extend(selected.clone().map(|r| col[r]));
            }
            return if rows < 8 {
                codec::decode(&out)
                    .map_err(invalid)?
                    .encode(true, false, 3)
                    .map_err(invalid)
            } else {
                Ok(out)
            };
        }
        let width = if object.starts_with(b"\0BCM2 ") { 2 } else { 1 };
        let stride = h.cols * width;
        for r in selected {
            out.extend(&payload[r * stride..(r + 1) * stride]);
        }
        Ok(out)
    } else {
        let full = codec::decode(object).map_err(invalid)?;
        let data = selected
            .flat_map(|r| full.data[r * h.cols..(r + 1) * h.cols].iter().copied())
            .collect();
        Matrix {
            data,
            rows,
            cols: h.cols,
        }
        .encode(compress, false, 1)
        .map_err(invalid)
    }
}

fn indexes(start: i32, step: i32, len: usize) -> PyResult<Vec<Index>> {
    (0..len)
        .map(|i| {
            Ok(Index {
                t: i32::try_from(i64::from(start) + i64::from(step) * i as i64).map_err(invalid)?,
                n: 0,
                x: 0,
            })
        })
        .collect()
}

#[pyclass]
struct ChainExampleGenerator {
    splitter: Splitter,
    norm: Option<Fst>,
    left: i32,
    right: i32,
    initial: i32,
    final_context: i32,
    compress: bool,
    long_keys: bool,
}

#[pymethods]
impl ChainExampleGenerator {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        spec: &str,
        factor: usize,
        overlap: usize,
        seed: i32,
        left: i32,
        right: i32,
        initial: i32,
        final_context: i32,
        compress: bool,
        long_keys: bool,
        normalizer: &[u8],
        norm_scale: f32,
    ) -> PyResult<Self> {
        if left < 0
            || right < 0
            || initial < -1
            || final_context < -1
            || !norm_scale.is_finite()
            || norm_scale <= 0.
        {
            return Err(invalid("invalid context or normalization scale"));
        }
        let norm = if normalizer.is_empty() {
            None
        } else {
            let (mut fst, _) = load_vector(normalizer)?;
            if fst.start().is_none() {
                return Err(invalid("empty normalization FST"));
            }
            if norm_scale != 1. {
                for s in fst.states_range() {
                    for mut arc in fst.pop_trs(s).map_err(invalid)? {
                        arc.weight = TropicalWeight::new(*arc.weight.value() * norm_scale);
                        fst.add_tr(s, arc).map_err(invalid)?;
                    }
                    if let Some(f) = fst.final_weight(s).map_err(invalid)? {
                        fst.set_final(s, f.value() * norm_scale).map_err(invalid)?;
                    }
                }
            }
            tr_sort(&mut fst, ILabelCompare {});
            Some(fst)
        };
        Ok(Self {
            splitter: Splitter::new(spec, factor, overlap, seed)?,
            norm,
            left,
            right,
            initial,
            final_context,
            compress,
            long_keys,
        })
    }

    #[pyo3(signature=(utt, features, supervision, ivectors, period, weights, length_tolerance, supervision_tolerance, write))]
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &mut self,
        utt: &str,
        features: &[u8],
        supervision: &UtteranceSupervision,
        ivectors: Option<&[u8]>,
        period: usize,
        weights: Option<Vec<f32>>,
        length_tolerance: usize,
        supervision_tolerance: usize,
        write: &Bound<'_, PyAny>,
    ) -> PyResult<(usize, usize, usize, usize)> {
        let sup = &supervision.value;
        let header = Header::parse(features).map_err(invalid)?;
        let factor = self.splitter.factor;
        let mut nframes = header.rows;
        if period == 0 {
            return Err(invalid("ivector period must be positive"));
        }
        let ivec = ivectors.map(codec::decode).transpose().map_err(invalid)?;
        if nframes == 0
            || nframes.div_ceil(factor).abs_diff(sup.frames) > supervision_tolerance
            || weights
                .as_ref()
                .is_some_and(|w| w.len().abs_diff(sup.frames) > supervision_tolerance)
            || ivec.as_ref().is_some_and(|v| {
                v.rows == 0 || v.rows.saturating_mul(period).abs_diff(nframes) > length_tolerance
            })
        {
            return Ok((0, 0, 0, 0));
        }
        nframes = nframes.min(sup.frames * factor);
        let chunks = self.splitter.chunks(nframes);
        let mut coverage = vec![0usize; sup.frames];
        for &(first, len) in &chunks {
            let count = len / factor;
            if count < 2 || first / factor + count > sup.frames {
                return Err(invalid(
                    "chunk output frame count must be at least two and fit the supervision",
                ));
            }
            for c in &mut coverage[first / factor..first / factor + count] {
                *c += 1;
            }
        }
        let graph = sup.fst.unpack(sup.pdfs)?;
        let times = state_times(&graph, sup.frames)?;
        let mut normalization_failures = 0;
        for (c, &(start, len)) in chunks.iter().enumerate() {
            let left = if c == 0 && self.initial >= 0 {
                self.initial
            } else {
                self.left
            };
            let right = if c + 1 == chunks.len() && self.final_context >= 0 {
                self.final_context
            } else {
                self.right
            };
            let first = start / factor;
            let count = len / factor;
            let range = frame_range(&graph, &times, first, count)?;
            let result = if let Some(norm) = &self.norm {
                match normalize(&range, norm)? {
                    Some(g) => g,
                    None => {
                        normalization_failures += 1;
                        range
                    }
                }
            } else {
                range
            };
            let output = Supervision {
                name: "output".into(),
                indexes: indexes(0, factor as i32, count)?,
                weight: sup.weight,
                sequences: 1,
                frames: count,
                pdfs: sup.pdfs,
                fst: Compact::pack(&result)?,
                alignment: vec![],
                deriv: (first..first + count)
                    .map(|t| {
                        let w = weights
                            .as_ref()
                            .map_or(1., |v| v.get(t).copied().unwrap_or(0.));
                        w / coverage[t] as f32
                    })
                    .collect(),
            };
            // Kaldi's NnetChainSupervision::Swap samples whether to check its dimensions.
            self.splitter.rng.next();
            let offset = start as i64 - i64::from(left);
            let total = len + left as usize + right as usize;
            let mut inputs = vec![Input {
                name: "input".into(),
                indexes: indexes(-left, 1, total)?,
                cols: header.cols,
                matrix: matrix_rows(features, offset, total, self.compress)?,
            }];
            if let Some(v) = &ivec {
                let frame = offset
                    + if nframes > 1 {
                        (self.splitter.rng.next() % nframes) as i64
                    } else {
                        0
                    };
                let r = (frame / (period as i64)).clamp(0, v.rows as i64 - 1) as usize;
                let data = v.data[r * v.cols..(r + 1) * v.cols].to_vec();
                inputs.push(Input {
                    name: "ivector".into(),
                    indexes: indexes(0, 1, 1)?,
                    cols: v.cols,
                    matrix: Matrix {
                        rows: 1,
                        cols: v.cols,
                        data,
                    }
                    .encode(self.compress, false, 1)
                    .map_err(invalid)?,
                });
            }
            let key = if self.long_keys {
                format!("{utt}-{start}-{left}-{len}-{right}-v1")
            } else {
                format!("{utt}-{start}")
            };
            let bytes = Example {
                inputs,
                outputs: vec![output],
            }
            .bytes()?;
            write.call1((key, PyBytes::new(write.py(), &bytes)))?;
        }
        Ok((
            chunks.len(),
            nframes,
            chunks.iter().map(|(_, len)| len).sum(),
            normalization_failures,
        ))
    }
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ChainExampleGenerator>()?;
    m.add_function(wrap_pyfunction!(_read_utterance_supervision, m)?)?;
    Ok(())
}
