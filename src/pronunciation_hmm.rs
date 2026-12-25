//! Expand a fixed pronunciation using its own MFA tree, trained transitions and GMMs.
//! The caller assigns global graph labels; pdf IDs here are always model-local.
use crate::gmm::{BinaryModel, DecoderFrame, DiagGmm};
use crate::train_graph_model::{Topology, Tree};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

// source, destination, phone position, emitting pdf (-1 for epsilon), log transition
type PhoneArc = (usize, usize, usize, i64, f64);

#[pyclass(frozen, name = "_PronunciationHmm")]
pub(crate) struct PronunciationHmm {
    tree: Tree,
    topology: Topology,
    probabilities: Vec<f64>,
    first_id: HashMap<(usize, usize, usize, usize), usize>,
    pdfs: Vec<DiagGmm>,
}

#[pymethods]
impl PronunciationHmm {
    #[new]
    fn new(tree: &[u8], model: &[u8]) -> PyResult<Self> {
        let tree = Tree::read(tree)?;
        if tree.central > 1 || tree.width - tree.central - 1 > 1 {
            return Err(PyValueError::new_err(
                "expected a monophone, biphone or triphone tree",
            ));
        }
        let mut reader = BinaryModel(model);
        reader.expect(b"\0B")?;
        let (topology, probabilities, _) = Topology::read(&mut reader)?;
        let pdfs = reader.pdfs()?;
        let mut first_id = HashMap::new();
        let mut next = 1;
        for &tuple @ (phone, state, fwd, slf) in &topology.tuples {
            let spec = topology
                .entry(phone)?
                .get(state)
                .ok_or_else(|| PyValueError::new_err("invalid transition state"))?;
            if fwd >= pdfs.len() || slf >= pdfs.len() || first_id.insert(tuple, next).is_some() {
                return Err(PyValueError::new_err("invalid transition tuple"));
            }
            next += spec.arcs.len();
        }
        if next != probabilities.len()
            || probabilities[1..].iter().any(|p| !p.is_finite() || *p > 0.)
        {
            return Err(PyValueError::new_err("invalid transition probabilities"));
        }
        Ok(Self {
            tree,
            topology,
            probabilities,
            first_id,
            pdfs,
        })
    }

    fn compile(&self, phones: Vec<u32>, left: u32, right: u32) -> PyResult<(usize, Vec<PhoneArc>)> {
        if phones.is_empty() {
            return Err(PyValueError::new_err("empty pronunciation"));
        }
        let mut context = vec![left; self.tree.central];
        context.extend_from_slice(&phones);
        context.resize(phones.len() + self.tree.width - 1, right);
        let mut arcs = Vec::new();
        let mut base = 0;
        for (pos, &phone) in phones.iter().enumerate() {
            let window = &context[pos..pos + self.tree.width];
            let entry = self.topology.entry(phone as usize)?;
            for (state, spec) in entry.iter().enumerate() {
                let ids = if spec.forward < 0 {
                    None
                } else {
                    let fwd = self.tree.pdf(window, spec.forward)?;
                    let slf = self.tree.pdf(window, spec.looping)?;
                    let first = self
                        .first_id
                        .get(&(phone as usize, state, fwd, slf))
                        .ok_or_else(|| {
                            PyValueError::new_err("missing context-dependent HMM state")
                        })?;
                    Some((*first, fwd, slf))
                };
                for (i, &(dest, prob)) in spec.arcs.iter().enumerate() {
                    let (pdf, logp) = match ids {
                        Some((first, fwd, slf)) => (
                            if dest == state { slf } else { fwd } as i64,
                            self.probabilities[first + i],
                        ),
                        None if dest > state => (-1, f64::from(prob).ln()),
                        None => {
                            return Err(PyValueError::new_err(
                                "expected forward non-emitting HMM transitions",
                            ))
                        }
                    };
                    arcs.push((base + state, base + dest, pos, pdf, logp));
                }
            }
            // The final non-emitting state is the next phone's entry.
            base += entry.len() - 1;
        }
        Ok((base, arcs))
    }

    fn scores(
        &self,
        py: Python<'_>,
        features: Vec<Vec<f64>>,
        pdf_ids: Vec<usize>,
    ) -> PyResult<Vec<Vec<f32>>> {
        py.detach(|| {
            let pdfs = pdf_ids
                .iter()
                .map(|&id| {
                    self.pdfs
                        .get(id)
                        .ok_or_else(|| PyValueError::new_err("invalid acoustic pdf"))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let mut frame = DecoderFrame::default();
            let mut scratch = Vec::new();
            features
                .iter()
                .map(|row| {
                    frame.set(row)?;
                    pdfs.iter()
                        .map(|pdf| pdf.decoder_score(&frame, &mut scratch, -1.))
                        .collect()
                })
                .collect()
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn align_frames(
        &self,
        py: Python<'_>,
        features: Vec<Vec<f32>>,
        pdf_ids: Vec<usize>,
        fst: String,
        transitions: Vec<usize>,
        scale: f64,
        threads: usize,
    ) -> PyResult<(Vec<usize>, f64)> {
        py.detach(|| self.align_rows(&features, pdf_ids, fst, transitions, scale, threads))
    }

    // Immutable bytes stay alive for the entire detached call. Neither NumPy
    // mutations nor non-contiguous strides can affect a running alignment.
    #[allow(clippy::too_many_arguments)]
    fn align_buffer(
        &self,
        py: Python<'_>,
        features: &[u8],
        dim: usize,
        pdf_ids: Vec<usize>,
        fst: String,
        transitions: Vec<usize>,
        scale: f64,
        threads: usize,
    ) -> PyResult<(Vec<usize>, f64)> {
        py.detach(|| {
            if dim == 0
                || features.is_empty()
                || features.len() % 4 != 0
                || (features.len() / 4) % dim != 0
            {
                return Err(PyValueError::new_err(
                    "invalid float32 feature buffer shape",
                ));
            }
            // Python bytes generally provide aligned storage, but do not require it.
            let aligned;
            let flat: &[f32] = match bytemuck::try_cast_slice(features) {
                Ok(values) => values,
                Err(_) => {
                    aligned = features
                        .chunks_exact(4)
                        .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    &aligned
                }
            };
            let rows: Vec<_> = flat.chunks_exact(dim).collect();
            self.align_rows(&rows, pdf_ids, fst, transitions, scale, threads)
        })
    }
}

impl PronunciationHmm {
    fn align_rows<R: AsRef<[f32]> + Sync>(
        &self,
        features: &[R],
        pdf_ids: Vec<usize>,
        fst: String,
        transitions: Vec<usize>,
        scale: f64,
        threads: usize,
    ) -> PyResult<(Vec<usize>, f64)> {
        if !(1..=32).contains(&threads) || features.is_empty() || !scale.is_finite() || scale <= 0.0
        {
            return Err(PyValueError::new_err(
                "invalid thread count, features or acoustic scale",
            ));
        }
        if transitions.iter().any(|&p| p >= pdf_ids.len()) {
            return Err(PyValueError::new_err("invalid acoustic column"));
        }
        let states =
            crate::viterbi::graph(&fst, &transitions, None).map_err(PyValueError::new_err)?;
        let pdfs = pdf_ids
            .iter()
            .map(|&id| {
                self.pdfs
                    .get(id)
                    .ok_or_else(|| PyValueError::new_err("invalid acoustic pdf"))
            })
            .collect::<PyResult<Vec<_>>>()?;
        // Preserve the minimum 64 frames per worker without limiting
        // callers to four threads for longer utterances.
        let tile = 256.max(64 * threads);
        crate::viterbi::align_tiles(&states, features.len(), scale, tile, |start, rows| {
            let features = &features[start..start + rows.len()];
            let chunk = features.len().div_ceil(threads).max(64);
            std::thread::scope(|scope| -> PyResult<()> {
                let mut blocks = features.chunks(chunk).zip(rows.chunks_mut(chunk));
                let (first, out) = blocks.next().unwrap();
                let mut handles = Vec::new();
                let pdfs = &pdfs;
                for (block, dst) in blocks {
                    handles.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || score_block(block, pdfs, dst))?,
                    );
                }
                let first_result = score_block(first, pdfs, out);
                for handle in handles {
                    handle.join().map_err(|_| {
                        pyo3::exceptions::PyRuntimeError::new_err("acoustic worker panicked")
                    })??;
                }
                first_result
            })
        })
    }
}

// Reuse Gaussian parameters across a small tile of frames. Each worker owns
// its output rows and scratch buffers, preserving each frame's reduction order.
fn score_block<R: AsRef<[f32]>>(
    features: &[R],
    pdfs: &[&DiagGmm],
    out: &mut [Vec<f32>],
) -> PyResult<()> {
    let mut frames: Vec<_> = (0..32).map(|_| DecoderFrame::default()).collect();
    let mut scratch = Vec::new();
    for (chunk, rows) in features.chunks(32).zip(out.chunks_mut(32)) {
        for (frame, input) in frames.iter_mut().zip(chunk) {
            frame.set(input.as_ref())?;
        }
        for row in rows.iter_mut() {
            row.clear();
            row.reserve(pdfs.len());
        }
        for pdf in pdfs {
            for (frame, row) in frames.iter().zip(rows.iter_mut()) {
                row.push(pdf.decoder_score(frame, &mut scratch, -1.)?);
            }
        }
    }
    Ok(())
}
