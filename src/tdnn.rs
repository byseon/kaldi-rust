//! Training of a single spliced affine-ReLU hidden layer and affine pdf scores.
use crate::chain_objective::{lf_mmi, ChainGraph};
use crate::kaldi_random::Random;
use nalgebra::{DMatrix, DVector};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use training_device::{add_weight_gradient, GpuBackend};

/// Frame-synchronous, pdf-labelled weighted graph. Weights are natural logarithms.
/// Arc tuples are (source, destination, zero-based pdf, log weight).
#[pyclass(name = "ChainGraph", module = "kaldi_rust._native", frozen)]
pub(crate) struct PyChainGraph(pub(crate) ChainGraph);

#[pymethods]
impl PyChainGraph {
    #[new]
    fn new(
        num_states: usize,
        num_pdfs: usize,
        arcs: Vec<(usize, usize, usize, f64)>,
        initial: Vec<f64>,
        finals: Vec<f64>,
    ) -> PyResult<Self> {
        ChainGraph::new(num_states, num_pdfs, arcs, initial, finals)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    fn time_synchronous(
        num_states: usize,
        num_pdfs: usize,
        arcs: Vec<(usize, usize, usize, f64)>,
        initial: Vec<f64>,
        finals: Vec<f64>,
        state_times: Vec<usize>,
    ) -> PyResult<Self> {
        ChainGraph::time_synchronous(num_states, num_pdfs, arcs, initial, finals, state_times)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    /// Return total log mass and frame-major pdf occupancies for flat input scores.
    fn forward_backward(
        &self,
        py: Python<'_>,
        scores: Vec<f64>,
        frames: usize,
    ) -> PyResult<(f64, Vec<f64>)> {
        py.detach(|| self.0.forward_backward(&scores, frames))
            .map_err(PyValueError::new_err)
    }

    /// Log mass of paths emitting exactly these pdf labels, without leakage.
    fn alignment_log_mass(&self, py: Python<'_>, labels: Vec<usize>) -> PyResult<f64> {
        py.detach(|| self.0.alignment_log_mass(&labels))
            .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    fn linear(num_pdfs: usize, labels: Vec<usize>) -> PyResult<Self> {
        ChainGraph::linear(num_pdfs, &labels)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    /// Use Kaldi's chain denominator initialization, unit final weights and optional leak.
    #[staticmethod]
    #[pyo3(signature = (num_states, num_pdfs, arcs, start, fst_finals, leaky_hmm_coefficient=0.0))]
    fn kaldi_denominator(
        num_states: usize,
        num_pdfs: usize,
        arcs: Vec<(usize, usize, usize, f64)>,
        start: usize,
        fst_finals: Vec<f64>,
        leaky_hmm_coefficient: f64,
    ) -> PyResult<Self> {
        ChainGraph::kaldi_denominator(
            num_states,
            num_pdfs,
            arcs,
            start,
            fst_finals,
            leaky_hmm_coefficient,
        )
        .map(Self)
        .map_err(PyValueError::new_err)
    }
}

struct Affine {
    weights: DMatrix<f64>,
    bias: DVector<f64>,
    learning_rate: f64,
}

impl Affine {
    fn new(input: usize, output: usize, rng: &mut Random) -> Result<Self, String> {
        let elements = checked_elements(input, output)?;
        let mut data = Vec::new();
        data.try_reserve_exact(elements)
            .map_err(|e| e.to_string())?;
        let scale = (6.0 / (input + output) as f64).sqrt();
        data.resize_with(elements, || (2.0 * f64::from(rng.uniform()) - 1.0) * scale);
        Ok(Self {
            weights: DMatrix::from_vec(output, input, data),
            bias: DVector::zeros(output),
            learning_rate: 0.001,
        })
    }

    // Each column is one frame, so as_slice() is already in frame-major order.
    fn forward(&self, x: &DMatrix<f64>, gpu: Option<&GpuBackend>) -> Result<DMatrix<f64>, String> {
        let mut y = match gpu {
            Some(gpu) => gpu.product(&self.weights, false, x, false)?,
            None => &self.weights * x,
        };
        for mut column in y.column_iter_mut() {
            column += &self.bias;
        }
        Ok(y)
    }

    fn updated(
        &self,
        input: &DMatrix<f64>,
        derivative: &DMatrix<f64>,
        step: f64,
        gpu: Option<&GpuBackend>,
    ) -> Result<Self, String> {
        let mut weights = self.weights.clone();
        add_weight_gradient(&mut weights, input, derivative, step, gpu)?;
        let bias = &self.bias + derivative.column_sum() * step;
        if !weights.iter().chain(bias.iter()).all(|x| x.is_finite()) {
            return Err("non-finite TDNN parameter update".into());
        }
        Ok(Self {
            weights,
            bias,
            learning_rate: self.learning_rate,
        })
    }
}

fn checked_elements(rows: usize, cols: usize) -> Result<usize, String> {
    rows.checked_mul(cols)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| "TDNN matrix dimensions are too large".into())
}

/// A spliced affine-ReLU-affine network for utterance-level LF-MMI training.
/// Offsets index input frames relative to each output frame, replicating the
/// first and last frames as needed at utterance boundaries.
#[pyclass(module = "kaldi_rust._native")]
pub(crate) struct ChainTdnn {
    #[pyo3(get)]
    input_dim: usize,
    #[pyo3(get)]
    offsets: Vec<i32>,
    hidden: Affine,
    output: Affine,
    #[pyo3(get)]
    output_name: String,
    layout: raw::Layout,
    relu_stats: raw::ReluStats,
    gpu: Option<GpuBackend>,
}

struct Activations {
    spliced: DMatrix<f64>,
    hidden: DMatrix<f64>,
    scores: DMatrix<f64>,
}

#[derive(Clone, Copy)]
struct FrameSupervision<'a> {
    output_rows: Option<&'a [usize]>,
    deriv_weights: &'a [f64],
    weight: f64,
}

impl FrameSupervision<'_> {
    const ALL: Self = Self {
        output_rows: None,
        deriv_weights: &[],
        weight: 1.0,
    };
}

impl ChainTdnn {
    fn parse_model(bytes: &[u8]) -> PyResult<Self> {
        if bytes.starts_with(b"\0B") {
            Self::parse_binary(bytes)
        } else {
            let text = std::str::from_utf8(bytes)
                .map_err(|_| PyValueError::new_err("invalid nnet3 text data"))?;
            Self::parse(text).map_err(PyValueError::new_err)
        }
    }

    fn initialize(
        input_dim: usize,
        hidden_dim: usize,
        num_pdfs: usize,
        offsets: Vec<i32>,
        seed: u32,
    ) -> Result<Self, String> {
        let width = input_dim
            .checked_mul(offsets.len())
            .ok_or("spliced dimension overflow")?;
        if [width, hidden_dim, num_pdfs]
            .iter()
            .any(|&n| n == 0 || n > i32::MAX as usize)
        {
            return Err(
                "input, spliced, hidden and output dimensions must be positive int32 values".into(),
            );
        }
        let mut rng = Random(seed);
        Ok(Self {
            input_dim,
            offsets,
            hidden: Affine::new(width, hidden_dim, &mut rng)?,
            output: Affine::new(hidden_dim, num_pdfs, &mut rng)?,
            output_name: "output".to_string(),
            layout: raw::Layout::default(),
            relu_stats: raw::ReluStats::default(),
            gpu: None,
        })
    }

    fn forward(
        &self,
        features: &[Vec<f64>],
        output_rows: Option<&[usize]>,
    ) -> Result<Activations, String> {
        self.check_features(features)?;
        match output_rows {
            Some(rows) => self.forward_at(features, rows.iter().copied(), false),
            None => self.forward_at(features, 0..features.len(), true),
        }
    }

    pub(crate) fn compute_scores(
        &self,
        features: &[Vec<f64>],
        subsampling: usize,
        frames_per_chunk: usize,
        acoustic_scale: f32,
        apply_exp: bool,
        priors: &[f32],
    ) -> Result<Vec<Vec<f32>>, String> {
        if self.output_name != "output" {
            return Err("nnet3-compute requires a node named output".into());
        }
        if subsampling == 0 || frames_per_chunk == 0 || !acoustic_scale.is_finite() {
            return Err("expected positive frame counts and a finite acoustic scale".into());
        }
        self.check_features(features)?;
        if (!priors.is_empty() && priors.len() != self.num_pdfs())
            || priors.iter().any(|p| !p.is_finite() || *p < 0.)
        {
            return Err("invalid acoustic prior vector".into());
        }
        let log_priors: Vec<_> = priors.iter().copied().map(f32::ln).collect();
        let output_frames = features.len().div_ceil(subsampling);
        let chunk = frames_per_chunk.div_ceil(subsampling);
        let mut output = Vec::with_capacity(output_frames);
        for start in (0..output_frames).step_by(chunk) {
            let end = start.saturating_add(chunk).min(output_frames);
            let centers = (start..end).map(|i| i * subsampling);
            let activations = self.forward_at(features, centers, true)?;
            for row in activations.scores.column_iter() {
                output.push(
                    row.iter()
                        .enumerate()
                        .map(|(pdf, &score)| {
                            let value = (score as f32 - log_priors.get(pdf).copied().unwrap_or(0.))
                                * acoustic_scale;
                            if apply_exp {
                                value.exp()
                            } else {
                                value
                            }
                        })
                        .collect(),
                );
            }
        }
        Ok(output)
    }

    fn check_features(&self, features: &[Vec<f64>]) -> Result<(), String> {
        if features.is_empty()
            || features
                .iter()
                .any(|r| r.len() != self.input_dim || !r.iter().all(|x| x.is_finite()))
        {
            return Err(format!(
                "expected at least one feature frame with {} finite values per frame",
                self.input_dim
            ));
        }
        Ok(())
    }

    fn forward_at(
        &self,
        features: &[Vec<f64>],
        centers: impl ExactSizeIterator<Item = usize>,
        pad_edges: bool,
    ) -> Result<Activations, String> {
        let frames = centers.len();
        if frames == 0 {
            return Err("expected at least one output frame".into());
        }
        let width = self.hidden.weights.ncols();
        checked_elements(width, frames)?;
        checked_elements(self.hidden_dim(), frames)?;
        checked_elements(self.num_pdfs(), frames)?;
        let mut spliced = DMatrix::zeros(width, frames);
        for (frame, center) in spliced.as_mut_slice().chunks_exact_mut(width).zip(centers) {
            if center >= features.len() {
                return Err("output row is outside the input features".into());
            }
            for (block, &offset) in frame.chunks_exact_mut(self.input_dim).zip(&self.offsets) {
                let source = if !pad_edges {
                    center
                        .checked_add_signed(offset as isize)
                        .filter(|&i| i < features.len())
                        .ok_or("chain example lacks the TDNN input context for an output row")?
                } else {
                    center
                        .saturating_add_signed(offset as isize)
                        .min(features.len() - 1)
                };
                block.copy_from_slice(&features[source]);
            }
        }
        let mut hidden = self.hidden.forward(&spliced, self.gpu.as_ref())?;
        if !hidden.iter().all(|x| x.is_finite()) {
            return Err("non-finite TDNN hidden activation".into());
        }
        hidden.apply(|x| *x = x.max(0.0));
        let scores = self.output.forward(&hidden, self.gpu.as_ref())?;
        if !scores.iter().all(|x| x.is_finite()) {
            return Err("non-finite TDNN output".into());
        }
        Ok(Activations {
            spliced,
            hidden,
            scores,
        })
    }

    fn evaluate(
        &self,
        features: &[Vec<f64>],
        numerator: &ChainGraph,
        denominator: &ChainGraph,
        supervision: FrameSupervision<'_>,
    ) -> Result<(Activations, f64, Vec<f64>), String> {
        if numerator.num_pdfs() != self.num_pdfs() || denominator.num_pdfs() != self.num_pdfs() {
            return Err("graph pdf dimension does not match TDNN output dimension".into());
        }
        if !supervision.weight.is_finite() || supervision.weight <= 0.0 {
            return Err("supervision weight must be finite and positive".into());
        }
        let forward = self.forward(features, supervision.output_rows)?;
        let frames = forward.scores.ncols();
        let (objective, gradient) =
            lf_mmi(numerator, denominator, forward.scores.as_slice(), frames)?;
        let weighted_mean = (objective / frames as f64) * supervision.weight;
        if !weighted_mean.is_finite() {
            return Err("non-finite weighted objective".into());
        }
        Ok((forward, weighted_mean, gradient))
    }

    fn hidden_derivative(
        &self,
        output_derivative: &DMatrix<f64>,
        hidden: &DMatrix<f64>,
    ) -> Result<DMatrix<f64>, String> {
        let mut derivative = match &self.gpu {
            Some(gpu) => gpu.product(&self.output.weights, true, output_derivative, false)?,
            None => self.output.weights.transpose() * output_derivative,
        };
        for (d, h) in derivative.iter_mut().zip(hidden.iter()) {
            if *h == 0.0 {
                *d = 0.0;
            }
        }
        Ok(derivative)
    }

    fn update(
        &mut self,
        features: &[Vec<f64>],
        numerator: &ChainGraph,
        denominator: &ChainGraph,
        supervision: FrameSupervision<'_>,
        learning_rate: f64,
    ) -> Result<f64, String> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err("learning rate must be finite and positive".into());
        }
        let (activations, mean_objective, gradient) =
            self.evaluate(features, numerator, denominator, supervision)?;
        let frames = activations.scores.ncols();
        let mut output_derivative = DMatrix::from_vec(self.num_pdfs(), frames, gradient);
        if !supervision.deriv_weights.is_empty() {
            if supervision.deriv_weights.len() != frames
                || supervision
                    .deriv_weights
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0.0)
            {
                return Err(
                    "expected one finite nonnegative derivative weight per output row".into(),
                );
            }
            for (mut column, &weight) in output_derivative
                .column_iter_mut()
                .zip(supervision.deriv_weights)
            {
                column *= weight;
            }
        }
        let hidden_derivative = self.hidden_derivative(&output_derivative, &activations.hidden)?;
        let step = learning_rate / frames as f64 * supervision.weight;
        let gpu = self.gpu.as_ref();
        let hidden = self
            .hidden
            .updated(&activations.spliced, &hidden_derivative, step, gpu)?;
        let output = self
            .output
            .updated(&activations.hidden, &output_derivative, step, gpu)?;
        self.hidden = hidden;
        self.output = output;
        Ok(mean_objective)
    }
}

#[pymethods]
impl ChainTdnn {
    #[new]
    #[pyo3(signature = (input_dim, hidden_dim, num_pdfs, offsets, seed=0))]
    fn new(
        input_dim: usize,
        hidden_dim: usize,
        num_pdfs: usize,
        offsets: Vec<i32>,
        seed: u32,
    ) -> PyResult<Self> {
        Self::initialize(input_dim, hidden_dim, num_pdfs, offsets, seed)
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn hidden_dim(&self) -> usize {
        self.hidden.bias.len()
    }

    fn _use_cpu(&mut self) {
        self.gpu = None;
    }

    fn _use_wgpu(&mut self, py: Python<'_>) -> PyResult<String> {
        let device = py.detach(wgpu_backend::WgpuBackend::new).map_err(|error| {
            if error.starts_with("No hardware Metal or Vulkan adapter") {
                pyo3::exceptions::PyLookupError::new_err(error)
            } else {
                pyo3::exceptions::PyRuntimeError::new_err(error)
            }
        })?;
        let name = device.name();
        self.gpu = Some(GpuBackend::Wgpu(Box::new(device)));
        Ok(name)
    }

    fn _use_torch(&mut self, callable: Bound<'_, PyAny>) -> PyResult<()> {
        if !callable.is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "expected a callable for PyTorch matrix products",
            ));
        }
        self.gpu = Some(GpuBackend::Torch(callable.unbind()));
        Ok(())
    }

    #[getter]
    pub(crate) fn num_pdfs(&self) -> usize {
        self.output.bias.len()
    }

    /// Return one row of unnormalized acoustic scores per input frame.
    fn scores(&self, py: Python<'_>, features: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
        py.detach(|| {
            self.forward(&features, None).map(|a| {
                a.scores
                    .as_slice()
                    .chunks_exact(self.num_pdfs())
                    .map(|r| r.to_vec())
                    .collect()
            })
        })
        .map_err(PyValueError::new_err)
    }

    /// Return a binary frame-by-pdf score matrix for transition-mapped decoding.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(features,subsampling,frames_per_chunk,priors,acoustic_scale=1.,apply_exp=false))]
    fn _decode_scores<'py>(
        &self,
        py: Python<'py>,
        features: &[u8],
        subsampling: usize,
        frames_per_chunk: usize,
        priors: Vec<f32>,
        acoustic_scale: f32,
        apply_exp: bool,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let bytes = py
            .detach(|| {
                let matrix = crate::feature_archive::codec::decode(features)?;
                if matrix.rows == 0 {
                    return matrix.encode(false, false, 1);
                }
                let rows = matrix.into_rows();
                let scores = self.compute_scores(
                    &rows,
                    subsampling,
                    frames_per_chunk,
                    acoustic_scale,
                    apply_exp,
                    &priors,
                )?;
                crate::feature_archive::codec::encode_scores(
                    scores.len(),
                    self.num_pdfs(),
                    scores.into_iter().flatten(),
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok(pyo3::types::PyBytes::new(py, &bytes))
    }

    /// Score a raw network in chunks with Kaldi's frame subsampling and edge padding.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(features, subsampling=1, frames_per_chunk=50, acoustic_scale=1.0, apply_exp=false, priors=None))]
    fn compute(
        &self,
        py: Python<'_>,
        features: Vec<Vec<f64>>,
        subsampling: usize,
        frames_per_chunk: usize,
        acoustic_scale: f32,
        apply_exp: bool,
        priors: Option<Vec<f32>>,
    ) -> PyResult<Vec<Vec<f32>>> {
        py.detach(|| {
            self.compute_scores(
                &features,
                subsampling,
                frames_per_chunk,
                acoustic_scale,
                apply_exp,
                priors.as_deref().unwrap_or_default(),
            )
        })
        .map_err(|e: String| PyValueError::new_err(e))
    }

    /// Mean log numerator probability minus log denominator probability per frame.
    fn objective(
        &self,
        py: Python<'_>,
        features: Vec<Vec<f64>>,
        numerator: &PyChainGraph,
        denominator: &PyChainGraph,
    ) -> PyResult<f64> {
        py.detach(|| {
            self.evaluate(
                &features,
                &numerator.0,
                &denominator.0,
                FrameSupervision::ALL,
            )
            .map(|(_, obj, _)| obj)
        })
        .map_err(PyValueError::new_err)
    }

    /// One SGD ascent step on the mean LF-MMI objective. Returns its pre-update value.
    fn train(
        &mut self,
        py: Python<'_>,
        features: Vec<Vec<f64>>,
        numerator: &PyChainGraph,
        denominator: &PyChainGraph,
        learning_rate: f64,
    ) -> PyResult<f64> {
        py.detach(|| {
            self.update(
                &features,
                &numerator.0,
                &denominator.0,
                FrameSupervision::ALL,
                learning_rate,
            )
        })
        .map_err(PyValueError::new_err)
    }

    /// Evaluate a linear numerator path with one zero-based pdf id per frame.
    fn objective_aligned(
        &self,
        py: Python<'_>,
        features: Vec<Vec<f64>>,
        labels: Vec<usize>,
        denominator: &PyChainGraph,
    ) -> PyResult<f64> {
        py.detach(|| {
            let numerator = ChainGraph::linear(self.num_pdfs(), &labels)?;
            self.evaluate(&features, &numerator, &denominator.0, FrameSupervision::ALL)
                .map(|(_, obj, _)| obj)
        })
        .map_err(PyValueError::new_err)
    }

    /// Train using a linear numerator path. Returns the pre-update mean objective.
    fn train_aligned(
        &mut self,
        py: Python<'_>,
        features: Vec<Vec<f64>>,
        labels: Vec<usize>,
        denominator: &PyChainGraph,
        learning_rate: f64,
    ) -> PyResult<f64> {
        py.detach(|| {
            let numerator = ChainGraph::linear(self.num_pdfs(), &labels)?;
            self.update(
                &features,
                &numerator,
                &denominator.0,
                FrameSupervision::ALL,
                learning_rate,
            )
        })
        .map_err(PyValueError::new_err)
    }

    /// Evaluate a chain example on the specified center rows of its context-padded features.
    /// The result includes supervision_weight and is averaged over output frames.
    fn objective_egs(
        &self,
        py: Python<'_>,
        features: Vec<Vec<f64>>,
        numerator: &PyChainGraph,
        denominator: &PyChainGraph,
        output_rows: Vec<usize>,
        supervision_weight: f64,
    ) -> PyResult<f64> {
        py.detach(|| {
            self.evaluate(
                &features,
                &numerator.0,
                &denominator.0,
                FrameSupervision {
                    output_rows: Some(&output_rows),
                    weight: supervision_weight,
                    deriv_weights: &[],
                },
            )
            .map(|(_, obj, _)| obj)
        })
        .map_err(PyValueError::new_err)
    }

    /// Train on a context-padded chain example. Optional frame derivative weights
    /// scale the backpropagated gradients only; an empty list gives each frame weight one.
    #[allow(clippy::too_many_arguments)]
    fn train_egs(
        &mut self,
        py: Python<'_>,
        features: Vec<Vec<f64>>,
        numerator: &PyChainGraph,
        denominator: &PyChainGraph,
        output_rows: Vec<usize>,
        deriv_weights: Vec<f64>,
        supervision_weight: f64,
        learning_rate: f64,
    ) -> PyResult<f64> {
        py.detach(|| {
            self.update(
                &features,
                &numerator.0,
                &denominator.0,
                FrameSupervision {
                    output_rows: Some(&output_rows),
                    weight: supervision_weight,
                    deriv_weights: &deriv_weights,
                },
                learning_rate,
            )
        })
        .map_err(PyValueError::new_err)
    }

    /// Kaldi-style summed SGD on a merged numerator and sequence-specific denominators.
    /// The output is the weighted pre-update objective averaged over output frames.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(features, numerator, denominator, output_rows, deriv_weights, supervision_weight, max_param_change=2.0, out_of_range_scale=0.0, l2_regularize=0.0))]
    fn train_minibatch(
        &mut self,
        py: Python<'_>,
        features: Vec<Vec<Vec<f64>>>,
        numerator: &PyChainGraph,
        denominator: &PyChainGraph,
        output_rows: Vec<Vec<usize>>,
        deriv_weights: Vec<Vec<f64>>,
        supervision_weight: f64,
        max_param_change: f64,
        out_of_range_scale: f64,
        l2_regularize: f64,
    ) -> PyResult<f64> {
        py.detach(|| {
            self.update_minibatch(
                &features,
                &numerator.0,
                &denominator.0,
                &output_rows,
                &deriv_weights,
                supervision_weight,
                max_param_change,
                out_of_range_scale,
                l2_regularize,
            )
        })
        .map_err(PyValueError::new_err)
    }

    /// Save the raw network. Binary nnet3 files use float32 parameters.
    #[pyo3(signature = (path, binary=false))]
    fn save(&self, py: Python<'_>, path: PathBuf, binary: bool) -> PyResult<()> {
        py.detach(|| self.save_raw(&path, binary))
            .map_err(crate::python_error)
    }

    /// Read a binary or text nnet3 raw network with the supported affine-ReLU-affine topology.
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        py.detach(|| {
            let bytes = fs::read(path).map_err(crate::python_error)?;
            Self::parse_model(&bytes)
        })
    }

    #[staticmethod]
    fn from_bytes(py: Python<'_>, bytes: &[u8]) -> PyResult<Self> {
        py.detach(|| Self::parse_model(bytes))
    }

    fn to_bytes(&self, binary: bool) -> PyResult<Vec<u8>> {
        let mut data = Vec::new();
        self.write_raw(&mut data, binary)
            .map_err(crate::python_error)?;
        Ok(data)
    }

    fn _add_model(&mut self, other: &Self, weight: f32) -> PyResult<()> {
        if !weight.is_finite()
            || self.hidden.weights.shape() != other.hidden.weights.shape()
            || self.output.weights.shape() != other.output.weights.shape()
        {
            return Err(PyValueError::new_err(
                "incompatible model dimensions or non-finite weight",
            ));
        }
        for (dst, src) in [
            (&mut self.hidden, &other.hidden),
            (&mut self.output, &other.output),
        ] {
            for (a, b) in dst
                .weights
                .iter_mut()
                .chain(dst.bias.iter_mut())
                .zip(src.weights.iter().chain(src.bias.iter()))
            {
                *a = f64::from(weight.mul_add(*b as f32, *a as f32));
            }
        }
        self.relu_stats.add(&other.relu_stats, f64::from(weight));
        Ok(())
    }

    fn _scale(&mut self, scale: f32) -> PyResult<()> {
        if !scale.is_finite() {
            return Err(PyValueError::new_err("scale must be finite"));
        }
        for affine in [&mut self.hidden, &mut self.output] {
            for value in affine.weights.iter_mut().chain(affine.bias.iter_mut()) {
                *value = f64::from(*value as f32 * scale);
            }
        }
        self.relu_stats.scale(f64::from(scale));
        Ok(())
    }

    fn _set_learning_rate(&mut self, value: f32) -> PyResult<()> {
        if !value.is_finite() || value < 0.0 {
            return Err(PyValueError::new_err(
                "expected a finite nonnegative learning rate",
            ));
        }
        self.hidden.learning_rate = f64::from(value);
        self.output.learning_rate = f64::from(value);
        Ok(())
    }

    fn _rename_node(&mut self, old: &str, new: &str) -> PyResult<()> {
        self.layout
            .rename_node(&mut self.output_name, old, new)
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature=(priors=None))]
    fn _info(&self, priors: Option<Vec<f32>>) -> String {
        self.model_info(priors.as_deref())
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(am::_tdnn_tree_transitions, module)?)?;
    module.add_class::<feedforward::FeedForwardNnet>()?;
    module.add_class::<feedforward::edit::StackedRaw>()?;
    module.add_function(wrap_pyfunction!(am::_tdnn_read_am, module)?)?;
    module.add_function(wrap_pyfunction!(am::_tdnn_write_am, module)?)?;
    module.add_function(wrap_pyfunction!(am::_tdnn_adjust_priors, module)?)?;
    module.add_class::<PyChainGraph>()?;
    module.add_class::<ChainTdnn>()
}

pub(crate) mod am;
mod feedforward;
mod minibatch;
mod raw;
mod training_device;
mod wgpu_backend;

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (ChainTdnn, Vec<Vec<f64>>, ChainGraph, ChainGraph) {
        let model = ChainTdnn::initialize(2, 3, 2, vec![-1, 0, 1], 3).unwrap();
        let features = vec![vec![0.4, -0.1], vec![-0.2, 0.5], vec![0.6, 0.7]];
        let num = ChainGraph::linear(2, &[1, 0, 1]).unwrap();
        let den = ChainGraph::new(
            1,
            2,
            vec![(0, 0, 0, 0.0), (0, 0, 1, 0.0)],
            vec![0.0],
            vec![0.0],
        )
        .unwrap();
        (model, features, num, den)
    }

    #[test]
    fn spliced_scores_repeat_edges_and_clip_negative_activations() {
        let mut model = ChainTdnn::initialize(1, 1, 2, vec![-1, 0, 1], 4).unwrap();
        model.hidden.weights = DMatrix::from_row_slice(1, 3, &[1.0, -2.0, 3.0]);
        model.hidden.bias[0] = -6.0;
        model.output.weights = DMatrix::from_column_slice(2, 1, &[2.0, -1.0]);
        model.output.bias[1] = 1.0;
        let a = model
            .forward(&[vec![1.0], vec![2.0], vec![4.0]], None)
            .unwrap();
        assert_eq!(a.spliced.as_slice(), &[1., 1., 2., 1., 2., 4., 2., 4., 4.]);
        assert_eq!(a.scores.as_slice(), &[0., 1., 6., -2., 0., 1.]);
    }

    fn parameters(model: &mut ChainTdnn) -> impl Iterator<Item = &mut f64> {
        model
            .hidden
            .weights
            .iter_mut()
            .chain(model.hidden.bias.iter_mut())
            .chain(model.output.weights.iter_mut())
            .chain(model.output.bias.iter_mut())
    }

    #[test]
    fn update_is_gradient_of_frame_averaged_lf_mmi_for_all_parameters() {
        let (mut model, x, num, den) = fixture();
        let objective =
            |m: &ChainTdnn| m.evaluate(&x, &num, &den, FrameSupervision::ALL).unwrap().1;
        let before: Vec<f64> = parameters(&mut model).map(|p| *p).collect();
        let eps = 1.0e-6;
        let mut numerical = Vec::new();
        for (i, &original) in before.iter().enumerate() {
            *parameters(&mut model).nth(i).unwrap() = original + eps;
            let plus = objective(&model);
            *parameters(&mut model).nth(i).unwrap() = original - eps;
            let minus = objective(&model);
            *parameters(&mut model).nth(i).unwrap() = original;
            numerical.push((plus - minus) / (2.0 * eps));
        }
        let expected = objective(&model);
        let rate = 0.03;
        assert_eq!(
            model
                .update(&x, &num, &den, FrameSupervision::ALL, rate)
                .unwrap(),
            expected
        );
        assert!(objective(&model) > expected);
        for ((after, before), want) in parameters(&mut model).zip(before).zip(numerical) {
            assert!(((*after - before) / rate - want).abs() < 5.0e-8);
        }
    }

    #[test]
    fn persistence_preserves_scores_and_exact_sgd_continuation() {
        let (mut model, features, num, den) = fixture();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("final.raw");
        model
            .update(&features, &num, &den, FrameSupervision::ALL, 0.05)
            .unwrap();
        model.save_raw(&path, false).unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        assert!(raw.starts_with("<Nnet3> \n"));
        let mut restored = ChainTdnn::parse(&raw).unwrap();
        assert_eq!(model.offsets, restored.offsets);
        assert_eq!(
            model.forward(&features, None).unwrap().scores,
            restored.forward(&features, None).unwrap().scores
        );
        model
            .update(&features, &num, &den, FrameSupervision::ALL, 0.1)
            .unwrap();
        restored
            .update(&features, &num, &den, FrameSupervision::ALL, 0.1)
            .unwrap();
        assert!(parameters(&mut model).eq(parameters(&mut restored)));
        let renamed = raw
            .replace(
                "affine component=splice-affine",
                "hidden1 component=first.layer",
            )
            .replace(
                "<ComponentName> splice-affine",
                "<ComponentName> first.layer",
            )
            .replace(
                "component=nonlin input=affine",
                "component=relu1 input=hidden1",
            )
            .replace("<ComponentName> nonlin", "<ComponentName> relu1");
        let other = ChainTdnn::parse(&renamed).unwrap();
        assert_eq!(
            other.forward(&features, None).unwrap().scores,
            ChainTdnn::parse(&raw)
                .unwrap()
                .forward(&features, None)
                .unwrap()
                .scores
        );
        assert!(ChainTdnn::parse(&raw.replace("name=input dim=2", "name=input dim=3")).is_err());
        assert!(ChainTdnn::parse(&raw.replace("</AffineComponent>", "")).is_err());
    }

    #[test]
    fn strided_examples_use_context_and_mask_only_the_derivatives() {
        let (mut model, _, _, den) = fixture();
        let (mut single, _, _, _) = fixture();
        let x = vec![
            vec![0.4, -0.1],
            vec![-0.2, 0.5],
            vec![0.6, 0.7],
            vec![0.1, -0.8],
            vec![-1.0, 0.3],
        ];
        let both = ChainGraph::linear(2, &[0, 1]).unwrap();
        let last = ChainGraph::linear(2, &[1]).unwrap();
        let frames = FrameSupervision {
            output_rows: Some(&[1, 3]),
            deriv_weights: &[0.0, 2.0],
            weight: 0.7,
        };
        let dense = model.forward(&x, None).unwrap().scores;
        let (a, weighted, _) = model.evaluate(&x, &both, &den, frames).unwrap();
        assert_eq!(a.scores.column(0), dense.column(1));
        assert_eq!(a.scores.column(1), dense.column(3));
        let log_p =
            |row, label| dense[(label, row)] - (dense[(0, row)].exp() + dense[(1, row)].exp()).ln();
        assert!((weighted - 0.35 * (log_p(1, 0) + log_p(3, 1))).abs() < 1e-12);
        model.update(&x, &both, &den, frames, 0.1).unwrap();
        single
            .update(
                &x,
                &last,
                &den,
                FrameSupervision {
                    output_rows: Some(&[3]),
                    deriv_weights: &[],
                    weight: 0.7,
                },
                0.1,
            )
            .unwrap();
        assert!(parameters(&mut model)
            .zip(parameters(&mut single))
            .all(|(a, b)| (*a - *b).abs() < 1e-12));
        assert!(model.forward(&x, Some(&[0])).is_err());
        assert!(model.forward(&x, Some(&[4])).is_err());
        assert!(model
            .update(
                &x,
                &both,
                &den,
                FrameSupervision {
                    deriv_weights: &[0.5],
                    ..frames
                },
                0.1
            )
            .is_err());
    }

    #[test]
    fn binary_round_trip_keeps_node_and_learning_rates_and_rounds_to_base_float() {
        let (mut net, features, _, _) = fixture();
        net.hidden.learning_rate = 0.125;
        net.output.learning_rate = 0.03125;
        net.output_name = "output-default".into();
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("final.raw");
        net.save_raw(&path, true).unwrap();
        let bytes = fs::read(path).unwrap();
        assert!(bytes.starts_with(b"\0B<Nnet3> \n"));
        let restored = ChainTdnn::parse_binary(&bytes).unwrap();
        assert_eq!(restored.output_name, net.output_name);
        assert_eq!(restored.hidden.learning_rate, 0.125);
        assert_eq!(restored.output.learning_rate, 0.03125);
        let round = |v: f64| f64::from(v as f32);
        assert_eq!(net.hidden.weights.map(round), restored.hidden.weights);
        let a = net.forward(&features, None).unwrap().scores;
        let b = restored.forward(&features, None).unwrap().scores;
        assert!((a - b).amax() < 1e-6);
    }

    #[test]
    fn minibatch_sums_sequence_gradients_before_global_clipping() {
        let (mut model, x, _, den) = fixture();
        let (mut reference, _, _, _) = fixture();
        let sum = ChainGraph::linear(2, &[0, 1]).unwrap();
        let left = ChainGraph::linear(2, &[0]).unwrap();
        let right = ChainGraph::linear(2, &[1]).unwrap();
        let mut other = x.clone();
        other[1][1] = 0.9;
        let settings = FrameSupervision {
            output_rows: Some(&[1]),
            deriv_weights: &[],
            weight: 1.,
        };
        let before: Vec<_> = parameters(&mut model).map(|p| *p).collect();
        let l = reference.update(&x, &left, &den, settings, 0.001).unwrap();
        let g1: Vec<_> = parameters(&mut reference)
            .zip(&before)
            .map(|(p, b)| *p - b)
            .collect();
        for (p, b) in parameters(&mut reference).zip(&before) {
            *p = *b;
        }
        let r = reference
            .update(&other, &right, &den, settings, 0.001)
            .unwrap();
        let total: Vec<_> = parameters(&mut reference)
            .zip(&before)
            .zip(g1)
            .map(|((p, b), g)| *p - b + g)
            .collect();
        let norm = total.iter().map(|g| g * g).sum::<f64>().sqrt();
        let mean = model
            .update_minibatch(
                &[x, other],
                &sum,
                &den,
                &[vec![1], vec![1]],
                &[],
                1.,
                norm / 2.,
                0.,
                0.,
            )
            .unwrap();
        assert!((mean - (l + r) / 2.).abs() < 1e-10);
        assert!(parameters(&mut model)
            .zip(before)
            .zip(total)
            .all(|((p, b), g)| (*p - (b + g / 2.)).abs() < 1e-7));
    }

    #[test]
    fn invalid_training_data_preserves_weights() {
        let (mut model, x, num, den) = fixture();
        let before: Vec<_> = parameters(&mut model).map(|p| *p).collect();
        assert!(model
            .update(&x, &num, &den, FrameSupervision::ALL, f64::NAN)
            .is_err());
        let wrong = ChainGraph::linear(2, &[0, 1]).unwrap();
        assert!(model
            .update(&x, &wrong, &den, FrameSupervision::ALL, 0.1)
            .is_err());
        for invalid in [vec![], vec![vec![f64::NAN, 1.0]], vec![vec![1.0]]] {
            assert!(model
                .update(&invalid, &num, &den, FrameSupervision::ALL, 0.1)
                .is_err());
        }
        assert!(parameters(&mut model).map(|p| *p).eq(before));
    }
}
