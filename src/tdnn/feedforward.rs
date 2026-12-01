//! CPU scoring and minibatch SGD for feed-forward nnet3 graphs, including
//! the multi-input, multi-output mini LibriSpeech chain2 TDNN.
use super::raw::binary_vector;
use crate::feature_archive::codec::{decode, encode_scores, Matrix};
use crate::gmm::BinaryModel;
use crate::train_graph_model::invalid;
use nalgebra::DMatrix;
use pyo3::{prelude::*, types::PyBytes};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
type TimeGrid = Arc<Vec<Vec<i64>>>;
type Request = (Vec<usize>, Vec<i64>);
mod component;
mod dense;
pub(super) mod edit;
mod natural;
mod rectifier;
mod train;
use component::{token, Component, Update};

#[derive(Clone, Copy)]
struct Term {
    node: usize,
    offset: i32,
}
enum Operation {
    Input,
    Ivector,
    Apply { component: usize, inputs: Vec<Term> },
}
struct Node {
    op: Operation,
    dim: usize,
}

#[pyclass(name = "_FeedForwardNnet")]
pub(super) struct FeedForwardNnet {
    nodes: Vec<Node>,
    updates: Vec<Update>,
    component_names: Vec<String>,
    #[pyo3(get)]
    left_context: usize,
    #[pyo3(get)]
    right_context: usize,
    training_grids: BTreeMap<Request, TimeGrid>,
    rng: crate::kaldi_random::Random,
    preconditioners: Vec<Option<(natural::State, natural::State)>>,
    template: Vec<u8>,
    outputs: HashMap<String, usize>,
    components: Vec<Component>,
    output: usize,
    #[pyo3(get)]
    num_pdfs: usize,
    #[pyo3(get)]
    input_dim: usize,
    #[pyo3(get)]
    ivector_dim: usize,
    log_priors: Vec<f32>,
}

// Append accepts a list of node names, time-offset nodes, or the chunk's i-vector.
fn descriptor(s: &str, names: &HashMap<&str, usize>) -> PyResult<Vec<Term>> {
    let parts = if let Some(list) = s.strip_prefix("Append(").and_then(|x| x.strip_suffix(')')) {
        let mut depth = 0;
        let mut start = 0;
        let mut terms = Vec::new();
        for (i, c) in list.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err(invalid("invalid Append descriptor"));
                    }
                }
                ',' if depth == 0 => {
                    terms.push(list[start..i].trim());
                    start = i + 1;
                }
                _ => (),
            }
        }
        if depth != 0 {
            return Err(invalid("unbalanced Append descriptor"));
        }
        terms.push(list[start..].trim());
        terms
    } else {
        vec![s]
    };
    parts
        .into_iter()
        .map(|part| {
            let compact = part.replace(' ', "");
            let (name, offset) = if let Some(inner) = compact
                .strip_prefix("Offset(")
                .and_then(|x| x.strip_suffix(')'))
            {
                let (name, amount) = inner
                    .split_once(',')
                    .ok_or_else(|| invalid("invalid Offset descriptor"))?;
                (name, amount.parse::<i32>().map_err(invalid)?)
            } else if compact == "ReplaceIndex(ivector,t,0)" {
                ("ivector", 0)
            } else {
                (compact.as_str(), 0)
            };
            let node = *names.get(name).ok_or_else(|| {
                invalid(format!(
                    "unsupported descriptor or unknown preceding node {part}"
                ))
            })?;
            Ok(Term { node, offset })
        })
        .collect()
}

type ParameterRange = (
    String,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    f32,
    f32,
    f32,
);

struct Tape {
    values: Vec<DMatrix<f32>>,
    times: TimeGrid,
    inputs: Vec<Option<DMatrix<f32>>>,
}

impl FeedForwardNnet {
    fn read(bytes: &[u8]) -> PyResult<Self> {
        let mut reader = BinaryModel(bytes);
        reader.expect(b"\0B<Nnet3> ")?;
        let end = reader
            .0
            .windows(2)
            .position(|b| b == b"\n\n")
            .ok_or_else(|| invalid("missing nnet3 node configuration"))?;
        let config = std::str::from_utf8(reader.take(end + 2)?)
            .map_err(invalid)?
            .trim();
        reader.expect(b"<NumComponents> ")?;
        let count = reader.size()?;
        let mut component_names = HashMap::new();
        let mut components = Vec::new();
        let mut updates = Vec::new();
        for _ in 0..count {
            reader.expect(b"<ComponentName> ")?;
            let name = token(&mut reader)?;
            if component_names.insert(name, components.len()).is_some() {
                return Err(invalid("duplicate component"));
            }
            let mut update = Update::default();
            components.push(Component::read(&mut reader, bytes.len(), &mut update)?);
            updates.push(update);
        }
        reader.expect(b"</Nnet3> ")?;
        let mut outputs = HashMap::new();

        let mut node_names = HashMap::new();
        let mut nodes: Vec<Node> = Vec::new();
        let mut ivector_dim = 0;
        let mut input_dim = 0;
        for line in config.lines() {
            let (kind, line) = line
                .split_once(" name=")
                .ok_or_else(|| invalid("unsupported nnet3 node"))?;
            let (name, fields) = line
                .split_once(' ')
                .ok_or_else(|| invalid("missing node parameters"))?;
            let (op, dim) = match kind {
                "input-node" => {
                    let dim: usize = fields
                        .strip_prefix("dim=")
                        .ok_or_else(|| invalid("missing input dimension"))?
                        .parse::<i32>()
                        .map_err(invalid)?
                        .try_into()
                        .map_err(invalid)?;
                    if dim == 0 {
                        return Err(invalid("invalid input dimension"));
                    }
                    match name {
                        "input" => {
                            input_dim = dim;
                            (Operation::Input, dim)
                        }
                        "ivector" => {
                            ivector_dim = dim;
                            (Operation::Ivector, dim)
                        }
                        _ => return Err(invalid(format!("unsupported nnet3 input {name}"))),
                    }
                }
                "component-node" => {
                    let (component, desc) = fields
                        .strip_prefix("component=")
                        .and_then(|x| x.split_once(" input="))
                        .ok_or_else(|| invalid("invalid component node"))?;
                    let id = *component_names
                        .get(component)
                        .ok_or_else(|| invalid("missing component"))?;
                    let inputs = descriptor(desc, &node_names)?;
                    let (width, dim) = components[id].dims();
                    if inputs.iter().map(|i| nodes[i.node].dim).sum::<usize>() != width {
                        return Err(invalid(format!(
                            "input dimension mismatch for component {component}"
                        )));
                    }
                    (
                        Operation::Apply {
                            component: id,
                            inputs,
                        },
                        dim,
                    )
                }
                "output-node" => {
                    let source = fields
                        .strip_prefix("input=")
                        .and_then(|x| x.split_once(" objective="))
                        .ok_or_else(|| invalid("invalid nnet3 output node"))?
                        .0;
                    let source = *node_names
                        .get(source)
                        .ok_or_else(|| invalid("unsupported nnet3 output descriptor"))?;
                    if outputs.insert(name.to_owned(), source).is_some() {
                        return Err(invalid("duplicate output node"));
                    }
                    continue;
                }
                _ => return Err(invalid(format!("unsupported nnet3 node {kind}"))),
            };
            if node_names.insert(name, nodes.len()).is_some() {
                return Err(invalid("duplicate network node"));
            }
            nodes.push(Node { op, dim });
        }
        let output = *outputs
            .get("output")
            .ok_or_else(|| invalid("missing output node"))?;
        let mut bounds: Vec<Option<(i64, i64)>> = Vec::new();
        for node in &nodes {
            let range = match &node.op {
                Operation::Input => Some((0, 0)),
                Operation::Ivector => None,
                Operation::Apply { inputs, .. } => inputs
                    .iter()
                    .filter_map(|term| {
                        bounds[term.node].map(|(lo, hi)| {
                            (lo + i64::from(term.offset), hi + i64::from(term.offset))
                        })
                    })
                    .reduce(|(lo, hi), (a, b)| (lo.min(a), hi.max(b))),
            };
            bounds.push(range);
        }
        let (lo, hi) =
            bounds[output].ok_or_else(|| invalid("network output requires no acoustic input"))?;
        let mut names = vec![String::new(); components.len()];
        for (name, id) in component_names {
            names[id] = name.to_string();
        }
        let num_pdfs = nodes[output].dim;
        let priors = if reader.0.iter().all(u8::is_ascii_whitespace) {
            Vec::new()
        } else {
            reader.expect(b"<LeftContext> ")?;
            reader.size()?;
            reader.expect(b"<RightContext> ")?;
            reader.size()?;
            binary_vector(&mut reader, b"<Priors> ", num_pdfs)?
        };
        if !reader.0.iter().all(u8::is_ascii_whitespace) || priors.iter().any(|&p| p <= 0.) {
            return Err(invalid(
                "invalid acoustic model trailer or nonpositive prior",
            ));
        }
        let log_priors = priors.iter().map(|&p| (p as f32).ln()).collect();
        Ok(Self {
            nodes,
            updates,
            component_names: names,
            left_context: (-lo.min(0)) as usize,
            right_context: hi.max(0) as usize,
            template: bytes.to_vec(),
            training_grids: BTreeMap::new(),
            preconditioners: Vec::new(),
            rng: crate::kaldi_random::Random(0),
            outputs,
            components,
            output,
            num_pdfs,
            input_dim,
            ivector_dim,
            log_priors,
        })
    }

    fn times(&self, centers: &[i64], outputs: &[usize]) -> TimeGrid {
        // Work back from requested outputs. Only evaluate the required times and
        // branches, including intermediate negative times near utterance edges.
        let mut required = vec![BTreeSet::new(); self.nodes.len()];
        for &id in outputs {
            required[id].extend(centers.iter().copied());
        }
        for (idx, node) in self.nodes.iter().enumerate().rev() {
            if let Operation::Apply { inputs, .. } = &node.op {
                let (before, current) = required.split_at_mut(idx);
                for term in inputs {
                    before[term.node]
                        .extend(current[0].iter().map(|&t| t + i64::from(term.offset)));
                }
            }
        }
        let times: Vec<Vec<i64>> = required
            .into_iter()
            .map(|set| set.into_iter().collect())
            .collect();
        Arc::new(times)
    }

    fn training_grid(&mut self, centers: &[i64], outputs: &[usize]) -> TimeGrid {
        let key = (outputs.to_vec(), centers.to_vec());
        if let Some(grid) = self.training_grids.get(&key) {
            return Arc::clone(grid);
        }
        let times = self.times(centers, outputs);
        if self.training_grids.len() < 128 {
            self.training_grids.insert(key, Arc::clone(&times));
        }
        times
    }

    fn forward(
        &self,
        features: &Matrix,
        ivector: &[f32],
        times: TimeGrid,
        last: usize,
        training: bool,
    ) -> Tape {
        let mut activations: Vec<DMatrix<f32>> = Vec::new();
        let mut inputs_at = vec![None; self.nodes.len()];
        for (i, node) in self.nodes.iter().enumerate().take(last + 1) {
            let frames = &times[i];
            let values = if frames.is_empty() {
                DMatrix::zeros(0, 0)
            } else {
                match &node.op {
                    Operation::Input => DMatrix::from_fn(node.dim, frames.len(), |d, k| {
                        let t = frames[k].clamp(0, features.rows as i64 - 1) as usize;
                        features.data[t * features.cols + d] as f32
                    }),
                    Operation::Ivector => {
                        DMatrix::from_fn(node.dim, frames.len(), |d, _| ivector[d])
                    }
                    Operation::Apply { component, inputs } => {
                        let layer = &self.components[*component];
                        let width = layer.dims().0;
                        let mut matrix = DMatrix::<f32>::zeros(width, frames.len());
                        for (&time, mut col) in frames.iter().zip(matrix.column_iter_mut()) {
                            let mut dst = 0;
                            for term in inputs {
                                let index = times[term.node]
                                    .binary_search(&(time + i64::from(term.offset)))
                                    .expect("required input time");
                                let source = activations[term.node].column(index);
                                col.rows_mut(dst, source.len()).copy_from(&source);
                                dst += source.len();
                            }
                        }
                        if training {
                            inputs_at[i] = Some(matrix.clone());
                        }
                        layer.apply(matrix)
                    }
                }
            };
            activations.push(values);
        }
        Tape {
            values: activations,
            times,
            inputs: inputs_at,
        }
    }
}

#[pymethods]
impl FeedForwardNnet {
    #[new]
    fn new(py: Python<'_>, body: &[u8]) -> PyResult<Self> {
        py.detach(|| Self::read(body))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(features, subsampling, frames_per_chunk, ivector=None, online_ivectors=None, period=0, acoustic_scale=1., apply_exp=false))]
    fn scores<'py>(
        &self,
        py: Python<'py>,
        features: &[u8],
        subsampling: usize,
        frames_per_chunk: usize,
        ivector: Option<Vec<f32>>,
        online_ivectors: Option<&[u8]>,
        period: usize,
        acoustic_scale: f32,
        apply_exp: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| {
            if !acoustic_scale.is_finite() {
                return Err(invalid("non-finite acoustic scale"));
            }
            let features = decode(features).map_err(invalid)?;
            if features.rows == 0 {
                return features.encode(false, false, 1).map_err(invalid);
            }
            if self.input_dim != features.cols || subsampling == 0 || frames_per_chunk == 0 {
                return Err(invalid(
                    "feature dimension or chunk/subsampling values are invalid",
                ));
            }
            let online = online_ivectors.map(decode).transpose().map_err(invalid)?;
            let fixed = ivector.as_deref().unwrap_or_default();
            if let Some(ref matrix) = online {
                if period == 0
                    || matrix.rows == 0
                    || matrix.cols != self.ivector_dim
                    || !fixed.is_empty()
                {
                    return Err(invalid(
                        "expected matching online i-vectors and a positive period",
                    ));
                }
            } else if fixed.len() != self.ivector_dim {
                return Err(invalid("i-vector dimension differs from nnet3 model"));
            }
            let count = features.rows.div_ceil(subsampling);
            let chunk_size = frames_per_chunk.div_ceil(subsampling);
            let mut values = Vec::new();
            for start in (0..count).step_by(chunk_size) {
                let end = start.saturating_add(chunk_size).min(count);
                let centers = (start..end).map(|t| (t * subsampling) as i64);
                let selected;
                let ivector = if let Some(ref iv) = online {
                    let middle = start * subsampling + ((end - 1 - start) * subsampling) / 2;
                    let wanted = middle / period;
                    let frame = wanted.min(iv.rows - 1);
                    if (wanted - frame) * period > 50 {
                        return Err(invalid(
                            "online i-vectors end too early for the feature sequence",
                        ));
                    }
                    selected = iv.data[frame * iv.cols..(frame + 1) * iv.cols]
                        .iter()
                        .map(|&v| v as f32)
                        .collect::<Vec<_>>();
                    selected.as_slice()
                } else {
                    fixed
                };
                let mut pass = self.forward(
                    &features,
                    ivector,
                    self.times(&centers.collect::<Vec<_>>(), &[self.output]),
                    self.output,
                    false,
                );
                let scores = pass.values.pop().unwrap();
                for row in scores.column_iter() {
                    for (pdf, &v) in row.iter().enumerate() {
                        let value =
                            (v - self.log_priors.get(pdf).copied().unwrap_or(0.)) * acoustic_scale;
                        values.push(if apply_exp { value.exp() } else { value });
                    }
                }
            }
            if values.iter().any(|x| !x.is_finite()) {
                return Err(invalid("non-finite nnet3 output"));
            }
            encode_scores(count, self.num_pdfs, values.into_iter()).map_err(invalid)
        })?;
        Ok(PyBytes::new(py, &bytes))
    }
    fn cached_requests(&self) -> Vec<Request> {
        self.training_grids.keys().cloned().collect()
    }

    fn warm_requests(&mut self, requests: Vec<Request>) -> PyResult<()> {
        if requests.len() > 128 {
            return Err(invalid("too many requests in trainer cache"));
        }
        for (outputs, centers) in requests {
            if outputs.is_empty()
                || outputs.len() > 2
                || outputs
                    .iter()
                    .any(|n| !self.outputs.values().any(|v| v == n))
                || centers.is_empty()
                || centers.iter().any(|&t| t < 0 || t > i64::from(i32::MAX))
                || centers.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(invalid("invalid or incompatible scheduling cache entry"));
            }
            self.training_grid(&centers, &outputs);
        }
        Ok(())
    }

    fn parameter_ranges(&self) -> Vec<ParameterRange> {
        self.components
            .iter()
            .zip(&self.updates)
            .zip(&self.component_names)
            .filter(|((_, u), _)| u.trainable)
            .map(|((comp, u), name)| {
                let (cols, rows) = comp.dims();
                (
                    name.clone(),
                    rows,
                    cols,
                    u.weight_offset,
                    u.weight_width,
                    u.bias_offset,
                    u.bias_width,
                    u.rate,
                    u.factor,
                    u.max_change,
                )
            })
            .collect()
    }

    #[pyo3(signature=(seed=0))]
    fn enable_natural_gradient(&mut self, seed: u32) -> PyResult<()> {
        self.rng = crate::kaldi_random::Random(seed);
        self.rng.next();
        let mut states = Vec::new();
        for (component, config) in self.components.iter().zip(&self.updates) {
            if config.natural {
                let (input, output) = component.dims();
                if config.rank_in == 0
                    || config.rank_out == 0
                    || config.period == 0
                    || config.history <= 0.
                    || config.alpha < 0.
                {
                    return Err(invalid(
                        "invalid natural gradient preconditioner configuration",
                    ));
                }
                let create =
                    |d, r| natural::State::new(d, r, config.period, config.history, config.alpha);
                states.push(Some((
                    create(input + 1, config.rank_in),
                    create(output, config.rank_out),
                )));
            } else {
                states.push(None);
            }
        }
        self.preconditioners = states;
        Ok(())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &py.detach(|| self.serialized()))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(features, ivectors, output_rows, numerator, denominator, output_name, deriv_weights, weight, xent_regularize, max_param_change, l2_regularize, range_scale, learning_rate=None, l2_regularize_factor=1.))]
    fn train_minibatch_sgd(
        &mut self,
        py: Python<'_>,
        features: Vec<Vec<Vec<f64>>>,
        ivectors: Vec<Vec<f32>>,
        output_rows: Vec<Vec<usize>>,
        numerator: &super::PyChainGraph,
        denominator: &super::PyChainGraph,
        output_name: &str,
        deriv_weights: Vec<Vec<f64>>,
        weight: f64,
        xent_regularize: f64,
        max_param_change: f64,
        l2_regularize: f64,
        range_scale: f64,
        learning_rate: Option<f32>,
        l2_regularize_factor: f32,
    ) -> PyResult<(f64, f64)> {
        py.detach(|| {
            self.sgd(
                features,
                &ivectors,
                &output_rows,
                &numerator.0,
                &denominator.0,
                output_name,
                &deriv_weights,
                weight,
                xent_regularize,
                max_param_change,
                l2_regularize,
                range_scale,
                learning_rate,
                l2_regularize_factor,
            )
        })
    }
}
