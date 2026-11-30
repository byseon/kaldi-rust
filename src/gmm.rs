//! Full-posterior diagonal GMM scoring and maximum-likelihood re-estimation.
//! Training uses f64 moments. Decoder scores follow Kaldi's float32 natural-parameter arithmetic.
mod decoder_score;
pub(crate) use decoder_score::DecoderFrame;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::fmt::Write as _;
use std::io::{BufWriter, Write as _};
use std::path::PathBuf;
use std::sync::OnceLock;

type Rows = Vec<Vec<f64>>;

struct Gaussian {
    weight: f64,
    mean: Vec<f64>,
    variance: Vec<f64>,
    inv_stddev: Vec<f64>,
    log_normalizer: f64,
}

impl Gaussian {
    fn new(weight: f64, mean: Vec<f64>, variance: Vec<f64>) -> Self {
        let log_det: f64 = variance.iter().map(|v| v.ln()).sum();
        let log_normalizer =
            weight.ln() - 0.5 * (mean.len() as f64 * std::f64::consts::TAU.ln() + log_det);
        let inv_stddev = variance.iter().map(|v| 1.0 / v.sqrt()).collect();
        Self {
            weight,
            mean,
            variance,
            inv_stddev,
            log_normalizer,
        }
    }

    fn log_likelihood(&self, frame: &[f64]) -> f64 {
        let mahalanobis: f64 = frame
            .iter()
            .zip(&self.mean)
            .zip(&self.inv_stddev)
            .map(|((&x, &mean), &inv_stddev)| ((x - mean) * inv_stddev).powi(2))
            .sum();
        self.log_normalizer - 0.5 * mahalanobis
    }
}

/// A mixture of diagonal-covariance Gaussians for one acoustic pdf.
///
/// The constructor takes one mean and variance row per component. Supply
/// mixture probabilities as weights. Scores use their supplied values.
#[pyclass(frozen, module = "kaldi_rust")]
pub(crate) struct DiagGmm {
    components: Vec<Gaussian>,
    decoder_parameters: OnceLock<Vec<decoder_score::NaturalGaussian>>,
}

impl DiagGmm {
    pub(crate) fn parameters(&self) -> impl Iterator<Item = (&[f64], &[f64])> {
        self.components
            .iter()
            .map(|c| (c.mean.as_slice(), c.variance.as_slice()))
    }

    pub(crate) fn num_gaussians(&self) -> usize {
        self.components.len()
    }

    fn split_means(
        &self,
        target: usize,
        mut perturb: impl FnMut(f64, f64) -> (f64, f64),
    ) -> PyResult<Self> {
        if target < self.num_gaussians() || target > i32::MAX as usize {
            return Err(PyValueError::new_err(
                "invalid Gaussian split target or perturbation",
            ));
        }
        let (mut weights, mut means, mut vars) = (self.weights(), self.means(), self.variances());
        while weights.len() < target {
            let mut index = 0;
            for i in 1..weights.len() {
                if weights[i] > weights[index] {
                    index = i;
                }
            }
            weights[index] *= 0.5;
            weights.push(weights[index]);
            let mut added = means[index].clone();
            for ((lo, hi), var) in means[index].iter_mut().zip(&mut added).zip(&vars[index]) {
                (*lo, *hi) = perturb(*lo, *var);
            }
            means.push(added);
            vars.push(vars[index].clone());
        }
        Self::new(weights, means, vars)
    }

    pub(crate) fn accumulate_frame(
        &self,
        frame: &[f64],
        weight: f64,
        stats: &mut DiagGmmStats,
        posteriors: &mut [f64],
    ) -> PyResult<()> {
        self.accumulate_two_frames(frame, frame, weight, stats, posteriors)
    }

    pub(crate) fn accumulate_two_frames(
        &self,
        scoring_frame: &[f64],
        statistics_frame: &[f64],
        weight: f64,
        stats: &mut DiagGmmStats,
        posteriors: &mut [f64],
    ) -> PyResult<()> {
        self.validate_frame(scoring_frame)?;
        stats.total_log_likelihood += weight * self.evaluate(scoring_frame, posteriors)?;
        for (i, p) in posteriors.iter().enumerate() {
            let gamma = p * weight;
            stats.occupancy[i] += gamma;
            for (d, x) in statistics_frame.iter().enumerate() {
                let weighted_x = gamma * x;
                stats.first_moments[i][d] += weighted_x;
                stats.second_moments[i][d] += weighted_x * x;
            }
        }
        Ok(())
    }

    pub(crate) fn validate_frame(&self, frame: &[f64]) -> PyResult<()> {
        if frame.len() != self.dim() || !frame.iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err(
                "expected a finite frame of the model dimension",
            ));
        }
        Ok(())
    }

    pub(crate) fn score_frame(&self, frame: &[f64], scratch: &mut Vec<f64>) -> PyResult<f64> {
        scratch.resize(self.components.len(), 0.0);
        self.evaluate(frame, scratch)
    }

    // Reuse the same buffer for log-joint scores, then normalized responsibilities.
    fn evaluate(&self, frame: &[f64], posterior: &mut [f64]) -> PyResult<f64> {
        let mut best = f64::NEG_INFINITY;
        for (score, component) in posterior.iter_mut().zip(&self.components) {
            *score = component.log_likelihood(frame);
            best = best.max(*score);
        }
        if !best.is_finite() {
            return Err(PyValueError::new_err(
                "all component log likelihoods overflowed",
            ));
        }
        let mut mass = 0.0;
        for score in posterior.iter_mut() {
            *score = (*score - best).exp();
            mass += *score;
        }
        for score in posterior {
            *score /= mass;
        }
        Ok(best + mass.ln())
    }
}

#[pymethods]
impl DiagGmm {
    #[new]
    fn new(weights: Vec<f64>, means: Rows, variances: Rows) -> PyResult<Self> {
        let dim = means.first().map_or(0, Vec::len);
        if dim == 0 || weights.len() != means.len() || weights.len() != variances.len() {
            return Err(PyValueError::new_err(
                "expected matching, nonempty weights, means and variances",
            ));
        }
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) || !weights.iter().any(|w| *w > 0.0) {
            return Err(PyValueError::new_err(
                "weights must be finite, nonnegative, and have positive mass",
            ));
        }
        let mut components = Vec::with_capacity(weights.len());
        for ((weight, mean), variance) in weights.into_iter().zip(means).zip(variances) {
            if mean.len() != dim
                || variance.len() != dim
                || !mean.iter().all(|x| x.is_finite())
                || !variance.iter().all(|v| v.is_finite() && *v > 0.0)
            {
                return Err(PyValueError::new_err(
                    "expected matching finite mean and positive variance vectors",
                ));
            }
            components.push(Gaussian::new(weight, mean, variance));
        }
        Ok(Self {
            components,
            decoder_parameters: OnceLock::new(),
        })
    }

    /// Read a standalone Kaldi text <DiagGMM> object.
    #[staticmethod]
    fn from_text(text: &str) -> PyResult<Self> {
        let mut input = ModelText(text);
        let model = input.mixture()?;
        input.finish()?;
        Ok(model)
    }

    /// Write a standalone Kaldi text <DiagGMM> object using natural parameters.
    /// Kaldi recomputes the optional Gaussian constants on read.
    fn to_text(&self) -> PyResult<String> {
        let mut out = String::from("<DiagGMM>\n<WEIGHTS> [");
        for component in &self.components {
            write!(out, " {:e}", component.weight).unwrap();
        }
        out.push_str(" ]\n");
        for (tag, include_mean) in [("<MEANS_INVVARS>", true), ("<INV_VARS>", false)] {
            writeln!(out, "{tag} [").unwrap();
            for (i, component) in self.components.iter().enumerate() {
                for (mean, var) in component.mean.iter().zip(&component.variance) {
                    let value = if include_mean { *mean } else { 1.0 } / var;
                    if !value.is_finite() {
                        return Err(PyValueError::new_err("natural parameter overflow"));
                    }
                    write!(out, " {value:e}").unwrap();
                }
                if i + 1 == self.components.len() {
                    out.push_str(" ]");
                }
                out.push('\n');
            }
        }
        out.push_str("</DiagGMM>\n");
        Ok(out)
    }

    #[getter]
    pub(crate) fn dim(&self) -> usize {
        self.components[0].mean.len()
    }

    #[getter]
    fn num_components(&self) -> usize {
        self.num_gaussians()
    }

    /// Split the heaviest component with a symmetric perturbation in units
    /// of its standard deviation. The seed determines the Gaussian draws.
    #[pyo3(signature = (target, perturb_factor=0.01, *, seed=1))]
    fn split(&self, target: usize, perturb_factor: f64, seed: u32) -> PyResult<Self> {
        if perturb_factor < 0.0 || !perturb_factor.is_finite() {
            return Err(PyValueError::new_err("invalid Gaussian perturbation"));
        }
        let mut random = kaldi_fbank::KaldiRand::new(seed);
        self.split_means(target, |mean, variance| {
            let delta = perturb_factor * variance.sqrt() * f64::from(random.rand_gauss());
            (mean - delta, mean + delta)
        })
    }

    /// Apply a Kaldi linear or affine transform to the means of this PDF.
    fn transform_means(&self, transform: Vec<Vec<f32>>) -> PyResult<Self> {
        let dim = self.dim();
        let width = crate::transforms::dimension(&transform)?;
        if transform.len() != dim || (width != dim && width != dim + 1) {
            return Err(PyValueError::new_err(
                "expected a square or affine transform of the model dimension",
            ));
        }
        let mut means = Vec::with_capacity(self.num_gaussians());
        for (mean, variance) in self.parameters() {
            // GetMeans() multiplies natural-parameter means by rounded float32 variances.
            let mut original: Vec<_> = mean
                .iter()
                .zip(variance)
                .map(|(&m, &v)| (m / v) as f32 * v as f32)
                .collect();
            if width == dim + 1 {
                original.push(1.0);
            }
            means.push(
                transform
                    .iter()
                    .map(|row| {
                        f64::from(
                            row.iter()
                                .zip(&original)
                                .fold(0.0_f32, |sum, (&v, &x)| v.mul_add(x, sum)),
                        )
                    })
                    .collect(),
            );
        }
        Self::new(self.weights(), means, self.variances())
    }

    #[getter]
    fn weights(&self) -> Vec<f64> {
        self.components.iter().map(|g| g.weight).collect()
    }

    #[getter]
    fn means(&self) -> Rows {
        self.components.iter().map(|g| g.mean.clone()).collect()
    }

    #[getter]
    fn variances(&self) -> Rows {
        self.components.iter().map(|g| g.variance.clone()).collect()
    }

    /// Return (log likelihood, component probabilities) for a single frame.
    fn component_posteriors(&self, frame: Vec<f64>) -> PyResult<(f64, Vec<f64>)> {
        self.validate_frame(&frame)?;
        let mut posterior = vec![0.0; self.components.len()];
        let log_like = self.evaluate(&frame, &mut posterior)?;
        Ok((log_like, posterior))
    }

    /// Return one mixture log likelihood per frame, in input order.
    fn log_likelihoods(&self, py: Python<'_>, frames: Rows) -> PyResult<Vec<f64>> {
        py.detach(|| {
            let mut posterior = vec![0.0; self.components.len()];
            frames
                .iter()
                .map(|frame| {
                    self.validate_frame(frame)?;
                    self.evaluate(frame, &mut posterior)
                })
                .collect()
        })
    }

    /// Accumulate full component posteriors times the optional frame weights.
    #[pyo3(signature = (frames, frame_weights=None))]
    fn accumulate(
        &self,
        py: Python<'_>,
        frames: Rows,
        frame_weights: Option<Vec<f64>>,
    ) -> PyResult<DiagGmmStats> {
        py.detach(|| {
            if let Some(weights) = &frame_weights {
                if weights.len() != frames.len()
                    || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
                {
                    return Err(PyValueError::new_err(
                        "expected one finite nonnegative weight per frame",
                    ));
                }
            }
            let n = self.components.len();
            let mut stats = DiagGmmStats::zeros(n, self.dim());
            let mut posteriors = vec![0.0; n];
            for (index, frame) in frames.iter().enumerate() {
                self.validate_frame(frame)?;
                let weight = frame_weights.as_ref().map_or(1.0, |w| w[index]);
                if weight == 0.0 {
                    continue;
                }
                self.accumulate_frame(frame, weight, &mut stats, &mut posteriors)?;
            }
            stats.checked()
        })
    }

    /// Return a new model after one maximum-likelihood update of all parameters.
    ///
    /// A component must exceed both thresholds to update its moments. Skipped
    /// components keep their prior moments if retained. As in Kaldi, removing
    /// components triggers weight renormalization; retaining floored weights
    /// can produce a weight sum greater than one.
    #[pyo3(signature = (stats, *, min_variance=0.001, min_gaussian_weight=1e-5, min_gaussian_occupancy=10.0, remove_low_count_gaussians=true))]
    fn estimate(
        &self,
        stats: &DiagGmmStats,
        min_variance: f64,
        min_gaussian_weight: f64,
        min_gaussian_occupancy: f64,
        remove_low_count_gaussians: bool,
    ) -> PyResult<Self> {
        if stats.shape() != (self.components.len(), self.dim()) {
            return Err(PyValueError::new_err("statistics and model shapes differ"));
        }
        if !min_variance.is_finite()
            || min_variance <= 0.0
            || !(0.0..=1.0).contains(&min_gaussian_weight)
            || !min_gaussian_occupancy.is_finite()
            || min_gaussian_occupancy < 0.0
        {
            return Err(PyValueError::new_err(
                "invalid variance, weight, or occupancy threshold",
            ));
        }
        let n = self.components.len();
        let total: f64 = stats.occupancy.iter().sum();
        if !total.is_finite() {
            return Err(PyValueError::new_err("total occupancy overflowed"));
        }
        let mut weights = Vec::with_capacity(n);
        let mut means = Vec::with_capacity(n);
        let mut variances = Vec::with_capacity(n);
        let mut removed = 0;
        for (i, component) in self.components.iter().enumerate() {
            let count = stats.occupancy[i];
            let prob = if total > 0.0 {
                count / total
            } else {
                1.0 / n as f64
            };
            if count > min_gaussian_occupancy && prob > min_gaussian_weight {
                let mean: Vec<f64> = stats.first_moments[i].iter().map(|x| x / count).collect();
                let variance = stats.second_moments[i]
                    .iter()
                    .zip(&mean)
                    .map(|(xx, m)| (xx / count - m * m).max(min_variance))
                    .collect();
                weights.push(prob);
                means.push(mean);
                variances.push(variance);
            } else if remove_low_count_gaussians && removed < n - 1 {
                removed += 1;
            } else {
                weights.push(prob.max(min_gaussian_weight));
                means.push(component.mean.clone());
                variances.push(component.variance.clone());
            }
        }
        if removed > 0 {
            let sum: f64 = weights.iter().sum();
            for weight in &mut weights {
                *weight /= sum;
            }
        }
        Self::new(weights, means, variances)
    }
}

/// Posterior-weighted counts and raw feature moments for one acoustic pdf.
#[pyclass(frozen, module = "kaldi_rust", get_all, skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct DiagGmmStats {
    pub(crate) occupancy: Vec<f64>,
    pub(crate) first_moments: Rows,
    pub(crate) second_moments: Rows,
    pub(crate) total_log_likelihood: f64,
}

impl DiagGmmStats {
    pub(crate) fn zeros(num_components: usize, dim: usize) -> Self {
        Self {
            occupancy: vec![0.0; num_components],
            first_moments: vec![vec![0.0; dim]; num_components],
            second_moments: vec![vec![0.0; dim]; num_components],
            total_log_likelihood: 0.0,
        }
    }

    fn shape(&self) -> (usize, usize) {
        (self.occupancy.len(), self.first_moments[0].len())
    }

    pub(crate) fn checked(self) -> PyResult<Self> {
        if !self.total_log_likelihood.is_finite()
            || !self
                .occupancy
                .iter()
                .chain(self.first_moments.iter().flatten())
                .chain(self.second_moments.iter().flatten())
                .all(|x| x.is_finite())
        {
            Err(PyValueError::new_err(
                "GMM sufficient statistics overflowed",
            ))
        } else {
            Ok(self)
        }
    }
}

#[pymethods]
impl DiagGmmStats {
    /// Sum statistics from independent batches scored with the same model.
    pub(crate) fn merge(&self, other: &Self) -> PyResult<Self> {
        if self.shape() != other.shape() {
            return Err(PyValueError::new_err("statistics shapes differ"));
        }
        let mut merged = self.clone();
        merged.total_log_likelihood += other.total_log_likelihood;
        for i in 0..self.occupancy.len() {
            merged.occupancy[i] += other.occupancy[i];
            for d in 0..self.first_moments[i].len() {
                merged.first_moments[i][d] += other.first_moments[i][d];
                merged.second_moments[i][d] += other.second_moments[i][d];
            }
        }
        merged.checked()
    }
}

// Only the acoustic part is interpreted. Kaldi's optional transition model
// is a distinct, self-delimiting object in text mode.
struct ModelText<'a>(&'a str);

impl<'a> ModelText<'a> {
    fn token(&mut self) -> PyResult<&'a str> {
        let rest = self.0.trim_start();
        if rest.is_empty() {
            return Err(PyValueError::new_err("truncated Kaldi text model"));
        }
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        self.0 = &rest[end..];
        Ok(&rest[..end])
    }

    fn expect(&mut self, expected: &str) -> PyResult<()> {
        let token = self.token()?;
        if token != expected {
            return Err(PyValueError::new_err(format!(
                "expected {expected}, got {token}"
            )));
        }
        Ok(())
    }

    fn block(&mut self) -> PyResult<&'a str> {
        let body =
            self.0.trim_start().strip_prefix('[').ok_or_else(|| {
                PyValueError::new_err("expected an opening '[' in Kaldi text model")
            })?;
        let (content, rest) = body
            .split_once(']')
            .ok_or_else(|| PyValueError::new_err("missing ']' in Kaldi text model"))?;
        self.0 = rest;
        Ok(content)
    }

    fn numbers(data: &str) -> PyResult<Vec<f64>> {
        data.split_whitespace()
            .map(|token| {
                token.parse().map_err(|_| {
                    PyValueError::new_err(format!("invalid numeric parameter {token}"))
                })
            })
            .collect()
    }

    fn matrix(&mut self) -> PyResult<Rows> {
        self.block()?
            .split(['\n', ';'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Self::numbers)
            .collect()
    }

    fn mixture(&mut self) -> PyResult<DiagGmm> {
        self.expect("<DiagGMM>")?;
        let mut tag = self.token()?;
        let mut constants_count = None;
        if tag == "<GCONSTS>" {
            constants_count = Some(Self::numbers(self.block()?)?.len());
            tag = self.token()?;
        }
        if tag != "<WEIGHTS>" {
            return Err(PyValueError::new_err(
                "expected <WEIGHTS> in Kaldi text model",
            ));
        }
        let weights = Self::numbers(self.block()?)?;
        if constants_count.is_some_and(|n| n != weights.len()) {
            return Err(PyValueError::new_err(
                "Gaussian constants and weights differ in length",
            ));
        }
        self.expect("<MEANS_INVVARS>")?;
        let means = self.matrix()?;
        self.expect("<INV_VARS>")?;
        let variances = self.matrix()?;
        self.expect("</DiagGMM>")?;
        from_natural(weights, means, variances)
    }

    fn positive_size(&mut self) -> PyResult<usize> {
        self.token()?
            .parse::<usize>()
            .ok()
            .filter(|n| *n > 0 && *n <= i32::MAX as usize)
            .ok_or_else(|| {
                PyValueError::new_err("invalid Kaldi acoustic model dimension or pdf count")
            })
    }

    fn finish(&self) -> PyResult<()> {
        if !self.0.trim().is_empty() {
            return Err(PyValueError::new_err("unexpected data after Kaldi model"));
        }
        Ok(())
    }
}

fn from_natural(weights: Vec<f64>, mut means: Rows, mut variances: Rows) -> PyResult<DiagGmm> {
    if means.len() != variances.len() {
        return Err(PyValueError::new_err(
            "Gaussian parameter matrices have different sizes",
        ));
    }
    for (mean, variance) in means.iter_mut().zip(&mut variances) {
        if mean.len() != variance.len() || !variance.iter().all(|x| x.is_finite() && *x > 0.0) {
            return Err(PyValueError::new_err("invalid inverse variance matrix"));
        }
        for (m, v) in mean.iter_mut().zip(variance) {
            *m /= *v;
            *v = 1.0 / *v;
        }
    }
    DiagGmm::new(weights, means, variances)
}

// Kaldi's binary stream interleaves ASCII tags with sized little-endian
// scalars and dense matrix payloads. Bound every read by the remaining bytes.
pub(crate) struct BinaryModel<'a>(pub(crate) &'a [u8]);

impl<'a> BinaryModel<'a> {
    pub(crate) fn take(&mut self, len: usize) -> PyResult<&'a [u8]> {
        let (bytes, rest) = self
            .0
            .split_at_checked(len)
            .ok_or_else(|| PyValueError::new_err("truncated Kaldi binary model"))?;
        self.0 = rest;
        Ok(bytes)
    }

    pub(crate) fn expect(&mut self, token: &[u8]) -> PyResult<()> {
        if self.take(token.len())? != token {
            return Err(PyValueError::new_err(
                "unexpected token in Kaldi binary model",
            ));
        }
        Ok(())
    }

    pub(crate) fn integer(&mut self) -> PyResult<i32> {
        self.expect(&[4])?;
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub(crate) fn size(&mut self) -> PyResult<usize> {
        usize::try_from(self.integer()?)
            .map_err(|_| PyValueError::new_err("negative model dimension"))
    }

    pub(crate) fn scalar(&mut self) -> PyResult<f64> {
        match self.take(1)?[0] {
            4 => Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()).into()),
            8 => Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            _ => Err(PyValueError::new_err("invalid Kaldi floating-point size")),
        }
    }

    pub(crate) fn dense(&mut self, matrix: bool) -> PyResult<Rows> {
        let tag = self.take(3)?;
        let width = match (matrix, tag) {
            (true, b"FM ") | (false, b"FV ") => 4,
            (true, b"DM ") | (false, b"DV ") => 8,
            _ => return Err(PyValueError::new_err("expected a Kaldi vector or matrix")),
        };
        let rows = if matrix { self.size()? } else { 1 };
        let cols = self.size()?;
        if rows == 0 || cols == 0 {
            return Err(PyValueError::new_err("empty Gaussian parameter array"));
        }
        let stride = cols
            .checked_mul(width)
            .ok_or_else(|| PyValueError::new_err("model size overflow"))?;
        let n = rows
            .checked_mul(stride)
            .ok_or_else(|| PyValueError::new_err("model size overflow"))?;
        let bytes = self.take(n)?;
        Ok(bytes
            .chunks_exact(stride)
            .map(|row| {
                row.chunks_exact(width)
                    .map(|v| {
                        if width == 4 {
                            f64::from(f32::from_le_bytes(v.try_into().unwrap()))
                        } else {
                            f64::from_le_bytes(v.try_into().unwrap())
                        }
                    })
                    .collect()
            })
            .collect())
    }

    // Skip the topology, transition tuples and log-probability vector by their
    // encoded lengths. Raw binary values may themselves contain tag bytes.
    fn skip_transitions(&mut self) -> PyResult<()> {
        self.transitions(1.0, 1.0).map(|_| ())
    }

    fn mixture(&mut self) -> PyResult<DiagGmm> {
        self.expect(b"<DiagGMM> ")?;
        let constants_count = if self.0.starts_with(b"<GCONSTS> ") {
            self.expect(b"<GCONSTS> ")?;
            Some(self.dense(false)?.remove(0).len())
        } else {
            None
        };
        self.expect(b"<WEIGHTS> ")?;
        let weights = self.dense(false)?.remove(0);
        if constants_count.is_some_and(|n| n != weights.len()) {
            return Err(PyValueError::new_err(
                "Gaussian constants and weights differ in length",
            ));
        }
        self.expect(b"<MEANS_INVVARS> ")?;
        let means = self.dense(true)?;
        self.expect(b"<INV_VARS> ")?;
        let variances = self.dense(true)?;
        self.expect(b"</DiagGMM> ")?;
        from_natural(weights, means, variances)
    }

    pub(crate) fn pdfs(&mut self) -> PyResult<Vec<DiagGmm>> {
        if self.0.starts_with(b"<TransitionModel> ") {
            self.skip_transitions()?;
        }
        self.expect(b"<DIMENSION> ")?;
        let dim = self.size()?;
        self.expect(b"<NUMPDFS> ")?;
        let count = self.size()?;
        let pdfs = read_pdf_sequence(dim, count, || self.mixture())?;
        if !self.0.is_empty() {
            return Err(PyValueError::new_err("unexpected data after Kaldi model"));
        }
        Ok(pdfs)
    }
}

fn read_pdf_sequence(
    dim: usize,
    count: usize,
    mut next: impl FnMut() -> PyResult<DiagGmm>,
) -> PyResult<Vec<DiagGmm>> {
    if dim == 0 || count == 0 {
        return Err(PyValueError::new_err("empty acoustic model"));
    }
    let mut pdfs = Vec::new();
    for _ in 0..count {
        let pdf = next()?;
        if pdf.dim() != dim {
            return Err(PyValueError::new_err(
                "pdf dimension differs from acoustic model",
            ));
        }
        pdfs.push(pdf);
    }
    Ok(pdfs)
}

/// Load acoustic pdfs in pdf-id order from a text or little-endian binary Kaldi AmDiagGmm.
/// An optional leading transition model is skipped.
#[pyfunction]
fn read_gmm_pdfs(py: Python<'_>, path: PathBuf) -> PyResult<Vec<DiagGmm>> {
    py.detach(|| {
        let bytes = std::fs::read(path)?;
        if let Some(payload) = bytes.strip_prefix(b"\0B") {
            return BinaryModel(payload).pdfs();
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| PyValueError::new_err("expected a Kaldi text or binary acoustic model"))?;
        let mut input = ModelText(text);
        let mut tag = input.token()?;
        if tag == "<TransitionModel>" {
            while input.token()? != "</TransitionModel>" {}
            tag = input.token()?;
        }
        if tag != "<DIMENSION>" {
            return Err(PyValueError::new_err(
                "expected <DIMENSION> at the start of the acoustic model",
            ));
        }
        let dim = input.positive_size()?;
        input.expect("<NUMPDFS>")?;
        let count = input.positive_size()?;
        let pdfs = read_pdf_sequence(dim, count, || input.mixture())?;
        input.finish()?;
        Ok(pdfs)
    })
}

/// Split in PDF order using the same Gaussian draws and float32 arithmetic as
/// the Darwin Kaldi training commands. Each invocation begins with seed one.
#[pyfunction]
fn split_gmm_pdfs(
    pdfs: Vec<PyRef<'_, DiagGmm>>,
    targets: Vec<usize>,
    perturb_factor: f32,
) -> PyResult<Vec<DiagGmm>> {
    if pdfs.len() != targets.len() || !perturb_factor.is_finite() || perturb_factor < 0.0 {
        return Err(PyValueError::new_err(
            "invalid Gaussian split targets or perturbation",
        ));
    }
    let mut random = crate::kaldi_random::Random(1);
    pdfs.iter()
        .zip(targets)
        .map(|(pdf, target)| {
            pdf.split_means(target.max(pdf.num_gaussians()), |mean, variance| {
                let inverse = variance.recip() as f32;
                let scaled_mean = (mean * f64::from(inverse)) as f32;
                let noise = random.gaussian() * inverse.sqrt();
                let low = (-perturb_factor).mul_add(noise, scaled_mean);
                let high = perturb_factor.mul_add(noise, scaled_mean);
                (
                    f64::from(low) / f64::from(inverse),
                    f64::from(high) / f64::from(inverse),
                )
            })
        })
        .collect()
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<DiagGmm>()?;
    module.add_class::<DiagGmmStats>()?;
    module.add_function(wrap_pyfunction!(split_gmm_pdfs, module)?)?;
    module.add_class::<AmDiagGmm>()?;
    module.add_function(wrap_pyfunction!(read_gmm_pdfs, module)?)?;
    module.add_function(wrap_pyfunction!(write_gmm_pdfs, module)?)
}

/// All acoustic pdfs from a Kaldi diagonal GMM-HMM model, in pdf-id order.
#[pyclass(frozen, module = "kaldi_rust")]
struct AmDiagGmm {
    pdfs: Vec<DiagGmm>,
}

#[pymethods]
impl AmDiagGmm {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        Ok(Self {
            pdfs: read_gmm_pdfs(py, path)?,
        })
    }

    #[getter]
    fn num_pdfs(&self) -> usize {
        self.pdfs.len()
    }

    /// Float32 scores used by Kaldi's DecodableAmDiagGmmUnmapped. Positive
    /// prune values discard mixture terms more than that far below the best.
    #[pyo3(signature = (features, prune=-1.))]
    fn decoder_log_likelihoods(
        &self,
        py: Python<'_>,
        features: Rows,
        prune: f32,
    ) -> PyResult<Vec<Vec<f32>>> {
        py.detach(|| {
            let mut frame = DecoderFrame::default();
            let mut scores = Vec::new();
            features
                .iter()
                .map(|x| {
                    frame.set(x)?;
                    self.pdfs
                        .iter()
                        .map(|pdf| pdf.decoder_score(&frame, &mut scores, prune))
                        .collect()
                })
                .collect()
        })
    }

    /// Return one row of acoustic log likelihoods per input frame.
    fn log_likelihoods(&self, py: Python<'_>, features: Rows) -> PyResult<Rows> {
        py.detach(|| {
            let mut scratch = Vec::new();
            let mut scores = Vec::with_capacity(features.len());
            for frame in features {
                self.pdfs[0].validate_frame(&frame)?;
                let mut row = Vec::with_capacity(self.pdfs.len());
                for pdf in &self.pdfs {
                    row.push(pdf.score_frame(&frame, &mut scratch)?);
                }
                scores.push(row);
            }
            Ok(scores)
        })
    }
}

pub(crate) fn put_size(out: &mut impl std::io::Write, n: usize) -> PyResult<()> {
    let n = i32::try_from(n).map_err(|_| PyValueError::new_err("model dimension exceeds int32"))?;
    out.write_all(&[4])?;
    out.write_all(&n.to_le_bytes())?;
    Ok(())
}

pub(crate) fn put_float(out: &mut impl std::io::Write, x: f64) -> PyResult<()> {
    let encoded = x as f32;
    if !encoded.is_finite() {
        return Err(PyValueError::new_err(
            "parameter exceeds Kaldi float32 range",
        ));
    }
    out.write_all(&encoded.to_le_bytes())?;
    Ok(())
}

/// Write updated acoustic pdfs, preserving the binary template's transition model.
#[pyfunction]
fn write_gmm_pdfs(
    template: PathBuf,
    output: PathBuf,
    pdfs: Vec<PyRef<'_, DiagGmm>>,
) -> PyResult<()> {
    let bytes = std::fs::read(template)?;
    let data = bytes
        .strip_prefix(b"\0B")
        .ok_or_else(|| PyValueError::new_err("expected binary template model"))?;
    let mut input = BinaryModel(data);
    if input.0.starts_with(b"<TransitionModel> ") {
        input.skip_transitions()?;
    }
    let prefix_len = bytes.len() - input.0.len();
    input.expect(b"<DIMENSION> ")?;
    let dim = input.size()?;
    input.expect(b"<NUMPDFS> ")?;
    let count = input.size()?;
    if count == 0 || pdfs.len() != count || pdfs.iter().any(|p| p.dim() != dim) {
        return Err(PyValueError::new_err(
            "updated pdf dimensions or count differ from template",
        ));
    }
    let temp =
        tempfile::NamedTempFile::new_in(output.parent().unwrap_or(std::path::Path::new(".")))?;
    let mut writer = BufWriter::new(temp.as_file());
    writer.write_all(&bytes[..prefix_len])?;
    writer.write_all(b"<DIMENSION> ")?;
    put_size(&mut writer, dim)?;
    writer.write_all(b"<NUMPDFS> ")?;
    put_size(&mut writer, count)?;
    for pdf in pdfs {
        writer.write_all(b"<DiagGMM> <WEIGHTS> FV ")?;
        put_size(&mut writer, pdf.components.len())?;
        for component in &pdf.components {
            put_float(&mut writer, component.weight)?;
        }
        for (tag, means) in [
            (b"<MEANS_INVVARS> FM ".as_slice(), true),
            (b"<INV_VARS> FM ".as_slice(), false),
        ] {
            writer.write_all(tag)?;
            put_size(&mut writer, pdf.components.len())?;
            put_size(&mut writer, dim)?;
            for component in &pdf.components {
                for (&mean, &var) in component.mean.iter().zip(&component.variance) {
                    put_float(&mut writer, (if means { mean } else { 1.0 }) / var)?;
                }
            }
        }
        writer.write_all(b"</DiagGMM> ")?;
    }
    writer.flush()?;
    drop(writer);
    temp.persist(output).map_err(|err| err.error)?;
    Ok(())
}
