//! Sum per-sequence denominator gradients and the merged numerator gradient
//! before applying Kaldi's component learning rates and global max-change limit.
use super::*;

struct Gradient {
    weights: DMatrix<f64>,
    bias: DVector<f64>,
}

impl Gradient {
    fn zeros(layer: &Affine) -> Self {
        Self {
            weights: DMatrix::zeros(layer.weights.nrows(), layer.weights.ncols()),
            bias: DVector::zeros(layer.bias.len()),
        }
    }

    fn accumulate(
        &mut self,
        input: &DMatrix<f64>,
        derivative: &DMatrix<f64>,
        learning_rate: f64,
        gpu: Option<&GpuBackend>,
    ) -> Result<(), String> {
        add_weight_gradient(&mut self.weights, input, derivative, learning_rate, gpu)?;
        self.bias += derivative.column_sum() * learning_rate;
        Ok(())
    }

    fn norm_squared(&self) -> f64 {
        self.weights.norm_squared() + self.bias.norm_squared()
    }

    fn apply(self, layer: &Affine, scale: f64) -> Result<Affine, String> {
        // The compatibility trainer stores parameters as Kaldi BaseFloat.
        let weights = (&layer.weights + self.weights * scale).map(|w| f64::from(w as f32));
        let bias = (&layer.bias + self.bias * scale).map(|b| f64::from(b as f32));
        if !weights.iter().chain(&bias).all(|v| v.is_finite()) {
            return Err("non-finite TDNN minibatch update".into());
        }
        Ok(Affine {
            weights,
            bias,
            learning_rate: layer.learning_rate,
        })
    }
}

impl ChainTdnn {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_minibatch(
        &mut self,
        features: &[Vec<Vec<f64>>],
        numerator: &ChainGraph,
        denominator: &ChainGraph,
        output_rows: &[Vec<usize>],
        deriv_weights: &[Vec<f64>],
        weight: f64,
        max_change: f64,
        range_scale: f64,
        l2: f64,
    ) -> Result<f64, String> {
        if features.is_empty()
            || features.len() != output_rows.len()
            || (!deriv_weights.is_empty() && deriv_weights.len() != features.len())
        {
            return Err("expected one feature matrix, output index vector and optional derivative weight vector per sequence".into());
        }
        if [max_change, range_scale, l2]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.)
            || !weight.is_finite()
            || weight <= 0.
        {
            return Err("invalid minibatch weight, regularizer or max-param-change".into());
        }
        let pdfs = self.num_pdfs();
        if numerator.num_pdfs() != pdfs || denominator.num_pdfs() != pdfs {
            return Err("graph pdf dimension does not match TDNN output dimension".into());
        }
        let mut activations = Vec::with_capacity(features.len());
        let mut scores = Vec::new();
        for (x, rows) in features.iter().zip(output_rows) {
            let a = self.forward(x, Some(rows))?;
            scores.extend_from_slice(a.scores.as_slice());
            activations.push(a);
        }
        let frames = scores.len() / pdfs;
        let (num, mut occupancy) = numerator.forward_backward(&scores, frames)?;
        let mut objective = num * weight;
        let mut offset = 0;
        let mut hidden_gradient = Gradient::zeros(&self.hidden);
        let mut output_gradient = Gradient::zeros(&self.output);
        for (sequence, a) in activations.iter().enumerate() {
            let n = a.scores.ncols();
            let frame_weights = deriv_weights.get(sequence).map_or(&[][..], Vec::as_slice);
            if !frame_weights.is_empty()
                && (frame_weights.len() != n
                    || frame_weights.iter().any(|x| !x.is_finite() || *x < 0.))
            {
                return Err("invalid minibatch frame derivative weights".into());
            }
            let (den, den_occ) = denominator.forward_backward(a.scores.as_slice(), n)?;
            objective -= weight * (den + 0.5 * l2 * a.scores.norm_squared());
            let slice = &mut occupancy[offset..offset + a.scores.len()];
            for (i, ((d, den), &s)) in slice
                .iter_mut()
                .zip(den_occ)
                .zip(a.scores.iter())
                .enumerate()
            {
                let frame_weight = frame_weights.get(i / pdfs).copied().unwrap_or(1.0);
                *d = frame_weight
                    * (weight * (*d - den - l2 * s) + range_scale * (s.clamp(-30., 30.) - s));
            }
            offset += a.scores.len();
            let dy = DMatrix::from_column_slice(pdfs, n, slice);
            let dh = self.hidden_derivative(&dy, &a.hidden)?;
            let gpu = self.gpu.as_ref();
            hidden_gradient.accumulate(&a.spliced, &dh, self.hidden.learning_rate, gpu)?;
            output_gradient.accumulate(&a.hidden, &dy, self.output.learning_rate, gpu)?;
        }
        let norm = (hidden_gradient.norm_squared() + output_gradient.norm_squared()).sqrt();
        if !norm.is_finite() || !objective.is_finite() {
            return Err("non-finite TDNN minibatch objective or parameter change".into());
        }
        let scale = if max_change > 0. && norm > max_change {
            max_change / norm
        } else {
            1.
        };
        let hidden = hidden_gradient.apply(&self.hidden, scale)?;
        let output = output_gradient.apply(&self.output, scale)?;
        self.hidden = hidden;
        self.output = output;
        Ok(objective / frames as f64)
    }
}
