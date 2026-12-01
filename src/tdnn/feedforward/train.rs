//! Full-network LF-MMI and auxiliary cross-entropy gradients with explicit SGD.
use super::*;
use crate::chain_objective::ChainGraph;
use nalgebra::DVector;

struct Gradient {
    weights: DMatrix<f32>,
    bias: DVector<f32>,
    moments: Option<(natural::Moments, natural::Moments)>,
}

fn save_values(
    template: &mut [u8],
    offset: usize,
    width: usize,
    values: impl Iterator<Item = f32>,
) {
    for (value, bytes) in values.zip(template[offset..].chunks_exact_mut(width)) {
        if width == 4 {
            bytes.copy_from_slice(&value.to_le_bytes());
        } else {
            bytes.copy_from_slice(&f64::from(value).to_le_bytes());
        }
    }
}

impl FeedForwardNnet {
    pub(super) fn serialized(&self) -> Vec<u8> {
        let mut bytes = self.template.clone();
        for (component, info) in self.components.iter().zip(&self.updates) {
            if let Component::Affine(w, b) = component {
                if !info.trainable {
                    continue;
                }
                save_values(
                    &mut bytes,
                    info.weight_offset,
                    info.weight_width,
                    (0..w.nrows()).flat_map(|row| (0..w.ncols()).map(move |col| w[(row, col)])),
                );
                save_values(
                    &mut bytes,
                    info.bias_offset,
                    info.bias_width,
                    b.iter().copied(),
                );
            }
        }
        if self.preconditioners.is_empty() {
            return bytes;
        }
        let mut output = Vec::with_capacity(bytes.len());
        let mut start = 0;
        for info in &self.updates {
            for (i, &(a, b)) in info.relu.fields.iter().enumerate() {
                output.extend(&bytes[start..a]);
                if i == 0 {
                    info.relu
                        .stats
                        .write(&mut output, true)
                        .expect("in-memory statistics");
                }
                start = b;
            }
        }
        output.extend(&bytes[start..]);
        output
    }

    fn backward(
        &self,
        pass: &Tape,
        mut derivatives: Vec<Option<DMatrix<f32>>>,
        gradients: &mut [Option<Gradient>],
        relu_stats: &mut [(Vec<f64>, usize)],
    ) {
        for id in (0..derivatives.len()).rev() {
            let Some(mut dy) = derivatives[id].take() else {
                continue;
            };
            let Operation::Apply { component, inputs } = &self.nodes[id].op else {
                continue;
            };
            let input = pass.inputs[id].as_ref().expect("forward activations");
            let output = &pass.values[id];
            let dx = match &self.components[*component] {
                Component::Affine(w, _) => {
                    if let Some(g) = &mut gradients[*component] {
                        dense::multiply(&dy, false, input, true, &mut g.weights, 1.);
                        g.bias += dy.column_sum();
                        if let Some((left, right)) = &mut g.moments {
                            let (in_state, out_state) =
                                self.preconditioners[*component].as_ref().unwrap();
                            let mut x = DMatrix::from_element(input.nrows() + 1, input.ncols(), 1.);
                            x.rows_mut(0, input.nrows()).copy_from(input);
                            left.add(in_state, &x);
                            right.add(out_state, &dy);
                        }
                    }
                    let mut dx = DMatrix::zeros(w.ncols(), dy.ncols());
                    dense::multiply(w, true, &dy, false, &mut dx, 0.);
                    dx
                }
                Component::Relu(_) => {
                    let (squares, rows) = &mut relu_stats[*component];
                    self.updates[*component]
                        .relu
                        .backward(&mut dy, output, squares, rows);
                    dy
                }
                Component::Normalize { block, target, .. } => {
                    let norm = *block as f32 * target * target;
                    for ((d, x), y) in dy
                        .as_mut_slice()
                        .chunks_exact_mut(*block)
                        .zip(input.as_slice().chunks_exact(*block))
                        .zip(output.as_slice().chunks_exact(*block))
                    {
                        let power = x.iter().map(|v| v * v).sum::<f32>() / norm;
                        let scale = 1. / power.max(1.3552527e-20).sqrt();
                        let projection = if power > 1.3552527e-20 {
                            d.iter().zip(y).map(|(a, b)| a * b).sum::<f32>() / norm
                        } else {
                            0.
                        };
                        for (v, out) in d.iter_mut().zip(y) {
                            *v = scale * (*v - projection * out);
                        }
                    }
                    dy
                }
                Component::LogSoftmax(dim) => {
                    for (d, y) in dy
                        .as_mut_slice()
                        .chunks_exact_mut(*dim)
                        .zip(output.as_slice().chunks_exact(*dim))
                    {
                        let sum = d.iter().sum::<f32>();
                        for (v, log_p) in d.iter_mut().zip(y) {
                            *v -= sum * log_p.exp();
                        }
                    }
                    dy
                }
            };
            let mut row = 0;
            for term in inputs {
                let parent = term.node;
                let dim = self.nodes[parent].dim;
                if matches!(&self.nodes[parent].op, Operation::Apply { .. }) {
                    let upstream = derivatives[parent]
                        .get_or_insert_with(|| DMatrix::zeros(dim, pass.times[parent].len()));
                    for (k, t) in pass.times[id].iter().enumerate() {
                        let index = pass.times[parent]
                            .binary_search(&(t + i64::from(term.offset)))
                            .expect("forward time");
                        let mut col = upstream.column_mut(index);
                        col += dx.column(k).rows(row, dim);
                    }
                }
                row += dim;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sgd(
        &mut self,
        feature_rows: Vec<Vec<Vec<f64>>>,
        ivectors: &[Vec<f32>],
        rows: &[Vec<usize>],
        numerator: &ChainGraph,
        denominator: &ChainGraph,
        output_name: &str,
        deriv_weights: &[Vec<f64>],
        weight: f64,
        xent: f64,
        max_change: f64,
        l2: f64,
        range_scale: f64,
        learning_rate: Option<f32>,
        l2_regularize_factor: f32,
    ) -> PyResult<(f64, f64)> {
        let sequences = feature_rows.len();
        if sequences == 0
            || sequences != rows.len()
            || (!ivectors.is_empty() && ivectors.len() != sequences)
            || (!deriv_weights.is_empty() && deriv_weights.len() != sequences)
            || !weight.is_finite()
            || weight <= 0.
            || [xent, max_change, l2, range_scale]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
            || !l2_regularize_factor.is_finite()
            || l2_regularize_factor < 0.
            || learning_rate.is_some_and(|r| !r.is_finite() || r < 0.)
        {
            return Err(invalid(
                "invalid training minibatch dimensions or hyperparameters",
            ));
        }
        if learning_rate != Some(0.) && self.updates.iter().any(|u| u.orthonormal_constraint != 0.)
        {
            return Err(invalid(
                "training with affine orthonormal constraints is unsupported",
            ));
        }
        let main = *self
            .outputs
            .get(output_name)
            .ok_or_else(|| invalid(format!("missing network output {output_name}")))?;
        let mut outputs = vec![main];
        if xent > 0. {
            let name = format!("{output_name}-xent");
            let aux = *self
                .outputs
                .get(&name)
                .ok_or_else(|| invalid(format!("missing auxiliary output {name}")))?;
            if aux == main || self.nodes[aux].dim != self.nodes[main].dim {
                return Err(invalid("invalid auxiliary output"));
            }
            outputs.push(aux);
        }
        let pdfs = self.nodes[main].dim;
        if pdfs != numerator.num_pdfs() || pdfs != denominator.num_pdfs() {
            return Err(invalid("supervision and output pdf dimensions differ"));
        }
        let mut scores = Vec::new();
        let mut features = Vec::new();
        let mut grids = Vec::new();
        let last = *outputs.iter().max().unwrap();
        let evaluate_only = learning_rate == Some(0.);
        let mut aux_scores = Vec::new();
        let natural = !self.preconditioners.is_empty() && !evaluate_only;
        let mut relu_stats = vec![(Vec::new(), 0); self.components.len()];
        let mut relus = Vec::new();
        if natural {
            for (i, node) in self.nodes.iter().enumerate().take(last + 1) {
                if let Operation::Apply { component, .. } = node.op {
                    if matches!(self.components[component], Component::Relu(_)) {
                        let info = &mut self.updates[component].relu;
                        info.store = !self.rng.next().is_multiple_of(2) || info.stats.count == 0.;
                        relus.push((i, component));
                    }
                }
            }
        }
        for (n, seq) in feature_rows.into_iter().enumerate() {
            let mat = Matrix::from_rows(seq).map_err(invalid)?;
            let ivector = ivectors.get(n).map_or(&[][..], Vec::as_slice);
            if mat.cols != self.input_dim
                || ivector.len() != self.ivector_dim
                || rows[n].is_empty()
                || rows[n].windows(2).any(|t| t[0] >= t[1])
                || rows[n].iter().any(|t| *t >= mat.rows)
            {
                return Err(invalid(
                    "invalid acoustic/i-vector dimensions or output times",
                ));
            }
            let times: Vec<_> = rows[n].iter().map(|&t| t as i64).collect();
            let grid = self.training_grid(&times, &outputs);
            let pass = self.forward(&mat, ivector, Arc::clone(&grid), last, false);
            for &(i, component) in &relus {
                if pass.values[i].ncols() != 0 {
                    self.updates[component].relu.observe(&pass.values[i]);
                }
            }
            if evaluate_only && outputs.len() > 1 {
                aux_scores.extend(pass.values[outputs[1]].iter().copied());
            }
            for (node, t) in self.nodes.iter().zip(pass.times.iter()) {
                if matches!(node.op, Operation::Input)
                    && (t.first().is_some_and(|&v| v < 0)
                        || t.last().is_some_and(|&v| v >= mat.rows as i64))
                {
                    return Err(invalid("chain example has insufficient acoustic context"));
                }
            }
            scores.extend(pass.values[main].iter().map(|&v| f64::from(v)));
            grids.push(grid);
            features.push(mat);
        }
        let frames = scores.len() / pdfs;
        let (num, numerator_occ) = numerator
            .forward_backward(&scores, frames)
            .map_err(invalid)?;
        let mut objective = weight * num;
        let mut auxiliary = 0.;
        if evaluate_only {
            if !aux_scores.is_empty() {
                auxiliary = weight
                    * numerator_occ
                        .iter()
                        .zip(&aux_scores)
                        .map(|(p, v)| p * f64::from(*v))
                        .sum::<f64>();
            }
            let mut start = 0;
            for times in rows {
                let end = start + times.len() * pdfs;
                let seq = &scores[start..end];
                let den = denominator
                    .forward_backward(seq, times.len())
                    .map_err(invalid)?
                    .0;
                objective -= weight * (den + 0.5 * l2 * seq.iter().map(|x| x * x).sum::<f64>());
                start = end;
            }
            return Ok((objective / frames as f64, auxiliary / frames as f64));
        }
        let mut gradients: Vec<_> = self
            .components
            .iter()
            .zip(&self.updates)
            .enumerate()
            .map(|(id, (comp, info))| {
                if info.trainable {
                    let (input, output) = comp.dims();
                    Some(Gradient {
                        weights: DMatrix::zeros(output, input),
                        bias: DVector::zeros(output),
                        moments: self
                            .preconditioners
                            .get(id)
                            .and_then(Option::as_ref)
                            .map(|(i, o)| (natural::Moments::new(i), natural::Moments::new(o))),
                    })
                } else {
                    None
                }
            })
            .collect();
        let range_scale = if natural {
            self.rng.next(); // denominator consistency diagnostic
            let penalize = self.rng.next().is_multiple_of(2);
            for &(_, c) in relus.iter().rev() {
                self.updates[c].relu.prepare_backprop(&mut self.rng);
            }
            if penalize {
                2. * range_scale
            } else {
                0.
            }
        } else {
            range_scale
        };
        let mut at = 0;
        for n in 0..sequences {
            let len = rows[n].len();
            let weights = deriv_weights.get(n).map_or(&[][..], Vec::as_slice);
            if !weights.is_empty()
                && (weights.len() != len || weights.iter().any(|x| !x.is_finite() || *x < 0.))
            {
                return Err(invalid("invalid training frame weights"));
            }
            let pass = self.forward(
                &features[n],
                ivectors.get(n).map_or(&[][..], Vec::as_slice),
                Arc::clone(&grids[n]),
                last,
                true,
            );
            let seq_scores = &scores[at..at + len * pdfs];
            let occ = &numerator_occ[at..at + len * pdfs];
            let (den, den_occ) = denominator
                .forward_backward(seq_scores, len)
                .map_err(invalid)?;
            objective -= weight * (den + 0.5 * l2 * seq_scores.iter().map(|x| x * x).sum::<f64>());
            let mut derivatives = vec![None; pass.values.len()];
            derivatives[main] = Some(DMatrix::from_fn(pdfs, len, |pdf, t| {
                let i = t * pdfs + pdf;
                let score = seq_scores[i];
                let frame_weight = weights.get(t).copied().unwrap_or(1.);
                (frame_weight
                    * (weight * (occ[i] - den_occ[i] - l2 * score)
                        + range_scale * (score.clamp(-30., 30.) - score))) as f32
            }));
            if let Some(&aux) = outputs.get(1) {
                auxiliary += weight
                    * occ
                        .iter()
                        .zip(pass.values[aux].iter())
                        .map(|(p, l)| p * f64::from(*l))
                        .sum::<f64>();
                derivatives[aux] = Some(DMatrix::from_fn(pdfs, len, |pdf, t| {
                    (weights.get(t).copied().unwrap_or(1.) * xent * weight * occ[t * pdfs + pdf])
                        as f32
                }));
            }
            self.backward(&pass, derivatives, &mut gradients, &mut relu_stats);
            at += len * pdfs;
        }
        for (info, (squares, rows)) in self.updates.iter_mut().zip(relu_stats) {
            if rows > 0 {
                let stats = &mut info.relu.stats;
                stats.oderiv_count += rows as f64;
                stats.oderiv_sumsq.resize(squares.len(), 0.);
                for (a, b) in stats.oderiv_sumsq.iter_mut().zip(squares) {
                    *a += b;
                }
            }
        }
        // Compute and validate the whole minibatch update before changing the model.
        let mut norm_squared = 0.;
        for (id, ((g, info), component)) in gradients
            .iter_mut()
            .zip(&self.updates)
            .zip(&self.components)
            .enumerate()
        {
            let Some(g) = g else { continue };
            if let Some((input, output)) = g.moments.take() {
                let (in_state, out_state) = self.preconditioners[id].as_mut().unwrap();
                let cols = g.weights.ncols();
                let mut grad = DMatrix::zeros(g.weights.nrows(), cols + 1);
                grad.columns_mut(0, cols).copy_from(&g.weights);
                grad.column_mut(cols).copy_from(&g.bias);
                in_state.finish(input).apply(&mut grad, false);
                out_state.finish(output).apply(&mut grad, true);
                g.weights.copy_from(&grad.columns(0, cols));
                g.bias.copy_from(&grad.column(cols));
            }
            if let Component::Affine(w, b) = component {
                let decay = 2. * sequences as f32 * l2_regularize_factor * info.l2_regularize;
                if decay != 0. {
                    g.weights -= w * decay;
                    g.bias -= b * decay;
                }
            }
            let rate = learning_rate.map_or(info.rate, |r| r * info.factor);
            let norm =
                (f64::from(g.weights.norm_squared()) + f64::from(g.bias.norm_squared())).sqrt();
            if !norm.is_finite() {
                return Err(invalid(format!(
                    "non-finite parameter gradient for {}",
                    self.component_names[id]
                )));
            }
            let mut scale = f64::from(rate);
            if info.max_change > 0. && scale * norm > f64::from(info.max_change) {
                scale = f64::from(info.max_change) / norm;
            }
            g.weights *= scale as f32;
            g.bias *= scale as f32;
            norm_squared += (scale * norm).powi(2);
        }
        if !norm_squared.is_finite() || !objective.is_finite() || !auxiliary.is_finite() {
            return Err(invalid("non-finite network objective or SGD update"));
        }
        let scale = if max_change > 0. && norm_squared.sqrt() > max_change {
            (max_change / norm_squared.sqrt()) as f32
        } else {
            1.
        };
        for (g, component) in gradients.into_iter().zip(&mut self.components) {
            if let (Some(grad), Component::Affine(w, b)) = (g, component) {
                *w += grad.weights * scale;
                *b += grad.bias * scale;
            }
        }
        Ok((objective / frames as f64, auxiliary / frames as f64))
    }
}
