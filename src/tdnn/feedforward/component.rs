//! Forward operations and their binary component parameters.
use super::super::raw::binary_vector;
use crate::gmm::BinaryModel;
use crate::train_graph_model::invalid;
use nalgebra::{DMatrix, DVector};
use pyo3::prelude::*;

pub(super) fn token<'a>(r: &mut BinaryModel<'a>) -> PyResult<&'a str> {
    let n =
        r.0.iter()
            .position(|&b| b == b' ')
            .ok_or_else(|| invalid("unterminated nnet3 token"))?;
    let s = std::str::from_utf8(r.take(n)?).map_err(invalid)?;
    r.expect(b" ")?;
    Ok(s)
}

#[derive(Default)]
pub(super) struct Update {
    pub(super) trainable: bool,
    pub(super) natural: bool,
    pub(super) relu: super::rectifier::Nonlinearity,
    pub(super) rank_in: usize,
    pub(super) rank_out: usize,
    pub(super) period: usize,
    pub(super) history: f64,
    pub(super) alpha: f64,
    pub(super) weight_offset: usize,
    pub(super) weight_width: usize,
    pub(super) bias_offset: usize,
    pub(super) bias_width: usize,
    pub(super) rate: f32,
    pub(super) factor: f32,
    pub(super) max_change: f32,
    pub(super) l2_regularize: f32,
    pub(super) orthonormal_constraint: f64,
}

pub(super) enum Component {
    Affine(DMatrix<f32>, DVector<f32>),
    Relu(usize),
    Normalize {
        dim: usize,
        block: usize,
        target: f32,
    },
    LogSoftmax(usize),
}

impl Component {
    pub(super) fn read(
        r: &mut BinaryModel<'_>,
        length: usize,
        update: &mut Update,
    ) -> PyResult<Self> {
        Self::read_fields(r, length, update, |_, _| {})
    }

    pub(super) fn read_fields(
        r: &mut BinaryModel<'_>,
        length: usize,
        update: &mut Update,
        mut field: impl FnMut(&str, &[u8]),
    ) -> PyResult<Self> {
        let kind = token(r)?
            .strip_prefix('<')
            .and_then(|s| s.strip_suffix('>'))
            .ok_or_else(|| invalid("expected nnet3 component type"))?;
        if !matches!(
            kind,
            "AffineComponent"
                | "NaturalGradientAffineComponent"
                | "FixedAffineComponent"
                | "RectifiedLinearComponent"
                | "NormalizeComponent"
                | "LogSoftmaxComponent"
        ) {
            return Err(invalid(format!("unsupported nnet3 component {kind}")));
        }
        update.trainable = matches!(kind, "AffineComponent" | "NaturalGradientAffineComponent");
        update.natural = kind == "NaturalGradientAffineComponent";
        update.factor = 1.;
        update.rate = 0.001;
        let close = format!("</{kind}>");
        let mut weights = None;
        let mut bias = None;
        let mut dim = 0;
        let mut block = 0;
        let mut target = 1.;
        loop {
            let tag = token(r)?;
            if tag == close {
                break;
            }
            let before = r.0;
            match tag {
                "<Dim>" | "<InputDim>" => dim = r.size()?,
                "<BlockDim>" => block = r.size()?,
                "<TargetRms>" => target = r.scalar()? as f32,
                "<LinearParams>" => {
                    update.weight_width = if r.0.starts_with(b"FM ") { 4 } else { 8 };
                    update.weight_offset = length - r.0.len() + 13;
                    let rows = r.dense(true)?;
                    let (n, m) = (rows.len(), rows[0].len());
                    weights = Some(
                        DMatrix::from_iterator(m, n, rows.into_iter().flatten().map(|x| x as f32))
                            .transpose(),
                    );
                }
                "<BiasParams>" => {
                    update.bias_width = if r.0.starts_with(b"FV ") { 4 } else { 8 };
                    update.bias_offset = length - r.0.len() + 8;
                    let rows = r.dense(false)?;
                    bias = Some(DVector::from_iterator(
                        rows[0].len(),
                        rows.into_iter().flatten().map(|x| x as f32),
                    ));
                }
                // These fields only affect gradient updates or diagnostics.
                "<LearningRate>" => update.rate = r.scalar()? as f32,
                "<LearningRateFactor>" => update.factor = r.scalar()? as f32,
                "<MaxChange>" => update.max_change = r.scalar()? as f32,
                "<L2Regularize>" => update.l2_regularize = r.scalar()? as f32,
                "<MaxChangePerSample>" => {
                    r.scalar()?;
                } // obsolete field in older nnet3 models
                "<OrthonormalConstraint>" => update.orthonormal_constraint = r.scalar()?,
                "<RankIn>" => update.rank_in = r.size()?,
                "<RankOut>" => update.rank_out = r.size()?,
                "<UpdatePeriod>" => update.period = r.size()?,
                "<NumSamplesHistory>" => update.history = r.scalar()?,
                "<Alpha>" => update.alpha = r.scalar()?,
                "<ValueAvg>" => update.relu.stats.value_sum = binary_vector(r, b"", dim)?,
                "<DerivAvg>" => update.relu.stats.deriv_sum = binary_vector(r, b"", dim)?,
                "<OderivRms>" => update.relu.stats.oderiv_sumsq = binary_vector(r, b"", dim)?,
                "<Count>" => update.relu.stats.count = r.scalar()?,
                "<OderivCount>" => update.relu.stats.oderiv_count = r.scalar()?,
                "<NumDimsProcessed>" => update.relu.stats.processed = r.scalar()?,
                "<NumDimsSelfRepaired>" => update.relu.stats.repaired = r.scalar()?,
                "<SelfRepairScale>" => update.relu.scale = r.scalar()?,
                "<SelfRepairLowerThreshold>" => update.relu.lower = r.scalar()?,
                "<SelfRepairUpperThreshold>" => update.relu.upper = r.scalar()?,
                "<IsGradient>" => {
                    if !matches!(r.take(1)?, b"T" | b"F") {
                        return Err(invalid("invalid boolean"));
                    }
                }
                "<AddLogStddev>" => {
                    if r.take(1)? != b"F" {
                        return Err(invalid("NormalizeComponent add-log-stddev is unsupported"));
                    }
                }
                other => return Err(invalid(format!("unsupported {kind} field {other}"))),
            }
            if matches!(
                tag,
                "<ValueAvg>"
                    | "<DerivAvg>"
                    | "<OderivRms>"
                    | "<Count>"
                    | "<OderivCount>"
                    | "<NumDimsProcessed>"
                    | "<NumDimsSelfRepaired>"
            ) {
                update
                    .relu
                    .fields
                    .push((length - before.len() - tag.len() - 1, length - r.0.len()));
            }
            field(tag, &before[..before.len() - r.0.len()]);
        }
        update.relu.stats.expand_averages();
        match kind {
            "AffineComponent" | "NaturalGradientAffineComponent" | "FixedAffineComponent" => {
                let w =
                    weights.ok_or_else(|| invalid("affine component has no linear parameters"))?;
                let b = bias.ok_or_else(|| invalid("affine component has no bias parameters"))?;
                if w.nrows() != b.len() {
                    return Err(invalid("affine bias dimension mismatch"));
                }
                Ok(Self::Affine(w, b))
            }
            _ if dim == 0 => Err(invalid("expected a positive component dimension")),
            "RectifiedLinearComponent" => Ok(Self::Relu(dim)),
            "LogSoftmaxComponent" => Ok(Self::LogSoftmax(dim)),
            _ => {
                let block = if block == 0 { dim } else { block };
                if !dim.is_multiple_of(block) || !target.is_finite() || target <= 0. {
                    return Err(invalid("invalid normalization dimensions or target RMS"));
                }
                Ok(Self::Normalize { dim, block, target })
            }
        }
    }

    pub(super) fn dims(&self) -> (usize, usize) {
        match self {
            Self::Affine(w, _) => (w.ncols(), w.nrows()),
            Self::Relu(d) | Self::LogSoftmax(d) | Self::Normalize { dim: d, .. } => (*d, *d),
        }
    }

    pub(super) fn apply(&self, mut values: DMatrix<f32>) -> DMatrix<f32> {
        match self {
            Self::Affine(w, b) => {
                let mut out = DMatrix::zeros(w.nrows(), values.ncols());
                super::dense::multiply(w, false, &values, false, &mut out, 0.);
                for mut frame in out.column_iter_mut() {
                    frame += b;
                }
                out
            }
            Self::Relu(_) => {
                values.apply(|v| *v = v.max(0.));
                values
            }
            Self::Normalize { block, target, .. } => {
                // Kaldi NormalizePerRow bounds the squared normalization factor at 2^-66.
                for row in values.as_mut_slice().chunks_exact_mut(*block) {
                    let power =
                        row.iter().map(|x| x * x).sum::<f32>() / (*block as f32 * target * target);
                    let scale = 1. / power.max(1.3552527e-20).sqrt();
                    for v in row {
                        *v *= scale;
                    }
                }
                values
            }
            Self::LogSoftmax(dim) => {
                for row in values.as_mut_slice().chunks_exact_mut(*dim) {
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let logsum = row.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
                    for v in row {
                        *v = (*v - max) - logsum;
                    }
                }
                values
            }
        }
    }
}
