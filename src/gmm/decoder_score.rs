//! Kaldi DecodableAmDiagGmmUnmapped scores, using the float operations in the
//! acoustic-model reader, two SGEMVs, and VectorBase<float>::LogSumExp.
use super::{DiagGmm, Gaussian};
use pyo3::{exceptions::PyValueError, prelude::*};

#[derive(Default)]
pub(crate) struct DecoderFrame {
    values: Vec<f32>,
    squares: Vec<f32>,
}

impl DecoderFrame {
    pub(crate) fn set<T: Copy + Into<f64>>(&mut self, values: &[T]) -> PyResult<()> {
        self.values.clear();
        self.squares.clear();
        // Kaldi calls VectorBase<float>::Pow with a run-time exponent. Darwin
        // powf(x, 2) differs by an ulp from x*x for some inputs. Preserve the
        // library operation instead of letting LLVM fold a literal exponent.
        let power = std::hint::black_box(2.0_f32);
        for &value in values {
            let x = value.into() as f32;
            if !x.is_finite() {
                return Err(PyValueError::new_err("expected finite float32 features"));
            }
            self.values.push(x);
            self.squares.push(x.powf(power));
        }
        Ok(())
    }
}

pub(super) struct NaturalGaussian {
    linear: Vec<f32>,
    precision: Vec<f32>,
    constant: f32,
}

impl NaturalGaussian {
    fn from_gaussian(g: &Gaussian) -> Self {
        let mut linear = Vec::with_capacity(g.mean.len());
        let mut precision = Vec::with_capacity(g.mean.len());
        let offset = (-0.5 * std::f64::consts::TAU.ln() * g.mean.len() as f64) as f32;
        let mut constant = (g.weight as f32).ln() + offset;
        for (&m, &v) in g.mean.iter().zip(&g.variance) {
            // A Kaldi model stores these two natural parameters directly.
            // Reversing the f64 moment conversion recovers its f32 values.
            let p = v.recip() as f32;
            let h = (m / v) as f32;
            linear.push(h);
            precision.push(p);
            let h = f64::from(h);
            let term = 0.5 * f64::from(p.ln()) - 0.5 * h * h / f64::from(p);
            constant = (f64::from(constant) + term) as f32;
        }
        Self {
            linear,
            precision,
            constant,
        }
    }
}

// Four SIMD vectors of four accumulators process each 32-float block in the
// reference arm64 OpenBLAS SGEMV transpose kernel. Row-major no-transpose
// CBLAS dispatches to this kernel. Keep its reduction order explicit in Rust
// so the result also has deterministic rounding away from that BLAS build.
#[inline(always)]
fn dot(x: &[f32], y: &[f32]) -> f32 {
    // One full block and one tail, with the same FMA and reduction order
    // as the generic loop. Fixed bounds let LLVM unroll common LDA models.
    if x.len() == 40 && y.len() == 40 {
        let mut lanes = [0f32; 16];
        for i in 0..16 {
            lanes[i] = x[i + 16].mul_add(y[i + 16], x[i].mul_add(y[i], 0.0));
        }
        let mut partial = [0f32; 8];
        for i in 0..8 {
            partial[i] = x[i + 32].mul_add(y[i + 32], lanes[i] + lanes[i + 8]);
        }
        return reduce(partial);
    }
    dot_generic(x, y)
}

#[inline(always)]
fn dot_generic(x: &[f32], y: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    let blocks = x.len() / 32 * 32;
    for (a, b) in x[..blocks]
        .chunks_exact(16)
        .zip(y[..blocks].chunks_exact(16))
    {
        for i in 0..16 {
            lanes[i] = a[i].mul_add(b[i], lanes[i]);
        }
    }
    let mut partial = [0f32; 8];
    for i in 0..8 {
        partial[i] = lanes[i] + lanes[i + 8];
    }
    let tail = x.len() / 8 * 8;
    for (a, b) in x[blocks..tail]
        .chunks_exact(8)
        .zip(y[blocks..tail].chunks_exact(8))
    {
        for i in 0..8 {
            partial[i] = a[i].mul_add(b[i], partial[i]);
        }
    }
    let mut sum = reduce(partial);
    for (&a, &b) in x[tail..].iter().zip(&y[tail..]) {
        sum = a.mul_add(b, sum);
    }
    sum
}

#[inline(always)]
fn reduce(partial: [f32; 8]) -> f32 {
    let even = (partial[0] + partial[2]) + (partial[4] + partial[6]);
    let odd = (partial[1] + partial[3]) + (partial[5] + partial[7]);
    even + odd
}

// Dispatch once per mixture. In a portable x86-64 wheel, scalar mul_add
// otherwise calls a helper for every lane of both dot products.
fn component_scores(
    gaussian: &[NaturalGaussian],
    frame: &DecoderFrame,
    scores: &mut Vec<f32>,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: both features required by the specialized function were detected above.
        return unsafe { component_scores_fma(gaussian, frame, scores) };
    }
    component_scores_impl(gaussian, frame, scores)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn component_scores_fma(
    gaussian: &[NaturalGaussian],
    frame: &DecoderFrame,
    scores: &mut Vec<f32>,
) -> f32 {
    component_scores_impl(gaussian, frame, scores)
}

// Inline into both targets so LLVM can fuse the same operations without
// changing the reduction order or enabling fast math.
#[inline(always)]
fn component_scores_impl(
    gaussian: &[NaturalGaussian],
    frame: &DecoderFrame,
    scores: &mut Vec<f32>,
) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for g in gaussian {
        let mean_term = g.constant + dot(&g.linear, &frame.values);
        let score = (-0.5f32).mul_add(dot(&g.precision, &frame.squares), mean_term);
        best = best.max(score);
        scores.push(score);
    }
    best
}

impl DiagGmm {
    pub(crate) fn decoder_score(
        &self,
        frame: &DecoderFrame,
        scores: &mut Vec<f32>,
        prune: f32,
    ) -> PyResult<f32> {
        if frame.values.len() != self.dim() {
            return Err(PyValueError::new_err("feature and model dimensions differ"));
        }
        let gaussian = self.decoder_parameters.get_or_init(|| {
            self.components
                .iter()
                .map(NaturalGaussian::from_gaussian)
                .collect()
        });
        scores.clear();
        let best = component_scores(gaussian, frame, scores);
        let mut cutoff = best + f32::EPSILON.ln();
        if prune > 0. {
            cutoff = cutoff.max(best - prune);
        }
        let mass: f64 = scores
            .iter()
            .filter(|&&s| s >= cutoff)
            .map(|&s| f64::from((s - best).exp()))
            .sum();
        let score = (f64::from(best) + mass.ln()) as f32;
        if !score.is_finite() {
            return Err(PyValueError::new_err("invalid decoder log likelihood"));
        }
        Ok(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatched_scores_match_portable_bits() {
        let mut seed = 42u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as f32 / 2147483648.0) - 1.0
        };
        // Exercise the English model's 40 dimensions and each block/tail case.
        for dim in 1..=97 {
            let values: Vec<_> = (0..dim).map(|_| next()).collect();
            let frame = DecoderFrame {
                squares: values.iter().map(|x| x * x).collect(),
                values,
            };
            let gaussian: Vec<_> = (0..17)
                .map(|_| NaturalGaussian {
                    linear: (0..dim).map(|_| next()).collect(),
                    precision: (0..dim).map(|_| next().abs()).collect(),
                    constant: next(),
                })
                .collect();
            for g in &gaussian {
                assert_eq!(
                    dot(&g.linear, &frame.values).to_bits(),
                    dot_generic(&g.linear, &frame.values).to_bits()
                );
            }
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            let best = component_scores_impl(&gaussian, &frame, &mut expected);
            let dispatched = component_scores(&gaussian, &frame, &mut actual);
            assert_eq!(best.to_bits(), dispatched.to_bits(), "dimension {dim}");
            assert_eq!(expected.len(), actual.len());
            for (a, b) in expected.iter().zip(&actual) {
                assert_eq!(a.to_bits(), b.to_bits(), "dimension {dim}");
            }
        }
    }
}
