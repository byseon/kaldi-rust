//! Online CMVN, matrix summation, and PCA from Kaldi's online-feature.cc,
//! matrix-sum.cc and est-pca.cc. Copyright 2012–2014 Johns Hopkins University
//! (Daniel Povey), 2014 Vimal Manohar, Yanqing Sun, Junjie Wang,
//! Daniel Povey, and Korbinian Riedhammer. Licensed under Apache-2.0.
use crate::feature_archive::codec::{decode, Matrix};
use nalgebra::{DMatrix, DVector};
use pyo3::{exceptions::PyValueError, prelude::*};

fn read(data: &[u8]) -> PyResult<Matrix> {
    decode(data).map_err(PyValueError::new_err)
}

fn write(matrix: &Matrix) -> PyResult<Vec<u8>> {
    matrix
        .encode(false, false, 1)
        .map_err(PyValueError::new_err)
}

#[pyclass]
struct _MatrixSum {
    sum: Matrix,
    double: bool,
}

#[pymethods]
impl _MatrixSum {
    #[new]
    fn new(double: bool) -> Self {
        Self {
            sum: Matrix {
                rows: 0,
                cols: 0,
                data: vec![],
            },
            double,
        }
    }

    /// Archive reduction uses double accumulation after conversion to BaseFloat.
    /// Standalone and archive-to-archive sums accumulate in BaseFloat.
    fn add(&mut self, object: &[u8], scale: f32, grow: bool) -> PyResult<bool> {
        let input = read(object)?;
        if self.sum.rows == 0
            || (grow
                && input.rows >= self.sum.rows
                && input.cols >= self.sum.cols
                && (input.rows != self.sum.rows || input.cols != self.sum.cols))
        {
            let mut data = vec![0.; input.data.len()];
            for (r, old) in self.sum.data.chunks(self.sum.cols.max(1)).enumerate() {
                data[r * input.cols..r * input.cols + old.len()].copy_from_slice(old);
            }
            self.sum = Matrix {
                rows: input.rows,
                cols: input.cols,
                data,
            };
        }
        if self.sum.rows != input.rows || self.sum.cols != input.cols {
            return Ok(false);
        }
        for (acc, value) in self.sum.data.iter_mut().zip(input.data) {
            let value = value as f32 * scale;
            *acc = if self.double {
                *acc + f64::from(value)
            } else {
                f64::from(*acc as f32 + value)
            };
        }
        Ok(true)
    }

    fn result(&self, scale: f32) -> PyResult<Vec<u8>> {
        write(&Matrix {
            rows: self.sum.rows,
            cols: self.sum.cols,
            data: self
                .sum
                .data
                .iter()
                .map(|v| f64::from(*v as f32 * scale))
                .collect(),
        })
    }
}

#[pyclass]
struct _OnlineCmvn {
    global: Matrix,
    speaker: Vec<f64>,
    speaker_count: usize,
    window: usize,
    speaker_frames: usize,
    global_frames: usize,
    mean: bool,
    variance: bool,
    skip: Vec<bool>,
}

#[pymethods]
impl _OnlineCmvn {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        global: &[u8],
        window: usize,
        speaker_frames: usize,
        global_frames: usize,
        mean: bool,
        variance: bool,
        skip_dims: Vec<usize>,
    ) -> PyResult<Self> {
        let global = read(global)?;
        if global.rows != 2
            || global.cols < 2
            || global.data[global.cols - 1] <= 0.
            || global.data.iter().any(|x| !x.is_finite())
        {
            return Err(PyValueError::new_err("invalid global CMVN statistics"));
        }
        if window == 0
            || window < speaker_frames
            || speaker_frames < global_frames
            || (variance && !mean)
        {
            return Err(PyValueError::new_err("invalid online CMVN options"));
        }
        let dim = global.cols - 1;
        let mut skip = vec![false; dim];
        for d in skip_dims {
            *skip
                .get_mut(d)
                .ok_or_else(|| PyValueError::new_err("skip dimension out of range"))? = true;
        }
        Ok(Self {
            global,
            speaker: vec![0.; 2 * dim],
            speaker_count: 0,
            window,
            speaker_frames,
            global_frames,
            mean,
            variance,
            skip,
        })
    }

    fn reset_speaker(&mut self) {
        self.speaker.fill(0.);
        self.speaker_count = 0;
    }

    fn limit_speaker(&mut self, max_frames: usize) {
        if self.speaker_count > max_frames {
            let scale = max_frames as f64 / self.speaker_count as f64;
            for x in &mut self.speaker {
                *x *= scale;
            }
            self.speaker_count = max_frames;
        }
    }

    fn apply(&mut self, data: &[u8], carry: bool) -> PyResult<Vec<u8>> {
        let mut input = read(data)?;
        if input.rows == 0 {
            return write(&input);
        }
        let dim = self.global.cols - 1;
        if input.cols != dim {
            return Err(PyValueError::new_err("feature and CMVN dimensions differ"));
        }
        for x in &mut input.data {
            *x = f64::from(*x as f32);
        }
        let mut output = Matrix {
            rows: input.rows,
            cols: dim,
            data: Vec::with_capacity(input.data.len()),
        };
        let mut sums = vec![0.; 2 * dim];
        let mut speaker = self.speaker.clone();
        for (t, frame) in input.data.chunks_exact(dim).enumerate() {
            let current = (t + 1).min(self.window);
            let prior = (self.window - current)
                .min(self.speaker_frames)
                .min(self.speaker_count);
            let background = (self.window - current - prior).min(self.global_frames);
            let speaker_scale = prior as f64 / self.speaker_count.max(1) as f64;
            let global_scale = background as f64 / self.global.data[dim];
            let count = (current + prior + background) as f64;
            for (d, &x) in frame.iter().enumerate() {
                sums[d] += x;
                if self.variance {
                    sums[dim + d] += x * x;
                }
                if t >= self.window {
                    let old = input.data[(t - self.window) * dim + d];
                    sums[d] -= old;
                    if self.variance {
                        sums[dim + d] -= old * old;
                    }
                }
                if carry {
                    speaker[d] += x;
                    if self.variance {
                        speaker[dim + d] += x * x;
                    }
                }
                let mean = (sums[d]
                    + speaker_scale * self.speaker[d]
                    + global_scale * self.global.data[d])
                    / count;
                let value = if self.skip[d] || !self.mean {
                    x as f32
                } else if self.variance {
                    let moment = (sums[dim + d]
                        + speaker_scale * self.speaker[dim + d]
                        + global_scale * self.global.data[self.global.cols + d])
                        / count;
                    let scale = (moment - mean * mean).max(1e-20).sqrt().recip();
                    x as f32 * scale as f32 + (-mean * scale) as f32
                } else {
                    x as f32 - mean as f32
                };
                output.data.push(f64::from(value));
            }
        }
        if carry {
            self.speaker = speaker;
            self.speaker_count += input.rows;
        }
        write(&output)
    }
}

#[pyclass]
#[derive(Default)]
struct _PcaStats {
    count: u64,
    sum: DVector<f64>,
    products: DMatrix<f64>,
}

#[pymethods]
impl _PcaStats {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn add(&mut self, object: &[u8]) -> PyResult<bool> {
        let mut m = read(object)?;
        if m.rows == 0 || (self.count > 0 && self.sum.len() != m.cols) {
            return Ok(false);
        }
        if self.count == 0 {
            self.sum = DVector::zeros(m.cols);
            self.products = DMatrix::zeros(m.cols, m.cols);
        }
        for row in m.data.chunks_exact_mut(m.cols) {
            for (d, x) in row.iter_mut().enumerate() {
                *x = f64::from(*x as f32);
                if !x.is_finite() {
                    return Err(PyValueError::new_err("non-finite PCA feature"));
                }
                self.sum[d] += *x;
            }
        }
        // Kaldi matrices are row-major, so the same buffer holds X-transpose in nalgebra.
        let xt = DMatrix::from_vec(m.cols, m.rows, m.data);
        self.products.gemm(1., &xt, &xt.transpose(), 1.);
        self.count += m.rows as u64;
        Ok(true)
    }

    fn estimate(&self, dim: i32, mean: bool, variance: bool) -> PyResult<(Vec<u8>, Vec<u8>)> {
        let n = self.sum.len();
        if self.count == 0 {
            return Err(PyValueError::new_err("no data accumulated"));
        }
        let keep = if dim <= 0 { n } else { dim as usize };
        if keep > n {
            return Err(PyValueError::new_err(
                "requested PCA dimension exceeds input dimension",
            ));
        }
        let mu = &self.sum / self.count as f64;
        let cov = &self.products / self.count as f64 - &mu * mu.transpose();
        let eig = cov.symmetric_eigen();
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&a, &b| {
            eig.eigenvalues[b]
                .abs()
                .total_cmp(&eig.eigenvalues[a].abs())
        });
        let mut out = Matrix {
            rows: n,
            cols: n + usize::from(mean),
            data: Vec::with_capacity(n * (n + 1)),
        };
        for index in order {
            let scale = if variance {
                eig.eigenvalues[index].max(1e-15).sqrt().recip()
            } else {
                1.
            };
            let row = eig.eigenvectors.column(index) * scale;
            out.data.extend_from_slice(row.as_slice());
            if mean {
                out.data.push(-row.dot(&mu));
            }
        }
        let full = write(&out)?;
        out.rows = keep;
        out.data.truncate(keep * out.cols);
        Ok((write(&out)?, full))
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<_MatrixSum>()?;
    module.add_class::<_OnlineCmvn>()?;
    module.add_class::<_PcaStats>()
}
