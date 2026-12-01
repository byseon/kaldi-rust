//! Supervised LDA estimation and Kaldi's centered, float-packed accumulator format.
use crate::feature_archive::codec;
use crate::gmm::{put_size, BinaryModel};
use crate::train_graph_model::invalid;
use nalgebra::{linalg::SymmetricEigen, DMatrix};
use pyo3::{prelude::*, types::PyBytes};
use std::collections::BTreeMap;

#[derive(Default)]
struct Moments {
    classes: usize,
    dim: usize,
    counts: Vec<f64>,
    sums: Vec<f64>,
    scatter: Vec<f64>, // sum(weight * x * x^T), lower triangle in row order
}
impl Moments {
    fn new(classes: usize, dim: usize) -> PyResult<Self> {
        if classes == 0 || dim == 0 {
            return Err(invalid("empty LDA dimensions"));
        }
        let sums = classes
            .checked_mul(dim)
            .ok_or_else(|| invalid("LDA dimension overflow"))?;
        let triangle = dim
            .checked_add(1)
            .and_then(|n| n.checked_mul(dim))
            .ok_or_else(|| invalid("LDA dimension overflow"))?
            / 2;
        Ok(Self {
            classes,
            dim,
            counts: vec![0.; classes],
            sums: vec![0.; sums],
            scatter: vec![0.; triangle],
        })
    }
    fn rank_one(triangle: &mut [f64], row: &[f64], scale: f64) {
        let mut offset = 0;
        for (i, &x) in row.iter().enumerate() {
            let scaled = scale * x;
            let n = i + 1;
            for (acc, &v) in triangle[offset..offset + n].iter_mut().zip(&row[..n]) {
                *acc += scaled * v;
            }
            offset += n;
        }
    }
    fn centered(&self, sign: f64, triangle: &mut [f64]) {
        for (&count, sum) in self.counts.iter().zip(self.sums.chunks_exact(self.dim)) {
            if count != 0. {
                Self::rank_one(triangle, sum, sign / count);
            }
        }
    }
    fn merge(&mut self, other: Self) -> PyResult<()> {
        if self.dim == 0 {
            *self = other;
            return Ok(());
        }
        if (self.classes, self.dim) != (other.classes, other.dim) {
            return Err(invalid("incompatible LDA statistics dimensions"));
        }
        for (a, b) in self
            .counts
            .iter_mut()
            .chain(&mut self.sums)
            .chain(&mut self.scatter)
            .zip(
                other
                    .counts
                    .into_iter()
                    .chain(other.sums)
                    .chain(other.scatter),
            )
        {
            *a += b;
        }
        Ok(())
    }
    fn read(input: &[u8]) -> PyResult<Self> {
        if !input.starts_with(b"\0B") {
            return Self::read_text(std::str::from_utf8(input).map_err(invalid)?);
        }
        let mut r = BinaryModel(input);
        r.expect(b"\0B<LDAACCS> <VECSIZE> ")?;
        let dim = r.size()?;
        r.expect(b"<NUMCLASSES> ")?;
        let classes = r.size()?;
        r.expect(b"<ZERO_ACCS> ")?;
        let counts = r.dense(false)?.remove(0);
        r.expect(b"<FIRST_ACCS> ")?;
        let sums = r.dense(true)?;
        if counts.len() != classes || sums.len() != classes || sums[0].len() != dim {
            return Err(invalid("invalid LDA accumulator dimensions"));
        }
        r.expect(b"<SECOND_ACCS> ")?;
        let width = match r.take(3)? {
            b"FP " => 4,
            b"DP " => 8,
            _ => return Err(invalid("expected a packed LDA covariance matrix")),
        };
        if r.size()? != dim {
            return Err(invalid("invalid second-order LDA dimension"));
        }
        let len = dim
            .checked_add(1)
            .and_then(|n| n.checked_mul(dim))
            .and_then(|n| (n / 2).checked_mul(width))
            .ok_or_else(|| invalid("covariance size overflow"))?;
        let scatter = r
            .take(len)?
            .chunks_exact(width)
            .map(|b| {
                if width == 4 {
                    f32::from_le_bytes(b.try_into().unwrap()) as f64
                } else {
                    f64::from_le_bytes(b.try_into().unwrap())
                }
            })
            .collect();
        r.expect(b"</LDAACCS> ")?;
        Self::restore(
            classes,
            dim,
            counts,
            sums.into_iter().flatten().collect(),
            scatter,
        )
    }
    fn restore(
        classes: usize,
        dim: usize,
        counts: Vec<f64>,
        sums: Vec<f64>,
        mut scatter: Vec<f64>,
    ) -> PyResult<Self> {
        if counts
            .iter()
            .chain(&sums)
            .chain(&scatter)
            .any(|v| !v.is_finite())
        {
            return Err(invalid("non-finite LDA statistic"));
        }
        let mut result = Self {
            classes,
            dim,
            counts,
            sums,
            scatter: Vec::new(),
        };
        result.centered(1., &mut scatter);
        result.scatter = scatter;
        Ok(result)
    }
    fn read_text(text: &str) -> PyResult<Self> {
        let mut t = text.split_whitespace();
        fn tag(t: &mut std::str::SplitWhitespace<'_>, key: &str) -> PyResult<()> {
            if t.next() == Some(key) {
                Ok(())
            } else {
                Err(invalid(format!("expected {key} in LDA stats")))
            }
        }
        fn size(t: &mut std::str::SplitWhitespace<'_>) -> PyResult<usize> {
            t.next()
                .ok_or_else(|| invalid("truncated LDA stats"))?
                .parse()
                .map_err(invalid)
        }
        fn array(
            t: &mut std::str::SplitWhitespace<'_>,
            name: &str,
            n: usize,
        ) -> PyResult<Vec<f64>> {
            tag(t, name)?;
            tag(t, "[")?;
            let mut vals = Vec::new();
            for _ in 0..n {
                vals.push(
                    t.next()
                        .ok_or_else(|| invalid("truncated LDA array"))?
                        .parse()
                        .map_err(invalid)?,
                );
            }
            tag(t, "]")?;
            Ok(vals)
        }
        tag(&mut t, "<LDAACCS>")?;
        tag(&mut t, "<VECSIZE>")?;
        let dim = size(&mut t)?;
        tag(&mut t, "<NUMCLASSES>")?;
        let classes = size(&mut t)?;
        let len = classes
            .checked_mul(dim)
            .filter(|_| dim > 0 && classes > 0)
            .ok_or_else(|| invalid("invalid LDA dimensions"))?;
        let triangular = dim
            .checked_add(1)
            .and_then(|n| n.checked_mul(dim))
            .ok_or_else(|| invalid("covariance size overflow"))?
            / 2;
        let counts = array(&mut t, "<ZERO_ACCS>", classes)?;
        let sums = array(&mut t, "<FIRST_ACCS>", len)?;
        let scatter = array(&mut t, "<SECOND_ACCS>", triangular)?;
        tag(&mut t, "</LDAACCS>")?;
        Self::restore(classes, dim, counts, sums, scatter)
    }
    fn serialize(&self, binary: bool) -> PyResult<Vec<u8>> {
        if self.dim == 0 {
            return Err(invalid("cannot write uninitialized LDA stats"));
        }
        let mut scatter = self.scatter.clone();
        self.centered(-1., &mut scatter);
        let mut out = Vec::new();
        if binary {
            out.extend(b"\0B<LDAACCS> <VECSIZE> ");
            put_size(&mut out, self.dim)?;
            out.extend(b"<NUMCLASSES> ");
            put_size(&mut out, self.classes)?;
            out.extend(b"<ZERO_ACCS> FV ");
            put_size(&mut out, self.classes)?;
            for &x in &self.counts {
                out.extend((x as f32).to_le_bytes());
            }
            out.extend(b"<FIRST_ACCS> FM ");
            put_size(&mut out, self.classes)?;
            put_size(&mut out, self.dim)?;
            for &x in &self.sums {
                out.extend((x as f32).to_le_bytes());
            }
            out.extend(b"<SECOND_ACCS> FP ");
            put_size(&mut out, self.dim)?;
            for &x in &scatter {
                out.extend((x as f32).to_le_bytes());
            }
            out.extend(b"</LDAACCS> ");
        } else {
            use std::io::Write;
            write!(
                out,
                "<LDAACCS> <VECSIZE> {} <NUMCLASSES> {} <ZERO_ACCS> [ ",
                self.dim, self.classes
            )?;
            for &x in &self.counts {
                write!(out, "{} ", x as f32)?;
            }
            write!(out, "]\n<FIRST_ACCS> [")?;
            for row in self.sums.chunks_exact(self.dim) {
                write!(out, "\n ")?;
                for &x in row {
                    write!(out, "{} ", x as f32)?;
                }
            }
            write!(out, "]\n<SECOND_ACCS> [")?;
            let mut pos = 0;
            for row in 0..self.dim {
                write!(out, "\n ")?;
                for &x in &scatter[pos..=pos + row] {
                    write!(out, "{} ", x as f32)?;
                }
                pos += row + 1;
            }
            write!(out, "]\n</LDAACCS> ")?;
        }
        Ok(out)
    }
}

impl Moments {
    fn projection(&self, factor: f32) -> PyResult<(DMatrix<f32>, Vec<f64>, DMatrix<f64>)> {
        let s = self;
        let dim = s.dim;
        let count = s.counts.iter().sum::<f64>();
        if count <= 0. {
            return Err(invalid("nonpositive total LDA count"));
        }
        let mut mean = vec![0.; dim];
        for sum in s.sums.chunks_exact(dim) {
            for (a, b) in mean.iter_mut().zip(sum) {
                *a += b;
            }
        }
        for x in &mut mean {
            *x /= count;
        }
        let mut between = vec![0.; s.scatter.len()];
        s.centered(1., &mut between);
        let mut within = DMatrix::<f64>::zeros(dim, dim);
        let mut bc = DMatrix::<f64>::zeros(dim, dim);
        let mut idx = 0;
        for i in 0..dim {
            for j in 0..=i {
                let b = between[idx] / count - mean[i] * mean[j];
                let w = (s.scatter[idx] - between[idx]) / count;
                bc[(i, j)] = b;
                bc[(j, i)] = b;
                within[(i, j)] = w;
                within[(j, i)] = w;
                idx += 1;
            }
        }
        let chol = within
            .clone()
            .cholesky()
            .or_else(|| {
                let smooth = (1e-3_f64 * within.trace() / dim as f64) as f32;
                for i in 0..dim {
                    within[(i, i)] += f64::from(smooth);
                }
                within.cholesky()
            })
            .ok_or_else(|| invalid("within-class LDA covariance is not positive definite"))?;
        let lower = chol.l();
        let inv = lower
            .clone()
            .try_inverse()
            .ok_or_else(|| invalid("cannot invert LDA Cholesky factor"))?;
        let white = &inv * bc * inv.transpose();
        let eig = SymmetricEigen::try_new(white, 1e-14, 1000 * dim)
            .ok_or_else(|| invalid("LDA eigendecomposition failed to converge"))?;
        let mut order: Vec<_> = (0..dim).collect();
        order.sort_unstable_by(|&i, &j| {
            eig.eigenvalues[j]
                .abs()
                .total_cmp(&eig.eigenvalues[i].abs())
        });
        let projection = eig.eigenvectors.transpose() * inv;
        let full = DMatrix::from_fn(dim, dim, |r, c| {
            let i = order[r];
            let sigma = eig.eigenvalues[i].abs();
            let scale = (((f64::from(factor) + sigma) / (1. + sigma)).sqrt()) as f32;
            projection[(i, c)] as f32 * scale
        });
        Ok((full, mean, lower))
    }
}

fn projection_rows(mat: &DMatrix<f32>, mean: &[f64], offset: bool) -> Matrix {
    mat.row_iter()
        .map(|r| {
            let mut row: Vec<_> = r.iter().copied().collect();
            if offset {
                row.push(
                    -row.iter()
                        .zip(mean)
                        .map(|(v, &m)| v * m as f32)
                        .sum::<f32>(),
                );
            }
            row
        })
        .collect()
}

#[pyclass(name = "_LdaStats")]
pub(crate) struct LdaStats {
    moments: Moments,
    transitions: Vec<usize>,
    nclasses: usize,
    prune: f32,
    random: crate::kaldi_random::Random,
}

impl LdaStats {
    pub(crate) fn accumulate_pdf_rows(
        &mut self,
        classes: usize,
        features: &codec::Matrix,
        posts: Vec<Vec<(u32, f32)>>,
    ) -> PyResult<()> {
        if posts.len() != features.rows
            || features.cols == 0
            || posts
                .iter()
                .flatten()
                .any(|&(label, w)| label == 0 || label as usize > classes || !w.is_finite())
        {
            return Err(invalid("invalid chain posterior dimensions"));
        }
        if self.moments.dim == 0 {
            self.moments = Moments::new(classes, features.cols)?;
        }
        let s = &mut self.moments;
        if s.classes != classes || s.dim != features.cols {
            return Err(invalid("chain LDA dimensions changed"));
        }
        for (row, post) in features.data.chunks_exact(s.dim).zip(posts) {
            let mut sum = 0.;
            for (label, w) in post {
                let weight = f64::from(self.random.prune(w, self.prune));
                if weight == 0. {
                    continue;
                }
                let pdf = label as usize - 1;
                s.counts[pdf] += weight;
                sum += weight;
                for (moment, &x) in s.sums[pdf * s.dim..(pdf + 1) * s.dim].iter_mut().zip(row) {
                    *moment += weight * x;
                }
            }
            if sum > 0. {
                Moments::rank_one(&mut s.scatter, row, sum);
            }
        }
        Ok(())
    }
}

type Matrix = Vec<Vec<f32>>;
#[pymethods]
impl LdaStats {
    #[new]
    #[pyo3(signature=(model=None,rand_prune=0.))]
    pub(crate) fn new(model: Option<&[u8]>, rand_prune: f32) -> PyResult<Self> {
        if !rand_prune.is_finite() || rand_prune < 0. {
            return Err(invalid("invalid random pruning threshold"));
        }
        let transitions = if let Some(bytes) = model {
            let mut r = BinaryModel(bytes);
            r.expect(b"\0B")?;
            r.transitions(0., 0.)?.iter().map(|x| x.pdf).collect()
        } else {
            Vec::new()
        };
        let nclasses = transitions.iter().max().map_or(0, |&p| p + 1);
        Ok(Self {
            moments: Moments::default(),
            transitions,
            nclasses,
            prune: rand_prune,
            random: crate::kaldi_random::Random(1),
        })
    }
    fn accumulate(
        &mut self,
        py: Python<'_>,
        features: &[u8],
        post: Vec<Vec<(usize, f32)>>,
    ) -> PyResult<bool> {
        py.detach(|| {
            let mut x = codec::decode(features).map_err(invalid)?;
            // SequentialBaseFloatMatrixReader also rounds double archives to float.
            for value in &mut x.data {
                *value = f64::from(*value as f32);
            }
            if x.rows != post.len() {
                return Ok(false);
            }
            if x.data.iter().any(|v| !v.is_finite())
                || post
                    .iter()
                    .flatten()
                    .any(|&(tid, w)| tid == 0 || tid > self.transitions.len() || !w.is_finite())
            {
                return Err(invalid(
                    "invalid feature, posterior weight, or transition ID for LDA",
                ));
            }
            if self.moments.dim == 0 {
                self.moments = Moments::new(self.nclasses, x.cols)?;
            }
            if x.cols != self.moments.dim {
                return Err(invalid("feature dimension differs between utterances"));
            }
            let s = &mut self.moments;
            for (row, post) in x.data.chunks_exact(x.cols).zip(post) {
                let mut by_pdf = BTreeMap::new();
                for (tid, w) in post {
                    *by_pdf.entry(self.transitions[tid - 1]).or_insert(0f32) += w;
                }
                for (pdf, w) in by_pdf {
                    let weight = self.random.prune(w, self.prune);
                    if weight == 0. {
                        continue;
                    }
                    let w = f64::from(weight);
                    s.counts[pdf] += w;
                    let offset = pdf * x.cols;
                    for (first, &value) in s.sums[offset..offset + x.cols].iter_mut().zip(row) {
                        *first += w * value;
                    }
                    Moments::rank_one(&mut s.scatter, row, w);
                }
            }
            Ok(true)
        })
    }
    fn feature_transform(
        &self,
        py: Python<'_>,
        target: i32,
        offset: bool,
        factor: f32,
        max_singular: f32,
        auxiliary: bool,
    ) -> PyResult<(Matrix, Matrix)> {
        let dim = self.moments.dim;
        let rows = if target <= 0 { dim } else { target as usize };
        if dim == 0 || rows > dim || factor < 0. || !factor.is_finite() || !max_singular.is_finite()
        {
            return Err(invalid("invalid preconditioning transform options"));
        }
        py.detach(|| {
            let (full, mean, lower) = self.moments.projection(factor)?;
            let mut m = full.rows(0, rows).into_owned();
            if max_singular > 0. {
                let svd = m.clone().svd(true, true);
                if svd.singular_values.iter().any(|&v| v > max_singular) {
                    let clipped = svd.singular_values.map(|v| v.min(max_singular));
                    m = svd.u.unwrap() * DMatrix::from_diagonal(&clipped) * svd.v_t.unwrap();
                }
            }
            let chol = if auxiliary {
                lower
                    .row_iter()
                    .map(|r| r.iter().map(|x| *x as f32).collect())
                    .collect()
            } else {
                vec![]
            };
            Ok((projection_rows(&m, &mean, offset), chol))
        })
    }
    fn bytes<'py>(&self, py: Python<'py>, binary: bool) -> PyResult<Bound<'py, PyBytes>> {
        let data = py.detach(|| self.moments.serialize(binary))?;
        Ok(PyBytes::new(py, &data))
    }
    fn merge_bytes(&mut self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        py.detach(|| self.moments.merge(Moments::read(data)?))
    }
    fn estimate(
        &self,
        py: Python<'_>,
        target: usize,
        offset: bool,
        allow_large: bool,
        factor: f32,
    ) -> PyResult<(Matrix, Matrix)> {
        py.detach(|| {
            let s = &self.moments;
            let dim = s.dim;
            if target == 0
                || target > dim
                || (!allow_large && target >= s.classes)
                || factor < 0.
                || !factor.is_finite()
            {
                return Err(invalid("invalid LDA dimension or within-class factor"));
            }
            let (full, mean, _) = s.projection(factor)?;
            let full = projection_rows(&full, &mean, offset);
            Ok((full[..target].to_vec(), full))
        })
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LdaStats>()
}
