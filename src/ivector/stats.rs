//! Posterior moments and maximum-likelihood updates for fixed-weight extractors.
//! See Kaldi ivector/ivector-extractor.cc (2013 Daniel Povey, 2015 David
//! Snyder) and matrix/sp-matrix.cc. Apache-2.0.
use super::{
    bad, empty,
    io::{packed, unpack, Reader, Writer},
    sym, Mat, Posterior, VecD, _IvectorExtractor,
};
use crate::feature_archive::codec::decode;
use pyo3::prelude::*;

#[pyclass]
pub(super) struct _IvectorStats {
    gamma: VecD,
    y: Vec<Mat>,
    r: Vec<Mat>,
    scatter: Vec<Mat>,
    count: f64,
    sum: VecD,
    prior_scatter: Mat,
    auxf: f64,
}

fn inverse(m: Mat) -> PyResult<Mat> {
    m.cholesky()
        .map(|c| c.inverse())
        .ok_or_else(|| bad("expected positive definite covariance"))
}

fn project(old: &Mat, y: &Mat, r: &Mat) -> Mat {
    let precondition = Mat::from_diagonal(
        &r.diagonal()
            .map(|x| x.max(f64::MIN_POSITIVE * 1000.).sqrt().recip()),
    );
    let eig = (&precondition * r * &precondition).symmetric_eigen();
    let floor = (eig.eigenvalues.max() / 10000.).max(1e-40);
    let inv = &eig.eigenvectors
        * Mat::from_diagonal(&eig.eigenvalues.map(|x| x.max(floor).recip()))
        * eig.eigenvectors.transpose();
    old + (y - old * r) * &precondition * inv * &precondition
}

fn floored(a: Mat, floor: f64) -> Mat {
    let eig = sym(a).symmetric_eigen();
    &eig.eigenvectors
        * Mat::from_diagonal(&eig.eigenvalues.map(|v| v.max(floor)))
        * eig.eigenvectors.transpose()
}

impl _IvectorStats {
    fn accumulate_one(
        &mut self,
        model: &_IvectorExtractor,
        features: &[u8],
        post: Posterior,
        compute_auxf: bool,
    ) -> PyResult<bool> {
        let feats = decode(features).map_err(bad)?;
        let (k, d, s) = self.shape();
        if feats.rows == 0 || post.len() != feats.rows {
            return Ok(false);
        }
        if feats.cols != d || model.m.len() != k || model.m[0].shape() != (d, s) {
            return Err(bad("incompatible i-vector feature or model shape"));
        }
        let mut occ = VecD::zeros(k);
        let mut x = Mat::zeros(d, k);
        let mut second = if self.scatter.is_empty() {
            vec![]
        } else {
            vec![Mat::zeros(d, d); k]
        };
        for (frame, entries) in feats.data.chunks_exact(d).zip(post) {
            let frame = VecD::from_iterator(d, frame.iter().map(|&v| f64::from(v as f32)));
            let outer = if second.is_empty() {
                empty()
            } else {
                &frame * frame.transpose()
            };
            for (i, weight) in entries {
                if i >= k || weight < 0. || !weight.is_finite() {
                    return Err(bad("invalid component posterior"));
                }
                let w = f64::from(weight);
                occ[i] += w;
                x.column_mut(i).axpy(w, &frame, 1.);
                if !second.is_empty() {
                    second[i].axpy_matrix(w, &outer);
                }
            }
        }
        let mut a = VecD::zeros(s);
        a[0] = model.offset;
        let mut q = Mat::identity(s, s);
        for i in 0..k {
            if occ[i] == 0. {
                continue;
            }
            a += model.linear[i].transpose() * x.column(i);
            q.axpy_matrix(occ[i], &model.quad[i]);
        }
        let chol = q
            .cholesky()
            .ok_or_else(|| bad("singular posterior precision"))?;
        let mu = chol.solve(&a);
        let var = chol.inverse();
        let scatter = &var + &mu * mu.transpose();
        if compute_auxf {
            // The posterior maximizes a'x - x'Qx/2. Integrating it gives
            // the Gaussian log normalizer after accounting for the prior shift.
            let mut aux = 0.5 * (a.dot(&mu) - model.offset.powi(2) - chol.ln_determinant());
            for i in 0..k {
                if occ[i] == 0. {
                    continue;
                }
                let p = &model.inv[i];
                let ldet = p
                    .clone()
                    .cholesky()
                    .ok_or_else(|| bad("invalid residual precision"))?
                    .ln_determinant();
                aux += occ[i]
                    * (model.weights[i].ln()
                        + 0.5 * (ldet - d as f64 * std::f64::consts::TAU.ln()));
                let loss = if second.is_empty() {
                    x.column(i).dot(&(p * x.column(i))) / occ[i] + d as f64 * occ[i]
                } else {
                    p.dot(&second[i])
                };
                aux -= 0.5 * loss;
            }
            self.auxf += aux;
        }
        self.count += 1.;
        self.sum += &mu;
        self.prior_scatter += &scatter;
        for i in 0..k {
            if occ[i] == 0. {
                continue;
            }
            self.gamma[i] += occ[i];
            self.y[i] += x.column(i) * mu.transpose();
            self.r[i].axpy_matrix(occ[i], &scatter);
            if !second.is_empty() {
                self.scatter[i] += &second[i];
            }
        }
        Ok(true)
    }
    fn shape(&self) -> (usize, usize, usize) {
        (self.gamma.len(), self.y[0].nrows(), self.sum.len())
    }
    fn validate(&self) -> PyResult<()> {
        let k = self.gamma.len();
        let s = self.sum.len();
        let d = self.y.first().map_or(0, |m| m.nrows());
        if k == 0
            || d == 0
            || s == 0
            || self.y.len() != k
            || self.r.len() != k
            || (!self.scatter.is_empty() && self.scatter.len() != k)
            || self.prior_scatter.shape() != (s, s)
            || self.y.iter().any(|m| m.shape() != (d, s))
            || self.r.iter().any(|m| m.shape() != (s, s))
            || self.scatter.iter().any(|m| m.shape() != (d, d))
            || self.count < 0.
            || !self.count.is_finite()
            || self.gamma.iter().any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(bad("invalid i-vector accumulator dimensions or counts"));
        }
        Ok(())
    }
    fn update_variances(
        &self,
        m: &[Mat],
        inv: &mut [Mat],
        minimum: f64,
        factor: f64,
    ) -> PyResult<()> {
        let (k, d, _) = self.shape();
        let mut pool = Mat::zeros(d, d);
        let mut count = 0.;
        let mut covs = vec![empty(); k];
        for i in 0..k {
            let n = self.gamma[i];
            if n <= 0. || n < minimum {
                continue;
            }
            let cross = &self.y[i] * m[i].transpose();
            let raw = sym(&self.scatter[i] - &cross - cross.transpose()
                + &m[i] * &self.r[i] * m[i].transpose());
            pool += &raw;
            count += n;
            covs[i] = raw / n;
        }
        if count <= 0. {
            return Err(bad(
                "no Gaussian exceeds minimum occupancy for the variance update",
            ));
        }
        pool *= factor / count;
        let floor = pool.clone().symmetric_eigen().eigenvalues.amax() * 1e-4;
        let reference = floored(pool, floor);
        let scale = reference
            .cholesky()
            .ok_or_else(|| bad("singular variance floor"))?
            .l();
        let whiten = scale
            .clone()
            .try_inverse()
            .ok_or_else(|| bad("singular variance floor"))?;
        for (p, c) in inv.iter_mut().zip(covs) {
            if !c.is_empty() {
                *p = inverse(
                    &scale * floored(&whiten * c * whiten.transpose(), 1.) * scale.transpose(),
                )?;
            }
        }
        Ok(())
    }

    fn update_prior(
        &self,
        m: &mut [Mat],
        inv: &[Mat],
        weights: &VecD,
        diagonalize: bool,
    ) -> PyResult<f64> {
        let s = self.sum.len();
        let mu = &self.sum / self.count;
        let eig = sym(&self.prior_scatter / self.count - &mu * mu.transpose()).symmetric_eigen();
        let t = Mat::from_diagonal(&eig.eigenvalues.map(|v| v.max(1e-7).sqrt().recip()))
            * eig.eigenvectors.transpose();
        let projected = &t * mu;
        let offset = projected.norm();
        if !offset.is_finite() || offset == 0. {
            return Err(bad("invalid i-vector prior offset"));
        }
        let mut reflector = projected / offset;
        reflector[0] -= 1.;
        let mut v = if reflector.norm_squared() > 1e-30 {
            (Mat::identity(s, s)
                - 2. * &reflector * reflector.transpose() / reflector.norm_squared())
                * t
        } else {
            t
        };
        if diagonalize && s > 1 {
            let mut avg = Mat::zeros(s, s);
            for ((m, p), &w) in m.iter().zip(inv).zip(weights.iter()) {
                avg += (m.transpose() * p * m) * w;
            }
            let n = s - 1;
            let t_inv = v
                .view((1, 1), (n, n))
                .into_owned()
                .try_inverse()
                .ok_or_else(|| bad("singular prior transform"))?;
            let eig = sym(t_inv.transpose() * avg.view((1, 1), (n, n)) * t_inv).symmetric_eigen();
            let mut order: Vec<_> = (0..n).collect();
            order.sort_by(|&a, &b| {
                eig.eigenvalues[b]
                    .abs()
                    .total_cmp(&eig.eigenvalues[a].abs())
            });
            let rot = Mat::from_fn(n, n, |i, j| eig.eigenvectors[(j, order[i])]);
            let rotated = rot * v.rows(1, n);
            v.rows_mut(1, n).copy_from(&rotated);
        }
        let vi = v
            .try_inverse()
            .ok_or_else(|| bad("singular prior transform"))?;
        for mat in m {
            *mat = &*mat * &vi;
        }
        Ok(offset)
    }
}

#[pymethods]
impl _IvectorStats {
    #[new]
    fn new(model: &_IvectorExtractor, variances: bool) -> Self {
        let k = model.m.len();
        let (d, s) = model.m[0].shape();
        Self {
            gamma: VecD::zeros(k),
            y: vec![Mat::zeros(d, s); k],
            r: vec![Mat::zeros(s, s); k],
            scatter: if variances {
                vec![Mat::zeros(d, d); k]
            } else {
                vec![]
            },
            count: 0.,
            sum: VecD::zeros(s),
            prior_scatter: Mat::zeros(s, s),
            auxf: 0.,
        }
    }
    fn accumulate(
        &mut self,
        py: Python<'_>,
        model: &_IvectorExtractor,
        features: &[u8],
        post: Posterior,
        compute_auxf: bool,
    ) -> PyResult<bool> {
        py.detach(|| self.accumulate_one(model, features, post, compute_auxf))
    }
    fn merge(&mut self, other: &Self) -> PyResult<()> {
        if self.shape() != other.shape() || self.scatter.len() != other.scatter.len() {
            return Err(bad("incompatible i-vector statistics"));
        }
        self.count += other.count;
        self.sum += &other.sum;
        self.prior_scatter += &other.prior_scatter;
        self.auxf += other.auxf;
        self.gamma += &other.gamma;
        for (a, b) in self
            .y
            .iter_mut()
            .chain(&mut self.r)
            .chain(&mut self.scatter)
            .zip(other.y.iter().chain(&other.r).chain(&other.scatter))
        {
            *a += b;
        }
        Ok(())
    }
    fn estimate(
        &self,
        model: &_IvectorExtractor,
        min_count: f64,
        floor: f64,
        diagonalize: bool,
    ) -> PyResult<_IvectorExtractor> {
        let (k, d, s) = self.shape();
        if model.m.len() != k
            || model.m[0].shape() != (d, s)
            || self.count <= 0.
            || min_count < 0.
            || !(floor > 0. && floor <= 1.)
        {
            return Err(bad("invalid i-vector estimation options or counts"));
        }
        let mut m = model.m.clone();
        let mut inv = model.inv.clone();
        for (i, mat) in m.iter_mut().enumerate() {
            if self.gamma[i] > 0. && self.gamma[i] >= min_count {
                *mat = project(mat, &self.y[i], &self.r[i]);
            }
        }
        if !self.scatter.is_empty() {
            self.update_variances(&m, &mut inv, min_count, floor)?;
        }
        let offset = self.update_prior(&mut m, &inv, &model.weights, diagonalize)?;
        _IvectorExtractor::build(model.weights.clone(), m, inv, offset)
    }
    fn bytes(&self, binary: bool) -> PyResult<Vec<u8>> {
        let mut w = Writer::new(binary);
        w.tag("<IvectorExtractorStats>");
        w.tag("<TotAuxf>");
        w.scalar(self.auxf);
        w.tag("<gamma>");
        w.vec(&self.gamma, false)?;
        w.tag("<Y>");
        w.size(self.y.len())?;
        for m in &self.y {
            w.mat(m, false)?;
        }
        w.tag("<R>");
        let s = self.sum.len();
        let tri = s * (s + 1) / 2;
        let rows: Vec<_> = self.r.iter().flat_map(packed).collect();
        w.mat(&Mat::from_row_slice(self.r.len(), tri, &rows), true)?;
        w.tag("<Q>");
        w.mat(&empty(), true)?;
        w.tag("<G>");
        w.mat(&empty(), false)?;
        w.tag("<S>");
        w.size(self.scatter.len())?;
        for m in &self.scatter {
            w.sym(m, false)?;
        }
        w.tag("<NumIvectors>");
        w.scalar(self.count);
        w.tag("<IvectorSum>");
        w.vec(&self.sum, false)?;
        w.tag("<IvectorScatter>");
        w.sym(&self.prior_scatter, false)?;
        w.tag("</IvectorExtractorStats>");
        Ok(w.data)
    }
    #[staticmethod]
    fn read(data: &[u8]) -> PyResult<Self> {
        let mut f = Reader::new(data)?;
        f.expect("<IvectorExtractorStats>")?;
        f.expect("<TotAuxf>")?;
        let auxf = f.scalar()?;
        f.expect("<gamma>")?;
        let gamma = f.vec()?;
        f.expect("<Y>")?;
        let k = f.size()?;
        if k != gamma.len() || k == 0 {
            return Err(bad("invalid extractor mixture count"));
        }
        let y = (0..k).map(|_| f.mat()).collect::<PyResult<Vec<_>>>()?;
        f.expect("<R>")?;
        let flat = f.mat()?;
        f.expect("<Q>")?;
        if !f.mat()?.is_empty() {
            return Err(bad("expected fixed mixture weights"));
        }
        f.expect("<G>")?;
        if !f.mat()?.is_empty() {
            return Err(bad("expected fixed mixture weights"));
        }
        f.expect("<S>")?;
        let n = f.size()?;
        if n != 0 && n != k {
            return Err(bad("invalid scatter count"));
        }
        let scatter = (0..n).map(|_| f.sym()).collect::<PyResult<_>>()?;
        f.expect("<NumIvectors>")?;
        let count = f.scalar()?;
        f.expect("<IvectorSum>")?;
        let sum = f.vec()?;
        f.expect("<IvectorScatter>")?;
        let prior_scatter = f.sym()?;
        f.expect("</IvectorExtractorStats>")?;
        f.finish()?;
        let s = sum.len();
        if flat.shape() != (k, s * (s + 1) / 2) {
            return Err(bad("invalid packed i-vector scatter matrix"));
        }
        let r = flat
            .row_iter()
            .map(|row| unpack(s, row.transpose().as_slice()))
            .collect();
        let stats = Self {
            gamma,
            y,
            r,
            scatter,
            count,
            sum,
            prior_scatter,
            auxf,
        };
        stats.validate()?;
        Ok(stats)
    }
}

// Adds a scaled dense matrix using column-major contiguous storage.
pub(super) trait AddScaled {
    fn axpy_matrix(&mut self, scale: f64, other: &Mat);
}
impl AddScaled for Mat {
    fn axpy_matrix(&mut self, scale: f64, other: &Mat) {
        for (out, &v) in self.as_mut_slice().iter_mut().zip(other.as_slice()) {
            *out += scale * v;
        }
    }
}
