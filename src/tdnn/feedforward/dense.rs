//! Column-major dense operations used by the feed-forward CPU network.
use nalgebra::DMatrix;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

pub(super) fn multiply(
    a: &DMatrix<f32>,
    trans_a: bool,
    b: &DMatrix<f32>,
    trans_b: bool,
    c: &mut DMatrix<f32>,
    beta: f32,
) {
    let (m, k) = if trans_a {
        (a.ncols(), a.nrows())
    } else {
        a.shape()
    };
    let (inner, n) = if trans_b {
        (b.ncols(), b.nrows())
    } else {
        b.shape()
    };
    assert_eq!(inner, k);
    assert_eq!(c.shape(), (m, n));
    #[cfg(target_os = "macos")]
    if m.min(n).min(k) > 0 && m.max(n).max(k) <= i32::MAX as usize {
        // All three matrices are contiguous, disjoint, column-major allocations.
        unsafe {
            cblas_sgemm(
                102,
                if trans_a { 112 } else { 111 },
                if trans_b { 112 } else { 111 },
                m as i32,
                n as i32,
                k as i32,
                1.,
                a.as_ptr(),
                a.nrows() as i32,
                b.as_ptr(),
                b.nrows() as i32,
                beta,
                c.as_mut_ptr(),
                m as i32,
            );
        }
        return;
    }
    match (trans_a, trans_b) {
        (false, false) => c.gemm(1., a, b, beta),
        (false, true) => c.gemm(1., a, &b.transpose(), beta),
        (true, false) => c.gemm_tr(1., a, b, beta),
        (true, true) => c.gemm_tr(1., a, &b.transpose(), beta),
    }
}
