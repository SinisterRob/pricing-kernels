//! Pure-Rust dense linear algebra helpers for Cholesky factorization and matrix equations.

use crate::error::PricingError;

/// Compute the lower-triangular Cholesky factor `L` of symmetric positive-definite
/// `dim × dim` matrix `a` in row-major layout (`A = L L^T`).
///
/// Only the lower triangle (including the diagonal) of `a` is read; the caller
/// is responsible for `a` being symmetric.
fn cholesky_lower(a: &[f64], dim: usize) -> Result<Vec<f64>, PricingError> {
    if dim == 0 || dim.checked_mul(dim) != Some(a.len()) {
        return Err(PricingError::DimensionMismatch(
            "matrix slice size does not match dim * dim",
        ));
    }
    for i in 0..dim {
        let d = a[i * dim + i];
        if !d.is_finite() {
            return Err(PricingError::InvalidParameter(
                "matrix contains non-finite entry",
            ));
        }
        if d <= 0.0 {
            return Err(PricingError::SingularMatrix(
                "matrix is not positive definite: diagonal non-positive",
            ));
        }
    }
    let mut l = vec![0.0; dim * dim];
    for i in 0..dim {
        let row_tol = 1e-14 * a[i * dim + i];
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            if !sum.is_finite() {
                return Err(PricingError::InvalidParameter(
                    "matrix contains non-finite entry",
                ));
            }
            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= row_tol {
                    return Err(PricingError::SingularMatrix(
                        "matrix is not positive definite: breakdown in diagonal",
                    ));
                }
                l[i * dim + j] = sum.sqrt();
            } else {
                l[i * dim + j] = sum / l[j * dim + j];
            }
        }
    }
    Ok(l)
}

/// Solve lower-triangular `L y = b` by forward substitution into `y`.
///
/// `l` must be a factor returned by [`cholesky_lower`] (positive diagonal) and `b`, `y`
/// must have length `dim`; only checked in debug builds.
fn solve_lower_into(l: &[f64], dim: usize, b: &[f64], y: &mut [f64]) {
    debug_assert!(l.len() == dim * dim && b.len() == dim && y.len() == dim);
    for i in 0..dim {
        let mut sum = b[i];
        for (lij, &yk) in l[i * dim..i * dim + i].iter().zip(&y[..i]) {
            sum -= lij * yk;
        }
        y[i] = sum / l[i * dim + i];
    }
}

/// Solve upper-triangular `L^T x = y` (where `L` is lower-triangular) by back
/// substitution into `x`. Same preconditions as [`solve_lower_into`].
fn solve_upper_transpose_into(l: &[f64], dim: usize, y: &[f64], x: &mut [f64]) {
    debug_assert!(l.len() == dim * dim && y.len() == dim && x.len() == dim);
    for i in (0..dim).rev() {
        let mut sum = y[i];
        for k in (i + 1)..dim {
            sum -= l[k * dim + i] * x[k];
        }
        x[i] = sum / l[i * dim + i];
    }
}

/// Solve `A x = b` for symmetric positive-definite row-major `dim × dim` matrix `A`
/// via its Cholesky factor (`L y = b`, then `L^T x = y`).
pub fn cholesky_solve(a: &[f64], dim: usize, b: &[f64]) -> Result<Vec<f64>, PricingError> {
    let l = cholesky_lower(a, dim)?;
    if b.len() != dim {
        return Err(PricingError::DimensionMismatch(
            "right-hand side length does not match dim",
        ));
    }
    let mut y = vec![0.0; dim];
    let mut x = vec![0.0; dim];
    solve_lower_into(&l, dim, b, &mut y);
    solve_upper_transpose_into(&l, dim, &y, &mut x);
    Ok(x)
}

/// Invert a symmetric positive-definite `dim × dim` matrix `A` using Cholesky factor `L`.
///
/// Computes lower-triangular `L^{-1}` directly (O(dim^3 / 6) flops) and forms
/// `A^{-1} = L^{-T} L^{-1}` with contiguous dot products. The result is exactly
/// symmetric.
pub fn cholesky_invert(a: &[f64], dim: usize) -> Result<Vec<f64>, PricingError> {
    let l = cholesky_lower(a, dim)?;
    // `l_inv_cm[col * dim + row]` (row >= col) holds L^{-1} column-major so that
    // A^{-1}_{i, j} = sum_{k >= max(i, j)} L^{-1}_{k, i} L^{-1}_{k, j} is a contiguous dot product.
    let mut l_inv_cm = vec![0.0; dim * dim];
    for col in 0..dim {
        let base = col * dim;
        l_inv_cm[base + col] = 1.0 / l[col * dim + col];
        for row in (col + 1)..dim {
            let l_row = &l[row * dim + col..row * dim + row];
            let inv_col = &l_inv_cm[base + col..base + row];
            let mut sum = 0.0;
            for (&lrk, &yk) in l_row.iter().zip(inv_col.iter()) {
                sum -= lrk * yk;
            }
            l_inv_cm[base + row] = sum / l[row * dim + row];
        }
    }

    let mut inv = vec![0.0; dim * dim];
    for i in 0..dim {
        let col_i = &l_inv_cm[i * dim..(i + 1) * dim];
        for j in i..dim {
            let col_j = &l_inv_cm[j * dim..(j + 1) * dim];
            let mut acc = 0.0;
            for (&a_ki, &a_kj) in col_i[j..].iter().zip(col_j[j..].iter()) {
                acc += a_ki * a_kj;
            }
            inv[i * dim + j] = acc;
            inv[j * dim + i] = acc;
        }
    }
    Ok(inv)
}

/// Reusable workspace for allocation-free column-major Householder QR WLS solves
/// (unpenalized or L2 Ridge-augmented) inside iterative loops such as GLM IRLS.
#[derive(Debug, Default)]
pub(crate) struct QrWorkspace {
    /// Column-major `m × p` weighted/augmented matrix (`col j` at `j * m .. (j + 1) * m`).
    a_cm: Vec<f64>,
    b: Vec<f64>,
    sqrt_w: Vec<f64>,
    v: Vec<f64>,
    /// Row-major `p × p` copy of upper-triangular `R` for contiguous back-sub / `R^{-1}`.
    r_rm: Vec<f64>,
    /// Column-major `p × p` inverse `R^{-1}`.
    r_inv_cm: Vec<f64>,
    /// Euclidean norms of the `p` columns of `a_cm` before factorization (rank test scale).
    col_norm: Vec<f64>,
}

impl QrWorkspace {
    pub(crate) fn with_capacity(m: usize, p: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_dims(m, m, p);
        ws
    }

    /// Size every buffer for an `m × p` (augmented) system with `n` data rows.
    #[inline]
    fn ensure_dims(&mut self, m: usize, n: usize, p: usize) {
        self.a_cm.resize(m * p, 0.0);
        self.b.resize(m, 0.0);
        self.sqrt_w.resize(n, 0.0);
        self.v.resize(m, 0.0);
        self.r_rm.resize(p * p, 0.0);
        self.r_inv_cm.resize(p * p, 0.0);
        self.col_norm.resize(p, 0.0);
    }
}

/// Relative rank tolerance of the Householder QR: column `k` is declared linearly dependent on
/// columns `0..k` when `|R_kk| <= QR_RANK_RTOL * ||a_k||_2` (the sine of the angle between
/// `a_k` and the span of the preceding columns). Comparing each `R_kk` with its own original
/// column norm (as LINPACK `dqrdc2` used by R `lm`/`glm` does) makes the test invariant to
/// column scaling, so rescaling a covariate by `1e12` or `1e-13` cannot trigger a false
/// [`PricingError::SingularMatrix`]. Norms are computed with infinity-norm scaling, so this
/// holds across the whole finite `f64` range, not only for moderate magnitudes.
const QR_RANK_RTOL: f64 = 1e-12;

/// Largest absolute entry of `x` and the sum of squares of `x / max_abs`.
///
/// `max_abs * sum_sq.sqrt()` is the Euclidean norm without the overflow (entries
/// above ~1e154) or underflow (below ~1e-154) of squaring raw entries. A NaN entry
/// makes `max_abs` NaN; an infinite one makes it infinite. Callers check
/// `max_abs.is_finite()`. An all-zero slice returns `(0.0, 0.0)`.
#[inline]
fn scaled_sum_sq(x: &[f64]) -> (f64, f64) {
    let max_abs = x.iter().fold(0.0_f64, |m, &v| {
        if v.is_nan() || v.abs() > m {
            v.abs()
        } else {
            m
        }
    });
    if !max_abs.is_finite() || max_abs == 0.0 {
        return (max_abs, 0.0);
    }
    let sum_sq = x
        .iter()
        .map(|&v| {
            let s = v / max_abs;
            s * s
        })
        .sum();
    (max_abs, sum_sq)
}

/// Apply the Householder reflector `H = I - tau v v^T` to `x` in place.
#[inline]
fn apply_householder(v: &[f64], tau: f64, x: &mut [f64]) {
    let mut dot = 0.0;
    for (&vi, &xi) in v.iter().zip(x.iter()) {
        dot += vi * xi;
    }
    let scale = tau * dot;
    for (xi, &vi) in x.iter_mut().zip(v.iter()) {
        *xi -= scale * vi;
    }
}

fn qr_factorize_a_cm_in_place(
    m: usize,
    p: usize,
    ws: &mut QrWorkspace,
    apply_rhs: bool,
) -> Result<(), PricingError> {
    for k in 0..p {
        let (max_abs, sum_sq) = scaled_sum_sq(&ws.a_cm[k * m..(k + 1) * m]);
        if !max_abs.is_finite() {
            return Err(PricingError::InvalidParameter(
                "design matrix contains non-finite entry",
            ));
        }
        ws.col_norm[k] = max_abs * sum_sq.sqrt();
    }

    for k in 0..p {
        let len = m - k;
        let col_k_start = k * m + k;
        let tail = col_k_start + 1..col_k_start + len;

        // The reflector is built from the column scaled by its infinity norm, so neither
        // squaring nor `tau` can overflow or underflow; `H` itself is invariant to that scaling.
        let (max_abs, sum_sq) = scaled_sum_sq(&ws.a_cm[col_k_start..col_k_start + len]);
        if !max_abs.is_finite() {
            return Err(PricingError::InvalidParameter(
                "QR diagonal overflowed to non-finite",
            ));
        }
        if max_abs == 0.0 {
            return Err(PricingError::SingularMatrix(
                "design matrix is rank-deficient or collinear",
            ));
        }
        let x0 = ws.a_cm[col_k_start];

        let mut sub_sq = 0.0;
        for (dst, &src) in ws.v[1..len].iter_mut().zip(ws.a_cm[tail.clone()].iter()) {
            let s = src / max_abs;
            *dst = s;
            sub_sq += s * s;
        }
        if sub_sq <= 1e-30 * sum_sq {
            // Already upper-triangular to working precision: H = I and R_kk = x0.
            ws.a_cm[tail].fill(0.0);
            continue;
        }

        let norm = max_abs * sum_sq.sqrt();
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        ws.v[0] = (x0 - alpha) / max_abs;
        let tau = 2.0 / (ws.v[0] * ws.v[0] + sub_sq);

        ws.a_cm[col_k_start] = alpha;
        ws.a_cm[tail].fill(0.0);

        let v = &ws.v[..len];
        for j in (k + 1)..p {
            let col_j_start = j * m + k;
            apply_householder(v, tau, &mut ws.a_cm[col_j_start..col_j_start + len]);
        }
        if apply_rhs {
            apply_householder(v, tau, &mut ws.b[k..m]);
        }
    }

    for k in 0..p {
        let d = ws.a_cm[k * m + k].abs();
        if !d.is_finite() {
            return Err(PricingError::InvalidParameter(
                "QR diagonal overflowed to non-finite",
            ));
        }
        if !(d > QR_RANK_RTOL * ws.col_norm[k]) {
            return Err(PricingError::SingularMatrix(
                "design matrix is rank-deficient or collinear",
            ));
        }
    }

    Ok(())
}

/// Back-substitute `R beta = (Q^T b)[0..p]` from a factored workspace (column stride `m`).
#[inline]
fn back_substitute_r(ws: &QrWorkspace, m: usize, p: usize, beta: &mut [f64]) {
    for i in (0..p).rev() {
        let mut sum = ws.b[i];
        for j in (i + 1)..p {
            sum -= ws.a_cm[j * m + i] * beta[j];
        }
        beta[i] = sum / ws.a_cm[i * m + i];
    }
}

/// Form `R^{-1} R^{-T}` (row-major `p × p`) from the `R` factor held in `ws.a_cm`
/// (column stride `m`), leaving column-major `R^{-1}` in `ws.r_inv_cm`.
fn r_inv_r_inv_t(ws: &mut QrWorkspace, m: usize, p: usize) -> Vec<f64> {
    for row in 0..p {
        let r_dst = &mut ws.r_rm[row * p..row * p + p];
        for col in row..p {
            r_dst[col] = ws.a_cm[col * m + row];
        }
    }

    ws.r_inv_cm.fill(0.0);
    for col in 0..p {
        let inv_col_base = col * p;
        ws.r_inv_cm[inv_col_base + col] = 1.0 / ws.r_rm[col * p + col];
        for row in (0..col).rev() {
            let r_row = &ws.r_rm[(row * p + row + 1)..=(row * p + col)];
            let inv_col = &ws.r_inv_cm[(inv_col_base + row + 1)..=(inv_col_base + col)];
            let mut sum = 0.0;
            for (&rik, &yk) in r_row.iter().zip(inv_col.iter()) {
                sum -= rik * yk;
            }
            ws.r_inv_cm[inv_col_base + row] = sum / ws.r_rm[row * p + row];
        }
    }

    // sum_k c_k c_k^T over contiguous column slices `c_k` of R^{-1} (upper triangle, then mirror).
    let mut out = vec![0.0; p * p];
    for k in 0..p {
        let c_k = &ws.r_inv_cm[(k * p)..=(k * p + k)];
        for i in 0..=k {
            let ci = c_k[i];
            let dst = &mut out[(i * p + i)..=(i * p + k)];
            for (d, &cj) in dst.iter_mut().zip(c_k[i..].iter()) {
                *d += ci * cj;
            }
        }
    }
    for i in 0..p {
        for j in (i + 1)..p {
            out[j * p + i] = out[i * p + j];
        }
    }
    out
}

/// Weight, optionally Ridge-augment, and factorize `[W^{1/2} X; sqrt(lambda) D]` into `ws`,
/// returning the augmented row count `m`.
///
/// `D` selects the penalized coefficients: all of them when `penalize_intercept`, otherwise
/// all but column `0`, which must therefore be the intercept.
#[allow(clippy::too_many_arguments)]
fn qr_factorize_weighted_ridge_cm_into(
    x_cm: &[f64],
    y: Option<&[f64]>,
    weights: &[f64],
    n: usize,
    p: usize,
    ridge_lambda: f64,
    penalize_intercept: bool,
    ws: &mut QrWorkspace,
) -> Result<usize, PricingError> {
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        return Err(PricingError::InvalidParameter(
            "ridge_lambda must be finite and non-negative",
        ));
    }
    let start = usize::from(!penalize_intercept);
    let n_pen = if ridge_lambda > 0.0 && start < p {
        p - start
    } else {
        0
    };
    let m = n + n_pen;
    if n == 0 || p == 0 || p > m || n.checked_mul(p) != Some(x_cm.len()) || weights.len() != n {
        return Err(PricingError::DimensionMismatch(
            "invalid dimensions for QR weighted least squares",
        ));
    }
    if y.is_some_and(|yv| yv.len() != n) {
        return Err(PricingError::DimensionMismatch(
            "response vector length does not match n",
        ));
    }

    ws.ensure_dims(m, n, p);

    for i in 0..n {
        let w = weights[i];
        let yi = y.map_or(0.0, |yv| yv[i]);
        if !w.is_finite() || w < 0.0 || !yi.is_finite() {
            return Err(PricingError::InvalidParameter(if y.is_some() {
                "WLS requires finite non-negative weights and finite responses"
            } else {
                "WLS requires finite non-negative weights"
            }));
        }
        let sw = w.sqrt();
        ws.sqrt_w[i] = sw;
        ws.b[i] = sw * yi;
    }
    ws.b[n..m].fill(0.0);

    let sqrt_lam = ridge_lambda.sqrt();
    for (j, (dst, src)) in ws
        .a_cm
        .chunks_exact_mut(m)
        .zip(x_cm.chunks_exact(n))
        .enumerate()
    {
        for ((d, &s), &w) in dst[..n].iter_mut().zip(src).zip(&ws.sqrt_w) {
            *d = w * s;
        }
        dst[n..].fill(0.0);
        if n_pen > 0 && j >= start {
            dst[n + (j - start)] = sqrt_lam;
        }
    }

    qr_factorize_a_cm_in_place(m, p, ws, y.is_some())?;
    Ok(m)
}

/// Zero-allocation Householder QR weighted least squares (with optional L2 Ridge augmentation)
/// from pre-validated column-major `x_cm`, writing `beta` into `beta_out`.
///
/// `ridge_lambda` must be finite and non-negative; with `penalize_intercept = false`,
/// column `0` of `x_cm` is treated as the unpenalized intercept.
#[allow(clippy::too_many_arguments)]
pub(crate) fn weighted_least_squares_qr_ridge_cm_beta_into(
    x_cm: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ridge_lambda: f64,
    penalize_intercept: bool,
    ws: &mut QrWorkspace,
    beta_out: &mut [f64],
) -> Result<(), PricingError> {
    if beta_out.len() != p {
        return Err(PricingError::DimensionMismatch(
            "beta_out length does not match p",
        ));
    }
    let m = qr_factorize_weighted_ridge_cm_into(
        x_cm,
        Some(y),
        weights,
        n,
        p,
        ridge_lambda,
        penalize_intercept,
        ws,
    )?;
    back_substitute_r(ws, m, p, beta_out);
    Ok(())
}

/// Factorize `[W^{1/2} X; sqrt(lambda) D]` and return `(X^T W X + Lambda)^{-1} = R^{-1} R^{-T}`
/// in row-major `p × p` layout.
///
/// Same `ridge_lambda` / `penalize_intercept` contract as
/// [`weighted_least_squares_qr_ridge_cm_beta_into`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn weighted_least_squares_qr_ridge_cm_cov(
    x_cm: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ridge_lambda: f64,
    penalize_intercept: bool,
    ws: &mut QrWorkspace,
) -> Result<Vec<f64>, PricingError> {
    let m = qr_factorize_weighted_ridge_cm_into(
        x_cm,
        None,
        weights,
        n,
        p,
        ridge_lambda,
        penalize_intercept,
        ws,
    )?;
    Ok(r_inv_r_inv_t(ws, m, p))
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 8;
    const P: usize = 3;

    /// Column-major `[1, t, z]` design and a quadratic response. With `collinear`,
    /// `z = s (1 + 2t)` perturbed by one ulp (numerically dependent); otherwise
    /// `z = s ((t^2 mod 5) + 0.3 t)` (independent).
    fn design_cm(s: f64, collinear: bool) -> (Vec<f64>, Vec<f64>) {
        let mut x = vec![0.0; N * P];
        let mut y = Vec::with_capacity(N);
        for i in 0..N {
            let t = i as f64;
            x[i] = 1.0;
            x[N + i] = t;
            x[2 * N + i] = if collinear {
                (1.0 + 2.0 * t) * s * (1.0 + f64::EPSILON * ((i % 3) as f64 - 1.0))
            } else {
                ((t * t) % 5.0 + 0.3 * t) * s
            };
            y.push(1.0 + 0.5 * t + 0.1 * t * t);
        }
        (x, y)
    }

    fn wls(x: &[f64], y: &[f64], lambda: f64) -> Result<Vec<f64>, PricingError> {
        let mut ws = QrWorkspace::default();
        let mut beta = vec![0.0; P];
        weighted_least_squares_qr_ridge_cm_beta_into(
            x, y, &[1.0; N], N, P, lambda, false, &mut ws, &mut beta,
        )?;
        Ok(beta)
    }

    fn assert_rel(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol * b.abs().max(1e-300), "{a} vs {b}");
    }

    #[test]
    fn linalg_rejects_mismatched_and_non_finite_inputs() {
        assert!(cholesky_invert(&[1.0, f64::NAN, f64::NAN, 1.0], 2).is_err());
        assert!(cholesky_solve(&[1.0, 0.0, 0.0, 1.0], 2, &[1.0]).is_err());
        assert!(matches!(
            cholesky_lower(&[f64::NAN, 0.0, 0.0, 1.0], 2),
            Err(PricingError::InvalidParameter(_))
        ));
    }

    #[test]
    fn cholesky_solve_matches_hand_solution() {
        // [4 2; 2 3] x = [2; 1] -> x = [0.5, 0].
        let x = cholesky_solve(&[4.0, 2.0, 2.0, 3.0], 2, &[2.0, 1.0]).unwrap();
        assert!((x[0] - 0.5).abs() < 1e-15 && x[1].abs() < 1e-15, "{x:?}");
    }

    #[test]
    fn cholesky_invert_is_symmetric_inverse() {
        let a = [4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 5.0];
        let inv = cholesky_invert(&a, 3).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(inv[i * 3 + j], inv[j * 3 + i]);
                let prod: f64 = (0..3).map(|k| a[i * 3 + k] * inv[k * 3 + j]).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((prod - target).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn qr_rank_test_is_invariant_to_column_scaling_and_magnitude() {
        let (x, y) = design_cm(1.0, false);
        let base = wls(&x, &y, 0.0).unwrap();
        // 1e160 / 1e-170 overflowed / underflowed the unscaled sum of squares before.
        for s in [1e-14, 1e-12, 1e12, 1e160, 1e-170] {
            let (xs, _) = design_cm(s, false);
            let beta = wls(&xs, &y, 0.0).unwrap_or_else(|e| panic!("scale {s:e}: {e:?}"));
            assert_rel(beta[0], base[0], 1e-9);
            assert_rel(beta[1], base[1], 1e-9);
            assert_rel(beta[2] * s, base[2], 1e-9);
        }
    }

    #[test]
    fn qr_rank_test_rejects_collinear_column_at_any_scale() {
        for s in [1.0, 1e6, 1e10, 1e-10] {
            let (x, y) = design_cm(s, true);
            assert!(
                matches!(wls(&x, &y, 0.0), Err(PricingError::SingularMatrix(_))),
                "scale {s:e}"
            );
        }
    }

    #[test]
    fn ridge_lambda_must_be_finite_and_non_negative() {
        let (x, y) = design_cm(1.0, false);
        for lambda in [f64::NAN, -1.0, f64::INFINITY] {
            assert!(
                matches!(wls(&x, &y, lambda), Err(PricingError::InvalidParameter(_))),
                "lambda {lambda}"
            );
        }
        // Ridge regularizes an otherwise collinear design (augmented rows restore full rank).
        let (xc, yc) = design_cm(1.0, true);
        assert!(wls(&xc, &yc, 1e-3).is_ok());
    }

    #[test]
    fn ridge_cov_matches_inverse_of_penalized_normal_matrix() {
        let (x, _) = design_cm(1.0, false);
        let lambda = 0.5;
        let mut ws = QrWorkspace::default();
        let cov =
            weighted_least_squares_qr_ridge_cm_cov(&x, &[1.0; N], N, P, lambda, false, &mut ws)
                .unwrap();
        // X^T X + lambda diag(0, 1, 1), inverted via Cholesky.
        let mut a = [0.0; P * P];
        for r in 0..P {
            for c in 0..P {
                a[r * P + c] = (0..N).map(|i| x[r * N + i] * x[c * N + i]).sum();
            }
            if r > 0 {
                a[r * P + r] += lambda;
            }
        }
        let inv = cholesky_invert(&a, P).unwrap();
        for (c, i) in cov.iter().zip(inv.iter()) {
            assert!((c - i).abs() <= 1e-10 * i.abs().max(1.0), "{c} vs {i}");
        }
    }
}
