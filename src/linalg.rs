//! Linear algebra kernels delegated to [`actuarial_core::linalg`], mapping
//! [`actuarial_core::CoreError`] into [`PricingError`].

use crate::error::PricingError;

pub(crate) use actuarial_core::linalg::QrWorkspace;

/// Solve `A x = b` for symmetric positive-definite `A` via Cholesky decomposition.
#[inline]
pub fn cholesky_solve(a: &[f64], dim: usize, b: &[f64]) -> Result<Vec<f64>, PricingError> {
    actuarial_core::linalg::cholesky_solve(a, dim, b).map_err(Into::into)
}

/// Invert a symmetric positive-definite matrix `A` via Cholesky decomposition.
#[inline]
pub fn cholesky_invert(a: &[f64], dim: usize) -> Result<Vec<f64>, PricingError> {
    actuarial_core::linalg::invert_spd(a, dim).map_err(Into::into)
}

/// Zero-allocation Householder QR weighted least squares (with optional L2 Ridge augmentation).
#[allow(clippy::too_many_arguments)]
#[inline]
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
    actuarial_core::linalg::weighted_least_squares_qr_ridge_cm_beta_into(
        x_cm,
        y,
        weights,
        n,
        p,
        ridge_lambda,
        penalize_intercept,
        ws,
        beta_out,
    )
    .map_err(Into::into)
}

/// Factorize `[W^{1/2} X; sqrt(lambda) D]` and return `(X^T W X + Lambda)^{-1} = R^{-1} R^{-T}`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn weighted_least_squares_qr_ridge_cm_cov(
    x_cm: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ridge_lambda: f64,
    penalize_intercept: bool,
    ws: &mut QrWorkspace,
) -> Result<Vec<f64>, PricingError> {
    actuarial_core::linalg::weighted_least_squares_qr_ridge_cm_cov(
        x_cm,
        weights,
        n,
        p,
        ridge_lambda,
        penalize_intercept,
        ws,
    )
    .map_err(Into::into)
}
