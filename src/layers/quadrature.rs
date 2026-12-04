//! Globally adaptive G7–K15 quadrature delegated to [`actuarial_core::quadrature`].

use crate::error::PricingError;

#[allow(unused_imports)]
pub(crate) use actuarial_core::quadrature::{QUAD_REL_TOL, graded_breakpoints};

#[allow(dead_code)]
#[inline]
pub(crate) fn integrate_panels<F: Fn(f64) -> f64>(
    f: &F,
    breaks: &[f64],
    abs_tol: f64,
) -> Result<f64, PricingError> {
    actuarial_core::quadrature::integrate_panels(f, breaks, abs_tol).map_err(Into::into)
}

#[inline]
pub(crate) fn integrate_finite<F: Fn(f64) -> f64>(
    f: F,
    a: f64,
    b: f64,
    anchors: &[f64],
    abs_tol: f64,
) -> Result<f64, PricingError> {
    actuarial_core::quadrature::integrate_finite(f, a, b, anchors, abs_tol).map_err(Into::into)
}

#[inline]
pub(crate) fn integrate_semi_infinite<F: Fn(f64) -> f64>(
    f: F,
    lower: f64,
    scale: f64,
    anchors: &[f64],
    abs_tol: f64,
) -> Result<f64, PricingError> {
    actuarial_core::quadrature::integrate_semi_infinite(f, lower, scale, anchors, abs_tol)
        .map_err(Into::into)
}
