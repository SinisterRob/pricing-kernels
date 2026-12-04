//! Pure-Rust special mathematical functions delegated to [`actuarial_core::special`].

#[allow(unused_imports)]
pub(crate) use actuarial_core::special::{
    digamma, gamma_p, gamma_q, inv_normal_cdf as normal_inv_cdf, ln_gamma, log_gamma_q,
    log_normal_survival, normal_cdf_exact, regularized_incomplete_beta,
};
