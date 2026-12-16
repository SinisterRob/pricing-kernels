//! Independent count-model identities and Tweedie range checks.

use pricing_kernels::classification::{
    fit_hurdle_poisson, fit_zero_inflated_poisson, tweedie_log_density,
};
use pricing_kernels::error::PricingError;

fn close(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "actual {actual:e}, expected {expected:e}"
    );
}

#[test]
fn tweedie_zero_mass_survives_subnormal_dispersion() {
    let tiny = f64::from_bits(1);
    // For p = 3/2 the intensity is 2 sqrt(mu) / phi.
    let log_mass = tweedie_log_density(0.0, tiny, tiny, 1.5).unwrap();
    close(log_mass, -2.0 / tiny.sqrt(), 1e-14);
    assert!(matches!(
        tweedie_log_density(0.0, 1.0, tiny, 1.5),
        Err(PricingError::NonConvergence(_))
    ));
}

#[test]
fn tweedie_scales_the_exponent_before_overflow() {
    // The modal index is 2. The log series and normalizer are negligible
    // next to the exponential severity term -2y / (phi sqrt(mu)).
    let ll = tweedie_log_density(1e300, 1e-100, 1e150, 1.5).unwrap();
    close(ll, -2e200, 3e-13);
}

#[test]
fn zip_initial_responsibilities_are_not_a_fixed_point() {
    // Half the weight is on zeros and the overall mean is ln(3).
    // With a plain Poisson start, the first posterior is exactly 1/2,
    // even though refitting the count component changes it.
    let high = 2.0 * 3.0_f64.ln() - 2.0;
    let weights = [1.0, 1.0 - high, high];
    let fit = |limit| {
        fit_zero_inflated_poisson(
            &[1.0; 3],
            3,
            1,
            &[0.0, 2.0, 3.0],
            Some(&weights),
            None,
            0.0,
            0.0,
            limit,
        )
        .unwrap()
    };
    assert!(!fit(1).converged);
    let result = fit(300);
    assert!(result.converged);
    let rate = result.count_part.intercept.exp();
    let pi = result.zero_part.fitted_means[0];
    close(pi + (1.0 - pi) * (-rate).exp(), 0.5, 2e-6);
    close(result.fitted_means[0], 3.0_f64.ln(), 1e-10);
}

#[test]
fn zip_does_not_assign_artificial_exposure_to_structural_zeros() {
    let result = fit_zero_inflated_poisson(
        &[1.0; 3],
        3,
        1,
        &[0.0, 90.0, 110.0],
        None,
        Some(&[1e10_f64.ln(), 0.0, 0.0]),
        0.0,
        0.0,
        100,
    )
    .unwrap();
    assert!(result.converged);
    // P(Poisson(10^12) = 0) underflows. Only the positive rows
    // contribute to the count score.
    close(result.count_part.intercept.exp(), 100.0, 1e-12);
    close(result.zero_part.fitted_means[0], 1.0 / 3.0, 1e-12);
    close(result.fitted_means[0], 1e12 * 2.0 / 3.0, 1e-12);
}

#[test]
fn hurdle_keeps_weights_and_offsets_paired_with_positive_rows() {
    let y = [0.0, 2.0, 0.0, 5.0, 3.0, 0.0];
    let w = [2.0, 3.0, 1.0, 2.0, 0.0, 1.0];
    let offsets = [1.0_f64, 0.5, 2.0, 1.5, 3.0, 0.25].map(f64::ln);
    let fit = fit_hurdle_poisson(&[1.0; 12], 6, 2, &y, Some(&w), Some(&offsets), 0.0, 0.0).unwrap();
    assert!(fit.converged);
    let mut binary_score = 0.0;
    let mut count_score = 0.0;
    let mut positive = fit.count_part.fitted_means.iter();
    for i in 0..y.len() {
        let intensity = (fit.zero_part.intercept + offsets[i]).exp();
        let prob = -(-intensity).exp_m1();
        let rate = (fit.count_part.intercept + offsets[i]).exp();
        let conditional = rate / -(-rate).exp_m1();
        binary_score += w[i] * intensity * (f64::from(y[i] > 0.0) / prob - 1.0);
        if y[i] > 0.0 {
            close(*positive.next().unwrap(), conditional, 1e-12);
            count_score += w[i] * (y[i] - conditional);
        }
        close(fit.fitted_means[i], prob * conditional, 1e-12);
    }
    assert!(positive.next().is_none());
    assert!(binary_score.abs() < 1e-7);
    assert!(count_score.abs() < 1e-7);
}

#[test]
fn zip_inactive_zeros_do_not_change_the_stopping_iteration() {
    let fit = |extra_exposure: f64| {
        fit_zero_inflated_poisson(
            &[1.0; 4],
            4,
            1,
            &[0.0, 90.0, 110.0, 0.0],
            Some(&[1.0, 1.0, 1.0, 0.0]),
            Some(&[1e10_f64.ln(), 0.0, 0.0, extra_exposure.ln()]),
            0.0,
            0.0,
            2,
        )
        .unwrap()
    };
    for exposure in [0.001, 1.0] {
        let result = fit(exposure);
        assert!(result.converged);
        assert_eq!(result.iterations, 2);
        close(result.fitted_means[3], exposure * 200.0 / 3.0, 1e-12);
    }
}
