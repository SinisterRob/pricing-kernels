//! Independent controls for both GLM solvers and portfolio convolution.
use pricing_kernels::prelude::*;

fn close(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() <= tolerance,
        "{value:e} vs {expected:e}"
    );
}

#[test]
fn irls_convergence_survives_rescaling_the_only_column() {
    // Log-link fit with constant x. The MLE is log(mean(y)) / x.
    for scale in [1., 1e12] {
        let fit = fit_glm_irls(
            GlmFamily::Poisson,
            &[scale; 4],
            4,
            1,
            &[1., 1., 1., 97.],
            &[1.; 4],
            &[0.; 4],
            &GlmOptions::default(),
        )
        .unwrap();
        close(scale * fit.coefficients[0], 25_f64.ln(), 1e-8);
        assert!(!fit.separation_suspected);
    }
}

#[test]
fn gamma_dispersion_and_standard_errors_survive_large_units() {
    // Mean 2s, Pearson residuals ±1/2, one residual degree of freedom.
    for scale in [1., 1e200] {
        let y = [scale, 3. * scale];
        let fit = fit_glm_irls(
            GlmFamily::Gamma,
            &[1.; 2],
            2,
            1,
            &y,
            &[1.; 2],
            &[0.; 2],
            &GlmOptions::default(),
        )
        .unwrap();
        close(fit.dispersion, 0.5, 1e-10);
        close(fit.standard_errors[0], 0.5, 1e-10);
        let stats = glm_information_criteria(
            GlmFamily::Gamma,
            &y,
            &[2. * scale; 2],
            &[1.; 2],
            fit.dispersion,
            1,
        )
        .unwrap();
        close(stats.pearson_chi2, 0.5, 1e-12);
    }
}

#[test]
fn inverse_gaussian_information_criteria_respect_change_of_units() {
    let stats = |s| {
        glm_information_criteria(
            GlmFamily::InverseGaussian,
            &[s, 3. * s],
            &[2. * s; 2],
            &[1.; 2],
            1. / s,
            1,
        )
        .unwrap()
    };
    let unit = stats(1.);
    let scale = 1e180;
    let large = stats(scale);
    close(
        large.log_likelihood,
        unit.log_likelihood - 2. * scale.ln(),
        1e-10,
    );
    close(large.pearson_chi2 * scale, unit.pearson_chi2, 1e-12);
}

#[test]
fn logit_absorbs_a_constant_offset_into_the_unpenalized_intercept() {
    let options = RegularizedGlmOptions {
        family: RegularizedGlmFamily::BinomialLogit,
        ..Default::default()
    };
    for offset in [-48., 0., 48.] {
        let fit = fit_regularized_glm(
            &[0.; 4],
            4,
            1,
            &[0., 0., 0., 1.],
            None,
            Some(&[offset; 4]),
            options,
        )
        .unwrap();
        assert!(fit.converged);
        close(fit.intercept + offset, -3_f64.ln(), 1e-11);
        for value in fit.fitted_means {
            close(value, 0.25, 1e-12);
        }
    }
}

#[test]
fn regularized_glm_keeps_signal_when_column_squares_overflow() {
    for scale in [1., 1e200] {
        let fit = fit_regularized_glm(
            &[-scale, -scale, scale, scale],
            4,
            1,
            &[1., 1., 4., 4.],
            None,
            None,
            RegularizedGlmOptions::default(),
        )
        .unwrap();
        assert!(fit.converged);
        close(fit.intercept, 2_f64.ln(), 1e-8);
        close(fit.coefficients[0] * scale, 2_f64.ln(), 1e-8);
    }
}

#[test]
fn glm_dimension_guards_run_before_row_iteration() {
    for bad in [&[1.][..], &[1.; 3]] {
        for (w, o) in [(bad, &[1.; 2][..]), (&[1.; 2][..], bad)] {
            assert!(matches!(
                fit_glm_irls(
                    GlmFamily::Poisson,
                    &[1.; 2],
                    2,
                    1,
                    &[1.; 2],
                    w,
                    o,
                    &GlmOptions::default()
                ),
                Err(PricingError::DimensionMismatch(_))
            ));
            assert!(matches!(
                fit_regularized_glm(
                    &[1.; 2],
                    2,
                    1,
                    &[1.; 2],
                    Some(w),
                    Some(o),
                    RegularizedGlmOptions::default()
                ),
                Err(PricingError::DimensionMismatch(_))
            ));
        }
    }
}

#[test]
fn padded_fft_matches_direct_portfolio_convolution() {
    let a = AggregateLossDistribution::from_pmf(2., vec![0.3, 0.1, 0.6, 0.]).unwrap();
    let b = AggregateLossDistribution::from_pmf(2., vec![0.8, 0.2]).unwrap();
    let c = AggregateLossDistribution::from_pmf(2., vec![0.25, 0., 0.75]).unwrap();
    let mut direct = [0.; 6];
    for (i, &x) in a.pmf().iter().take(3).enumerate() {
        for (j, &y) in b.pmf().iter().enumerate() {
            for (k, &z) in c.pmf().iter().enumerate() {
                direct[i + j + k] += x * y * z;
            }
        }
    }
    assert!(convolve_independent_aggregates(&[&a, &b, &c], 4).is_err());
    for n in [8, 64, 16384] {
        let dist = convolve_independent_aggregates(&[&a, &b, &c], n).unwrap();
        assert_eq!(dist.pmf().len(), n);
        for (&actual, expected) in dist.pmf().iter().zip(direct) {
            close(actual, expected, 5e-15);
        }
        assert!(dist.pmf()[direct.len()..].iter().all(|&v| v == 0.));
        close(dist.mean(), a.mean() + b.mean() + c.mean(), 1e-12);
        close(
            dist.variance(),
            a.variance() + b.variance() + c.variance(),
            1e-11,
        );
    }
}

#[test]
fn truncated_poisson_has_poisson_information_at_large_rates() {
    // Zero truncation is negligible here. A stable Newton step still needs
    // Var(Y | Y > 0) close to lambda, even when lambda + 1 rounds to lambda.
    let options = RegularizedGlmOptions {
        family: RegularizedGlmFamily::ZeroTruncatedPoisson,
        ..Default::default()
    };
    let fit = fit_regularized_glm(&[0.; 3], 3, 1, &[1e18; 3], None, None, options).unwrap();
    assert!(fit.converged);
    close(fit.intercept, 1e18_f64.ln(), 1e-12);
}

#[test]
fn both_solvers_match_group_rates_with_offsets_and_an_inactive_row() {
    let y = [0., 8., 6., 9., 1000.];
    let w = [2., 1., 2., 1., 0.];
    let offsets = [0., 2_f64.ln(), 2_f64.ln(), 3_f64.ln(), 0.];
    let indicator = [0., 0., 1., 1., 0.];
    let design: Vec<_> = indicator.iter().flat_map(|&v| [1., v]).collect();
    let qr = fit_glm_irls(
        GlmFamily::Poisson,
        &design,
        5,
        2,
        &y,
        &w,
        &offsets,
        &GlmOptions::default(),
    )
    .unwrap();
    let cd = fit_regularized_glm(
        &indicator,
        5,
        1,
        &y,
        Some(&w),
        Some(&offsets),
        RegularizedGlmOptions::default(),
    )
    .unwrap();
    assert!(cd.converged);
    assert_eq!(qr.df_residual, 2);
    let preds = predict_glm(
        GlmFamily::Poisson,
        &design,
        5,
        2,
        &qr.coefficients,
        &offsets,
    )
    .unwrap();
    // Weighted rates are 8/4 and 21/7.
    for ((a, b), expected) in preds.iter().zip(&cd.fitted_means).zip([2., 4., 6., 9., 2.]) {
        close(*a, expected, 1e-7);
        close(*b, expected, 1e-7);
    }
}
