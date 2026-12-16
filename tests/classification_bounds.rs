//! Scale, support and dimension controls for classification kernels.
use pricing_kernels::prelude::*;

fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual:e} vs {expected:e}"
    );
}

#[test]
fn minimum_bias_symmetric_table_has_known_balance_and_rms_solutions() {
    let options = SolverOptions::default();
    // Symmetry gives unit relativities. The two base rates are the mean and RMS.
    for (unit, exposure) in [
        (1., 1.),
        (1e200, 1.),
        (1e-200, 1.),
        (1e200, 1e-200),
        (1e-200, 1e200),
    ] {
        let losses = [unit, 3. * unit, 3. * unit, unit];
        let weights = [exposure; 4];
        for (solve, rate) in [
            (bailey_simon_multiplicative as Solver, 2.),
            (bailey_simon_chi_squared, 5_f64.sqrt()),
        ] {
            let fit = solve(2, 2, &weights, &losses, &options).unwrap();
            close(fit.base_rate / unit, rate, 1e-12);
            for v in fit.relativities_dim1.iter().chain(&fit.relativities_dim2) {
                close(*v, 1., 1e-12);
            }
            let expected = 2. * ((1. - rate).powi(2) + (3. - rate).powi(2)) / rate;
            close(fit.chi_squared / (exposure * unit), expected, 1e-12);
        }
    }
}

type Solver =
    fn(usize, usize, &[f64], &[f64], &SolverOptions) -> Result<MinimumBiasResult, PricingError>;

#[test]
fn balance_fit_handles_overflowing_and_subnormal_reciprocals() {
    for cost in [f64::from_bits(1), f64::MAX] {
        let result =
            bailey_simon_multiplicative(1, 1, &[1.], &[cost], &SolverOptions::default()).unwrap();
        assert_eq!(result.base_rate, cost);
        assert_eq!(result.chi_squared, 0.);
    }
}

#[test]
fn minimum_bias_uses_first_positive_references_and_ignores_unexposed_cells() {
    let p = [0., 0., 0., 0., 0., 1., 1., 1., 0., 1., 1., 1.];
    let a = [f64::MAX, 0., 0., 1., 0., 2., 4., 6., 0., 3., 6., 9.];
    for fit in [
        bailey_simon_multiplicative as Solver,
        bailey_simon_chi_squared,
    ] {
        let options = SolverOptions::default();
        let result = fit(3, 4, &p, &a, &options).unwrap();
        close(result.base_rate, 2., 1e-10);
        for (v, t) in result.relativities_dim1.iter().zip([0., 1., 1.5]) {
            close(*v, t, 1e-10);
        }
        for (v, t) in result.relativities_dim2.iter().zip([0., 1., 2., 3.]) {
            close(*v, t, 1e-10);
        }
        assert!(matches!(
            fit(3, 4, &p, &a[..11], &options),
            Err(PricingError::DimensionMismatch(_))
        ));
        assert!(matches!(
            fit(usize::MAX, 2, &[], &[], &options),
            Err(PricingError::DimensionMismatch(_))
        ));
    }
}

#[test]
fn vif_depends_on_correlation_even_at_the_limits_of_the_input_units() {
    // Binary columns with squared correlation 1/3 give VIF = 3/2.
    for (a, b) in [
        (1., 1.),
        (f64::MAX, 1.),
        (1., f64::from_bits(1)),
        (1e300, 1e-300),
    ] {
        let data = [a, b, a, b, 0., b, 0., 0.];
        let vifs = variance_inflation_factors(&data, 4, 2).unwrap();
        assert_eq!(vifs.len(), 2);
        for v in vifs {
            close(v, 1.5, 1e-12);
        }
    }
    assert!(variance_inflation_factors(&[1.; 6], 3, 2).is_err());
    assert!(variance_inflation_factors(&[1.; 5], 3, 2).is_err());
}

#[test]
fn glmm_keeps_group_order_and_rate_ratios_across_units() {
    let y = [1., 2., 4., 8., 2., 4., 6., 12.];
    let groups = [3, 3, 0, 0, 2, 2, 4, 4]; // Group 1 has no records.
    let fit = |scale| {
        let x: Vec<_> = (0..8)
            .flat_map(|i| [1., if i % 2 == 0 { 0. } else { scale }])
            .collect();
        fit_random_intercept_glmm(
            &x,
            8,
            2,
            &y,
            &groups,
            5,
            None,
            None,
            &SolverOptions::default(),
        )
        .unwrap()
    };
    let reference = fit(1.);
    for scale in [1e-8, 1e200] {
        let actual = fit(scale);
        assert!(actual.converged);
        assert_eq!(actual.fixed_effects[0], 0.);
        close(scale * actual.fixed_effects[1], 2_f64.ln(), 1e-7);
        close(actual.tau_squared, reference.tau_squared, 1e-6);
        close(
            actual.laplace_log_likelihood,
            reference.laplace_log_likelihood,
            1e-8,
        );
        assert_eq!(actual.random_intercepts.len(), 5);
        assert_eq!(actual.random_intercepts[1], 0.);
        assert_eq!(actual.group_credibilities[1], 0.);
        for (a, b) in actual
            .random_intercepts
            .iter()
            .zip(&reference.random_intercepts)
        {
            close(*a, *b, 1e-6);
        }
    }
}

#[test]
fn glmm_with_only_an_intercept_ignores_zero_weight_outliers() {
    let run = |outlier| {
        fit_random_intercept_glmm(
            &[1.; 5],
            5,
            1,
            &[1., 2., 3., 5., outlier],
            &[0, 0, 1, 1, 0],
            2,
            Some(&[1., 1., 1., 1., 0.]),
            None,
            &SolverOptions::default(),
        )
        .unwrap()
    };
    let reference = run(0.);
    assert!(reference.converged);
    assert_eq!(reference.fixed_effects, vec![0.]);
    assert_eq!(run(f64::MAX), reference);
}

#[test]
fn chi_squared_keeps_small_positive_cells_in_a_mixed_scale_table() {
    let fit = bailey_simon_chi_squared(2, 1, &[1., 1.], &[1., 1e-200], &SolverOptions::default())
        .unwrap();
    close(fit.base_rate, 1., 1e-12);
    close(fit.relativities_dim1[1] / 1e-200, 1., 1e-12);
}

#[test]
fn minimum_bias_rejects_an_unrepresentable_diagnostic() {
    for solve in [
        bailey_simon_multiplicative as Solver,
        bailey_simon_chi_squared,
    ] {
        let result = solve(
            2,
            2,
            &[1e200; 4],
            &[1e200, 3e200, 3e200, 1e200],
            &SolverOptions::default(),
        );
        assert!(matches!(result, Err(PricingError::OutOfBounds(_))));
    }
}
