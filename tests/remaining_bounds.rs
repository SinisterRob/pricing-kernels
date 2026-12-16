//! Public regressions for the last four groups in the compiler bounds review.
use pricing_kernels::prelude::*;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11 * expected.abs(),
        "{actual:e} vs {expected:e}"
    );
}

#[test]
fn capped_totals_and_cap_counts_are_independent_of_currency_units() {
    for scale in [1e-100, 1.0, 1e100] {
        // At gamma = 1 the caps bind on the outer two policies only.
        let current = [100.0 * scale; 3];
        let indicated = [50.0, 100.0, 200.0].map(|p| p * scale);
        let result = solve_capped_rate_off_balance(&current, &indicated, 0.0, -0.25, 0.25).unwrap();
        close(result.off_balance_factor, 1.0);
        close(result.achieved_total_premium, 300.0 * scale);
        assert_eq!((result.n_at_lower_cap, result.n_at_upper_cap), (1, 1));
        for (p, want) in result.capped_premiums.iter().zip([75.0, 100.0, 125.0]) {
            close(*p, want * scale);
        }
    }
}

#[test]
fn off_balance_factor_covers_the_positive_float_range() {
    for indicated in [1e-307, 1e-40, 1e40, 1e307] {
        let result = solve_capped_rate_off_balance(&[1.0], &[indicated], 0.05, -0.2, 0.2).unwrap();
        close(result.achieved_total_premium, 1.05);
        close(result.off_balance_factor, 1.05 / indicated);
    }
    // No positive representable multiplier can make this policy reach 1.
    assert!(solve_capped_rate_off_balance(&[1.0], &[f64::from_bits(1)], 0.0, -0.2, 0.2).is_err());
}

#[test]
fn capped_rate_endpoints_are_feasible_but_outside_changes_are_not() {
    for change in [-0.1, 0.1] {
        let r =
            solve_capped_rate_off_balance(&[0.1, 0.2, 0.3], &[1.0, 2.0, 3.0], change, -0.1, 0.1)
                .unwrap();
        close(r.achieved_total_premium, 0.6 * (1.0 + change));
        assert!(r.off_balance_factor > 0.0 && r.off_balance_factor.is_finite());
    }
    assert!(solve_capped_rate_off_balance(&[1.0], &[1.0], -0.1_f64 - 1e-14, -0.1, 0.1).is_err());
    assert!(solve_capped_rate_off_balance(&[1.0], &[], 0.0, -0.1, 0.1).is_err());
}

fn surplus() -> SurplusShareSpec {
    SurplusShareSpec {
        retention_line: 1.0,
        number_of_lines: 1e20,
        ceding_commission: 0.25,
    }
}

#[test]
fn surplus_share_preserves_small_retentions() {
    let r = surplus()
        .apply_to_risks(&[1e20, 1.0], &[1e20, 4.0], &[2e20, 0.5])
        .unwrap();
    close(r.retained_premium, 5.0);
    close(r.retained_loss, 2.5);
    close(r.ceding_commission_dollars, 2.5e19);
}

#[test]
fn surplus_share_reports_unrepresentable_totals() {
    for (premiums, losses) in [([1e308; 2], [0.0; 2]), ([1.0; 2], [1e308; 2])] {
        assert!(matches!(
            surplus().apply_to_risks(&[2.0, 4.0], &premiums, &losses),
            Err(PricingError::OutOfBounds(_))
        ));
    }
}

#[test]
fn surplus_share_matches_the_risk_level_treaty_limit() {
    let spec = SurplusShareSpec {
        number_of_lines: 2.0,
        ..surplus()
    };
    let r = spec
        .apply_to_risks(
            &[0.5, 2.0, 3.0, 6.0],
            &[10.0, 20.0, 30.0, 60.0],
            &[4.0, 8.0, 12.0, 24.0],
        )
        .unwrap();
    close(r.ceded_premium, 50.0);
    close(r.retained_premium, 70.0);
    close(r.ceded_loss, 20.0);
    close(r.retained_loss, 28.0);
    close(r.reinsurer_margin, 17.5);
    close(r.effective_cession_share, 50.0 / 120.0);
    assert!(spec.apply_to_risks(&[2.0], &[1.0], &[]).is_err());
    assert!(spec.apply_to_risks(&[2.0], &[], &[1.0]).is_err());
}

#[test]
fn glm_reporting_checks_the_whole_coefficient_table() {
    let dm = DesignMatrix::try_from_rows(&[[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]).unwrap();
    let mut fit = GlmFit::new(GlmFamily::Poisson, &dm, &[2., 4., 8.])
        .fit()
        .unwrap();
    let rows = fit.relativities(Some(&["base", "age"])).unwrap();
    assert_eq!(rows[1].name, "age");
    close(rows[1].relativity, 2.0);
    assert_eq!(fit.relativities(None).unwrap()[0].name, "intercept");
    assert!(fit.relativities(Some(&["base"])).is_err());
    fit.standard_errors.pop();
    assert!(matches!(
        fit.relativities(None),
        Err(PricingError::DimensionMismatch(_))
    ));
}

#[test]
fn regularized_names_exclude_the_intercept() {
    let fit = fit_regularized_glm(
        &[0.0, 1.0, 2.0],
        3,
        1,
        &[2.0, 4.0, 8.0],
        None,
        None,
        RegularizedGlmOptions::default(),
    )
    .unwrap();
    assert_eq!(fit.relativities(None).unwrap()[1].0, "x1");
    let rows = fit.relativities(Some(&["age"])).unwrap();
    assert_eq!(rows[0].0, "intercept");
    assert_eq!(rows[1].0, "age");
    close(rows[1].1, 2.0);
    assert!(fit.relativities(Some(&["base", "age"])).is_err());
}

#[test]
fn matrix_shapes_are_checked_before_traversal() {
    let empty: [&[f64]; 0] = [];
    let jagged: [&[f64]; 2] = [&[1., 2.], &[3.]];
    for lines in [&empty[..], &jagged, &[&[][..]][..]] {
        assert!(DesignMatrix::try_from_rows(lines).is_err());
        assert!(euler_tvar_allocation(lines, 0.5).is_err());
        assert!(myers_read_allocation(lines, 1.0).is_err());
        assert!(
            ScenarioMatrix::try_new(
                vec!["x".to_owned(); lines.len()],
                lines.iter().map(|line| line.to_vec()).collect()
            )
            .is_err()
        );
    }
}

#[test]
fn signed_scenarios_keep_compensation_and_strict_default_tail() {
    let lines: [&[f64]; 2] = [&[-2.0, 6.0, 8.0, -1.0], &[3.0, -2.0, 4.0, 9.0]];
    // Totals 1,4,12,8. The scenario exactly equal to assets is excluded.
    let r = myers_read_allocation(&lines, 4.0).unwrap();
    assert_eq!(r.conditional_tail_losses, [3.5, 6.5]);
    close(r.default_probability, 0.5);
}

#[test]
fn scenario_blocks_retry_only_overflowing_columns() {
    let tiny = f64::from_bits(1);
    let mut a = vec![1e16; 259];
    let mut b = vec![1.0; 259];
    let mut c = vec![-1e16; 259];
    let mut want = vec![1.0; 259];
    for i in [0, 127, 128, 256] {
        a[i] = 1e308;
        b[i] = 1e308;
        c[i] = -1e308;
        want[i] = 1e308;
    }
    for i in [1, 129, 258] {
        a[i] = tiny;
        b[i] = 0.0;
        c[i] = 0.0;
        want[i] = tiny;
    }
    let m =
        ScenarioMatrix::try_new(vec!["a".into(), "b".into(), "c".into()], vec![a, b, c]).unwrap();
    assert_eq!(m.portfolio_totals(), want);
}

#[test]
fn surplus_share_handles_fractional_lines_at_the_smallest_scale() {
    let tiny = f64::from_bits(1);
    let spec = SurplusShareSpec {
        retention_line: tiny,
        number_of_lines: 0.5,
        ..surplus()
    };
    let r = spec
        .apply_to_risks(&[2.0 * tiny], &[100.0], &[60.0])
        .unwrap();
    assert_eq!(r.ceded_premium, 25.0);
    assert_eq!(r.retained_loss, 45.0);
}

#[test]
fn capped_rates_accept_the_largest_finite_factor() {
    let indicated = 0.5_f64;
    let current = indicated * f64::MAX;
    let r = solve_capped_rate_off_balance(&[current], &[indicated], 0.0, -0.1, 0.1).unwrap();
    assert_eq!(r.off_balance_factor, f64::MAX);
    assert_eq!(r.achieved_total_premium, current);
}
