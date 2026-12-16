//! Small, deterministic counterexamples and controls for the pricing source review.
use pricing_kernels::prelude::*;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 32.0 * f64::EPSILON * expected.abs(),
        "got {actual:e}, expected {expected:e}"
    );
}

#[test]
fn gini_preserves_ranking_under_change_of_units() {
    let score = |p: &[f64]| {
        weighted_gini_index(&[1.0; 2], &[0.0, 1.0], p)
            .unwrap()
            .gini_index
    };
    assert_eq!(score(&[1.0, 2.0]), 0.5);
    assert_eq!(score(&[1e-18, 2e-18]), 0.5);
    assert_eq!(score(&[1e-18; 2]), 0.0);
}

#[test]
fn double_lift_rejects_unrepresentable_ratios_and_totals() {
    assert!(double_lift_chart(&[1.0], &[0.0], &[1e-300], &[1e300], 1).is_err());
    assert!(double_lift_chart(&[1e308; 2], &[0.0; 2], &[1.0; 2], &[2.0; 2], 1).is_err());
    assert!(double_lift_chart(&[1e-300], &[1e300], &[1.0], &[1.0], 1).is_err());
}

#[test]
fn credibility_constructors_return_usable_standards() {
    assert!(ClassicalCredibility::from_confidence_and_tolerance(1e-200, 1.0).is_err());
    assert!(ClassicalCredibility::pure_premium_standard(2.0, 1.0, 1e200).is_err());
    assert!(ClassicalCredibility::severity_standard(2.0, 1.0, 1e-200).is_err());
    let c = ClassicalCredibility::pure_premium_standard(1e-100, 1.0, 1e200).unwrap();
    close(c.full_credibility_standard, 1e200);
    close(c.credibility(1e200).unwrap(), 1.0);
}

#[test]
fn iso_preserves_equal_weights_when_expected_plus_k_overflows() {
    let spec = IsoErpSpec {
        expected_basic_limits_loss: 1e308,
        credibility_k: 1e308,
        max_single_limit: 1.0,
        balance_factor: 1.0,
    };
    let result = calculate_iso_experience_mod(&spec, &[]).unwrap();
    assert_eq!(result.credibility_z, 0.5);
    assert_eq!(result.mod_factor, 0.5);
}

#[test]
fn schedule_cap_cannot_hide_an_infinite_raw_adjustment() {
    let item = ScheduleRatingItem {
        adjustment: 1e308,
        min_adjustment: 0.0,
        max_adjustment: 1e308,
    };
    assert!(calculate_schedule_mod(&[item, item], -0.25, 0.25).is_err());
}

#[test]
fn high_layers_retain_positive_mass_and_participation() {
    let layer = CommercialLayer::try_new(20.0, 0.5, 0.25).unwrap();
    // Memorylessness gives P(X > 20) times the first half-unit of coverage.
    let expected = (-40.0_f64).exp() * (1.0 - (-1.0_f64).exp()) / 2.0;
    for dist in [
        SeverityDistribution::Exponential { lambda: 2.0 },
        SeverityDistribution::MixedExponential {
            weights: vec![0.25, 0.75],
            means: vec![0.5; 2],
        },
        SeverityDistribution::GeneralizedPareto { xi: 0.0, beta: 0.5 },
    ] {
        close(dist.layer_expected_loss(20.0, 0.5).unwrap(), expected);
        close(layer.layer_expected_loss(&dist).unwrap(), 0.25 * expected);
        close(dist.excess_ratio(20.0).unwrap(), (-40.0_f64).exp());
    }
}

#[test]
fn thin_pareto_layers_survive_rounded_endpoints() {
    let a = 1e16;
    assert_eq!(a + 1.0, a);
    for dist in [
        SeverityDistribution::Lomax {
            alpha: 2.0,
            theta: 1.0,
        },
        SeverityDistribution::SingleParameterPareto {
            alpha: 2.0,
            x_m: 1.0,
        },
    ] {
        // Integral over one unit is bounded by survival at the two endpoints.
        close(dist.layer_expected_loss(a, 1.0).unwrap(), 1e-32);
    }
}

#[test]
fn fitted_trend_cannot_return_an_invalid_rate() {
    assert!(TrendModel::fit_exponential(&[0.0, 1.0], &[1.0, 1e-30]).is_err());
}

#[test]
fn two_step_trend_handles_offsetting_factors_and_checks_final_value() {
    let trend = TwoStepTrendModel::try_new(1.0, -0.5).unwrap();
    close(trend.compound_factor(1100.0, 1100.0).unwrap(), 1.0);
    assert!(trend.compound_factor(0.0, 1100.0).is_err());
    assert!(trend.apply_compound(f64::MAX, 1.0, 0.0).is_err());
}

#[test]
fn convolution_cannot_reinterpret_one_grid_in_another_unit() {
    let a = AggregateLossDistribution::from_pmf(1e-15, vec![0.0, 1.0]).unwrap();
    let b = AggregateLossDistribution::from_pmf(2e-15, vec![0.0, 1.0]).unwrap();
    assert!(matches!(
        convolve_independent_aggregates(&[&a, &b], 4),
        Err(PricingError::DimensionMismatch(_))
    ));
    close(
        convolve_independent_aggregates(&[&a, &a], 4)
            .unwrap()
            .mean(),
        2e-15,
    );
}

#[test]
fn dual_power_retains_rare_events() {
    let p = 1e-20;
    let d = DistortionOperator::DualPower { alpha: 2.0 };
    close(d.evaluate(p).unwrap(), p * (2.0 - p));
    let quote = distortion_price_discrete(&[0.0, 1e20], &[1.0, p], d).unwrap();
    close(quote.risk_adjusted_price, 2.0);
}

#[test]
fn risk_load_shares_are_dimensionless() {
    let d = DistortionOperator::Tvar { alpha: 0.5 };
    let quote = distortion_price_discrete(&[0.0, 1e-20], &[0.5; 2], d).unwrap();
    close(quote.risk_load_ratio, 1.0);
    let rmk = rmk_risk_adjusted_pricing(&[&[0.0, 1e-20]], d).unwrap();
    close(rmk.risk_load_shares[0], 1.0);
}

#[test]
fn euler_handles_ties_and_tiny_units() {
    // Both aggregate maxima are 4, with opposite contributions. Split the tail equally.
    for unit in [1.0, 1e-20, 1e150] {
        let a = [0.0, unit, 3.0 * unit, 0.0];
        let b = [0.0, 3.0 * unit, unit, 0.0];
        let lines: &[&[f64]] = &[&a, &b];
        for allocation in [
            euler_tvar_allocation(lines, 0.75).unwrap(),
            euler_rvar_allocation(lines, 0.75, 0.875).unwrap(),
        ] {
            close(allocation.portfolio_risk_measure, 4.0 * unit);
            close(allocation.allocated_total[0], 2.0 * unit);
            close(allocation.allocation_shares[0], 0.5);
            close(allocation.diversification_ratio, 2.0 / 3.0);
        }
    }
}

#[test]
fn pricing_sd_is_population_sd_including_singletons() {
    for unit in [1.0, 1e-20, 1e200] {
        let a = euler_sd_allocation(&[&[0.0, 2.0 * unit]], 2.0).unwrap();
        close(a.portfolio_risk_measure, 3.0 * unit);
        close(a.allocated_capital[0], 2.0 * unit);
        close(a.allocation_shares[0], 1.0);
    }
    let one = euler_sd_allocation(&[&[3.0]], 2.0).unwrap();
    assert_eq!(one.portfolio_risk_measure, 3.0);
}

#[test]
fn capital_rejects_nonfinite_intermediates() {
    let huge = [1e308, 1e308];
    let finite = euler_tvar_allocation(&[&huge], 0.5).unwrap();
    assert_eq!(finite.portfolio_mean, 1e308);
    assert_eq!(finite.portfolio_risk_measure, 1e308);
    assert!(euler_rvar_allocation(&[&huge, &huge], 0.0, 1.0).is_err());
    let distortion = DistortionOperator::Tvar { alpha: 0.5 };
    let rmk = rmk_risk_adjusted_pricing(&[&huge], distortion).unwrap();
    assert_eq!(rmk.portfolio_expected_loss, 1e308);
    assert_eq!(rmk.portfolio_price, 1e308);
    assert!(rmk_risk_adjusted_pricing(&[&huge, &huge], distortion).is_err());
}

#[test]
fn allocation_preserves_pricing_error_categories() {
    assert!(matches!(
        euler_tvar_allocation(&[], 0.5),
        Err(PricingError::EmptyInput(_))
    ));
    assert!(matches!(
        euler_tvar_allocation(&[&[1.0]], 0.0),
        Err(PricingError::InvalidParameter(_))
    ));
    assert!(matches!(
        euler_rvar_allocation(&[&[1.0], &[]], 0.1, 0.2),
        Err(PricingError::DimensionMismatch(_))
    ));
    assert!(matches!(
        myers_read_allocation(&[&[1.0]], 0.0),
        Err(PricingError::NonPositiveValue(_))
    ));
    assert!(matches!(
        myers_read_allocation(&[&[1.0]], 1.0),
        Err(PricingError::OutOfBounds(_))
    ));
}

#[test]
fn severity_constructors_do_not_return_invalid_parameters() {
    for cv in [1e-200, 1e200] {
        let ln = SeverityDistribution::lognormal_from_mean_cv(10.0, cv).unwrap();
        ln.validate().unwrap();
        assert!(SeverityDistribution::gamma_from_mean_cv(10.0, cv).is_err());
    }
    assert!(
        SeverityDistribution::spliced_gamma_pareto_from_mean(f64::from_bits(1), 10.0, 20.0, 3.0)
            .is_err()
    );
}

#[test]
fn severity_layers_agree_with_well_conditioned_lev_differences() {
    // This independent path deliberately stays away from extreme tails.
    for dist in [
        SeverityDistribution::Lognormal {
            mu: 1.0,
            sigma: 0.8,
        },
        SeverityDistribution::Gamma {
            shape: 1.5,
            scale: 2.0,
        },
        SeverityDistribution::Lomax {
            alpha: 1.5,
            theta: 3.0,
        },
        SeverityDistribution::SingleParameterPareto {
            alpha: 2.5,
            x_m: 2.0,
        },
        SeverityDistribution::GeneralizedPareto { xi: 0.3, beta: 4.0 },
        SeverityDistribution::MixedExponential {
            weights: vec![0.2, 0.8],
            means: vec![1.0, 5.0],
        },
        SeverityDistribution::SplicedGammaPareto {
            shape: 2.0,
            scale: 1.0,
            splice: 3.0,
            tail_alpha: 2.0,
        },
    ] {
        let mean = dist.unbounded_mean().unwrap().unwrap();
        for a in [0.0, 1.0, 3.0, 4.0] {
            let bottom = dist.limited_expected_value(a).unwrap();
            let top = dist.limited_expected_value(a + 2.5).unwrap();
            let layer = dist.layer_expected_loss(a, 2.5).unwrap();
            let excess = dist.excess_ratio(a).unwrap() * mean;
            assert!(
                (layer - (top - bottom)).abs() <= 1e-12 * mean,
                "{dist:?} at {a}"
            );
            assert!(
                (excess - (mean - bottom)).abs() <= 1e-12 * mean,
                "{dist:?} at {a}"
            );
        }
    }
}

#[test]
fn euler_matches_exhaustive_small_portfolio_quantile_bands() {
    // Enumerate all pairs of three-scenario lines with losses in {0,1,2}.
    // Rank each scenario by counting smaller and equal totals. A tie group
    // shares its overlap in sixths equally, including fractional end cells.
    for code in 0..729 {
        let mut digits = code;
        let mut lines = [[0.0; 3]; 2];
        for value in lines.iter_mut().flatten() {
            *value = f64::from(digits % 3);
            digits /= 3;
        }
        let portfolio = std::array::from_fn::<_, 3, _>(|i| lines[0][i] + lines[1][i]);
        for low in 0_i32..6 {
            for high in low + 1..=6 {
                let mut expected = [0.0; 2];
                for (i, x) in portfolio.iter().enumerate() {
                    let start = 2 * portfolio.iter().filter(|&y| y < x).count() as i32;
                    let tied = portfolio.iter().filter(|&y| y == x).count() as i32;
                    let overlap = (high.min(start + 2 * tied) - low.max(start)).max(0);
                    for j in 0..2 {
                        expected[j] +=
                            lines[j][i] * f64::from(overlap) / f64::from(tied * (high - low));
                    }
                }
                let lo = f64::from(low) / 6.0;
                let hi = f64::from(high) / 6.0;
                let inputs: &[&[f64]] = &[&lines[0], &lines[1]];
                let r = euler_rvar_allocation(inputs, lo, hi).unwrap();
                for (&actual, reference) in r.allocated_total.iter().zip(expected) {
                    close(actual, reference);
                }
                let total = expected[0] + expected[1];
                close(r.portfolio_risk_measure, total);
                close(sample_rvar(&portfolio, lo, hi).unwrap(), total);
                if high == 6 && low > 0 {
                    let t = euler_tvar_allocation(inputs, lo).unwrap();
                    close(t.portfolio_risk_measure, total);
                    close(t.allocated_total[0], expected[0]);
                    close(t.allocated_total[1], expected[1]);
                }
            }
        }
    }
}

#[test]
fn vif_is_invariant_to_column_units_and_requires_full_centered_rank() {
    let tiny = [1e-30, 1.0, -1e-30, 1.0, 1e-30, -1.0, -1e-30, -1.0];
    assert_eq!(variance_inflation_factors(&tiny, 4, 2).unwrap(), [1.0, 1.0]);
    assert!(matches!(
        variance_inflation_factors(&tiny[..4], 2, 2),
        Err(PricingError::SingularMatrix(_))
    ));
}

#[test]
fn prediction_cannot_hide_indeterminate_linear_predictors() {
    let result = predict_glm(
        GlmFamily::Poisson,
        &[1e308, -1e308],
        1,
        2,
        &[2.0, 2.0],
        &[0.0],
    );
    assert!(matches!(result, Err(PricingError::OutOfBounds(_))));
}

#[test]
fn glmm_rejects_unrepresentable_group_workspace() {
    let result = fit_random_intercept_glmm(
        &[1.0; 3],
        3,
        1,
        &[1.0; 3],
        &[0; 3],
        usize::MAX,
        None,
        None,
        &SolverOptions::default(),
    );
    assert!(matches!(result, Err(PricingError::OutOfBounds(_))));
}

#[test]
fn aggregate_engines_agree_with_core_on_well_resolved_grids() {
    use actuarial_core::aggregate_loss as core_agg;
    use core_agg::FrequencyDistribution as CoreFrequency;

    let severity = [0.125, 0.25, 0.625];
    for (pricing, core) in [
        (
            FrequencyDistribution::Poisson { lambda: 2.0 },
            CoreFrequency::poisson(2.0),
        ),
        (
            FrequencyDistribution::Binomial { m: 5, q: 0.25 },
            CoreFrequency::binomial(5, 0.25),
        ),
        (
            FrequencyDistribution::NegativeBinomial { r: 1.5, beta: 0.5 },
            CoreFrequency::NegativeBinomial { r: 1.5, beta: 0.5 },
        ),
    ] {
        // Compare both pricing engines with direct recursion on an ample
        // grid. The independent convolution oracle lives in underwriting_risk_regressions.
        let reference = core_agg::panjer_recursion(core, &severity, 10.0, 128).unwrap();
        for dist in [
            panjer_recursion(pricing, &severity, 10.0, 128).unwrap(),
            fft_aggregate_loss(pricing, &severity, 10.0, 128, Some(0.0)).unwrap(),
        ] {
            assert_eq!(dist.pmf().len(), reference.pmf.len());
            for (i, (actual, expected)) in dist.pmf().iter().zip(&reference.pmf).enumerate() {
                assert!((actual - expected).abs() < 1e-13, "{pricing:?}, bin {i}");
            }
        }
    }
}
