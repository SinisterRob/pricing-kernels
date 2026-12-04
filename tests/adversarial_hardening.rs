//! Adversarial hardening regression tests for `pricing-kernels` v0.4.2.

use pricing_kernels::classification::{
    MultiplicativeRater, RatingTable, bspline_basis, variance_inflation_factors,
    weighted_gini_index,
};
use pricing_kernels::error::{PricingError, SolverOptions};
use pricing_kernels::experience::{
    ExperienceClaim, IsoErpSpec, NcciErpSpec, calculate_iso_experience_mod,
    calculate_ncci_experience_mod,
};
use pricing_kernels::layers::{
    CommercialLayer, FittedEvtDistribution, LayerTower, MbbefdCurve, SeverityDistribution,
    SeverityFamily, SeverityObservation, fit_severity_mle,
};
use pricing_kernels::trending::{TwoStepTrendModel, solve_capped_rate_off_balance};
use pricing_kernels::underwriting_risk::{
    AggregateLossDistribution, EventLossEntry, FrequencyDistribution, YearLossTable,
    discretize_severity_mean_preserving, elt_aggregate_distribution, euler_sd_allocation,
    fft_aggregate_loss, kreps_marginal_risk_load, myers_read_allocation, panjer_recursion,
    simulate_ylt_from_elt,
};

#[test]
fn catastrophe_ylt_caps_huge_rates_and_n_years() {
    // Previously hung forever in sample_poisson for annual_rate >= 2.7e17.
    let entry = EventLossEntry {
        event_id: 1,
        annual_rate: 1e20,
        mean_loss: 100.0,
        std_dev_indep: 0.0,
        std_dev_corr: 0.0,
        max_loss: 100.0,
    };
    assert!(matches!(
        simulate_ylt_from_elt(&[entry], 10, 42),
        Err(PricingError::OutOfBounds(_))
    ));

    // Huge deserialized n_years is rejected before any 34 GB allocation.
    let bad_json = r#"{"n_years": 4294967295, "events": []}"#;
    assert!(serde_json::from_str::<YearLossTable>(bad_json).is_err());

    // Huge fft_size is rejected before allocation.
    assert!(matches!(
        elt_aggregate_distribution(&[entry], 10.0, 1 << 30, None),
        Err(PricingError::InvalidParameter(_))
    ));
}

#[test]
fn aggregate_caps_allocations_and_rejects_overflowed_moments() {
    let sev = SeverityDistribution::Exponential { lambda: 0.01 };
    assert!(matches!(
        discretize_severity_mean_preserving(&sev, 1.0, 1 << 30),
        Err(PricingError::InvalidParameter(_))
    ));
    let freq = FrequencyDistribution::Poisson { lambda: 1.0 };
    assert!(matches!(
        panjer_recursion(freq, &[0.5, 0.5], 1.0, 1 << 30),
        Err(PricingError::InvalidParameter(_))
    ));
    assert!(matches!(
        fft_aggregate_loss(freq, &[0.5, 0.5], 1.0, 1 << 30, None),
        Err(PricingError::InvalidParameter(_))
    ));

    // Overflowing mean/variance rejected in from_pmf rather than producing Inf/NaN.
    assert!(matches!(
        AggregateLossDistribution::from_pmf(1e308, vec![0.0, 0.5, 0.5]),
        Err(PricingError::OutOfBounds(_))
    ));
}

#[test]
fn mbbefd_rejects_bg_overflow_instead_of_silent_zero() {
    let curve = MbbefdCurve::try_new(1e308, 2.0).unwrap();
    assert!(matches!(
        curve.mean_loss_ratio(),
        Err(PricingError::OutOfBounds(_))
    ));
    assert!(matches!(
        curve.survival(0.5),
        Err(PricingError::OutOfBounds(_))
    ));
    assert!(matches!(
        curve.exposure_curve(0.5),
        Err(PricingError::OutOfBounds(_))
    ));
}

#[test]
fn severity_and_evt_reject_nan_inf_and_invalid_serde() {
    let g = SeverityDistribution::Gamma {
        shape: 1e200,
        scale: 1e200,
    };
    let lev = g.limited_expected_value(100.0).unwrap();
    assert!(lev.is_finite() && (lev - 100.0).abs() < 1e-9);

    let ln = SeverityDistribution::Lognormal {
        mu: 1000.0,
        sigma: 1.0,
    };
    assert!(ln.excess_ratio(100.0).is_err());

    // Deserializing invalid LayerTower or RatingTable is rejected.
    let bad_tower = r#"{"layers": []}"#;
    assert!(serde_json::from_str::<LayerTower>(bad_tower).is_err());
    let bad_layer_tower =
        r#"{"layers": [{"attachment": -10.0, "limit": 50.0, "participation": 1.0}]}"#;
    assert!(serde_json::from_str::<LayerTower>(bad_layer_tower).is_err());
    let bad_layer = CommercialLayer {
        attachment: -10.0,
        limit: 50.0,
        participation: 5.0,
    };
    assert!(bad_layer.payout(100.0).is_nan());

    let bad_table = r#"{"n_rows": 2, "n_cols": 2, "exposures": [1.0], "losses": [1.0]}"#;
    assert!(serde_json::from_str::<RatingTable>(bad_table).is_err());

    let bad_evt = FittedEvtDistribution::Gpd {
        threshold: 100.0,
        xi: 0.0,
        beta: -1.0,
    };
    assert!(bad_evt.limited_expected_value(150.0).is_err());
}

#[test]
fn bspline_degree_overflow_and_vif_large_scale_collinearity() {
    assert!(matches!(
        bspline_basis(&[0.5], &[0.0, 0.5, 1.0], usize::MAX),
        Err(PricingError::InvalidParameter(_))
    ));

    // Perfectly collinear large-scale predictors (>= 1e160) must be rejected (not VIF = 1.0).
    let predictors = [0.0, 0.0, 1e160, 1e160, 2e160, 2e160, 3e160, 3e160];
    assert!(
        variance_inflation_factors(&predictors, 4, 2).is_err(),
        "expected error for perfectly collinear 1e160 predictors"
    );

    // Gini rejects overflowed exposures/losses instead of returning NaN.
    assert!(weighted_gini_index(&[1.0, 2.0], &[1e308, 1e308], &[1.0, 2.0]).is_err());
}

#[test]
fn capital_risk_load_trending_experience_and_scoring_reject_overflow() {
    // Large-scale Euler SD stays finite and scale-equivariant.
    let l1 = [1e200, 2e200, 3e200];
    let l2 = [2e200, 1e200, 3e200];
    let euler = euler_sd_allocation(&[&l1, &l2], 2.0).unwrap();
    assert!(euler.portfolio_risk_measure.is_finite());
    assert!(euler.allocated_capital.iter().all(|v| v.is_finite()));

    // Myers-Read rejects overflowed portfolio liability instead of NaN.
    let huge = [1e308, 1e308];
    assert!(myers_read_allocation(&[&huge, &huge], 1e308).is_err());

    // Kreps marginal risk load stays finite at sd = 1e200 (scale-normalized).
    let kreps = kreps_marginal_risk_load(1e200, 1e150, 1e300, 0.0, 2.0, 0.1).unwrap();
    assert!(kreps.portfolio_std_dev_after.is_finite() && kreps.risk_load.is_finite());

    // TwoStepTrendModel validates rates on deserialized structs and rejects overflow.
    let bad_trend = TwoStepTrendModel {
        historical_rate: -2.0,
        prospective_rate: 0.05,
    };
    assert!(bad_trend.compound_factor(1.0, 1.0).is_err());

    // Rate capping rejects overflowed totals instead of NaN bypass.
    assert!(solve_capped_rate_off_balance(&[1e308, 1e308], &[1.0, 1.0], 0.05, -0.1, 0.1).is_err());

    // MultiplicativeRater::try_score rejects Inf * 0 = NaN.
    let rater = MultiplicativeRater::new(1e200).with_minimum_premium(10.0);
    assert!(rater.try_score(1e200, &[0.0]).is_err());

    // NCCI & ISO ERP reject overflowed mod factors.
    let ncci = NcciErpSpec {
        split_point: 1e300,
        expected_losses: 1.0,
        d_ratio: 0.5,
        weight_w: 1.0,
        ballast_b: 0.0,
        apply_era: false,
    };
    let claims = [
        ExperienceClaim {
            incurred: 1e308,
            is_medical_only: false,
        },
        ExperienceClaim {
            incurred: 1e308,
            is_medical_only: false,
        },
    ];
    assert!(calculate_ncci_experience_mod(&ncci, &claims).is_err());

    let iso = IsoErpSpec {
        expected_basic_limits_loss: 1.0,
        max_single_limit: 1e308,
        credibility_k: 1.0,
        balance_factor: 1.0,
    };
    assert!(calculate_iso_experience_mod(&iso, &[1e308, 1e308]).is_err());
}

#[test]
fn gamma_mle_initializer_handles_large_scale_losses() {
    let obs = [
        SeverityObservation::exact(1e160),
        SeverityObservation::exact(2e160),
        SeverityObservation::exact(3e160),
        SeverityObservation::exact(4e160),
    ];
    let fit = fit_severity_mle(SeverityFamily::Gamma, &obs, &SolverOptions::default()).unwrap();
    assert!(fit.log_likelihood.is_finite());
}
