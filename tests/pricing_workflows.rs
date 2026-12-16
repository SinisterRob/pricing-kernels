//! Comparisons of portfolio operations with their constituent calculations.
use pricing_kernels::prelude::*;

#[test]
fn tower_prices_match_individual_layers() {
    for shape in [0.5, 2.0, 20.0] {
        for severity in [
            SeverityDistribution::Gamma {
                shape,
                scale: 50_000.0,
            },
            SeverityDistribution::SplicedGammaPareto {
                shape,
                scale: 50_000.0,
                splice: 137_500.0,
                tail_alpha: 2.2,
            },
        ] {
            let mut layers: Vec<_> = (0..16)
                .map(|i| CommercialLayer::try_new(f64::from(i) * 25_000.0, 25_000.0, 0.8).unwrap())
                .collect();
            for i in 0..4 {
                match i {
                    1 => layers[3].participation = 0.1,
                    2 => layers[3].attachment += 10_000.0,
                    3 => layers.reverse(),
                    _ => {}
                }
                let tower = LayerTower::try_new(layers.clone()).unwrap();
                let expected: Vec<_> = layers
                    .iter()
                    .map(|l| l.layer_expected_loss(&severity).unwrap())
                    .collect();
                assert_eq!(tower.expected_losses(&severity).unwrap(), expected);
                assert_eq!(
                    tower.total_expected_loss(&severity).unwrap(),
                    expected.iter().sum::<f64>()
                );
            }
        }
    }
}

#[test]
fn tower_propagates_individual_tail_integration_errors() {
    let severity = SeverityDistribution::Gamma {
        shape: 100.0,
        scale: 1e-20,
    };
    let width = 1e-20 * 1000.0;
    let upper = CommercialLayer::try_new(width, width, 0.8).unwrap();
    let tower = LayerTower::try_new(vec![
        CommercialLayer::try_new(0.0, width, 0.8).unwrap(),
        upper,
    ])
    .unwrap();
    let error = upper.layer_expected_loss(&severity).unwrap_err();
    assert!(matches!(error, PricingError::NonConvergence(_)));
    assert_eq!(tower.total_expected_loss(&severity), Err(error));
}

#[test]
fn aggregate_tables_preserve_mass_normalization_and_interpolation() {
    let agg =
        AggregateLossDistribution::from_pmf(1.0, vec![0.2499, 0., 0.4998, 0., 0.2499]).unwrap();
    let full = TableMEngine::from_aggregate(&agg).unwrap();
    let limited = TableLEngine::from_limited_aggregate(&agg, 4.0).unwrap();
    let duplicate = TableMEngine::from_discrete_pdf(&[1., 2., 0., 1.], &[0.25; 4]).unwrap();
    assert_eq!(full, duplicate);
    assert_eq!(limited.loss_elimination_ratio, 0.5);
    for r in [-1., 0., 0.25, 0.5, 0.75, 1., 2.] {
        assert_eq!(limited.charge_at(r), 0.5 + 0.5 * full.charge_at(2.0 * r));
    }
    assert!(limited.charge_at(f64::NAN).is_nan());
    assert!(full.charge_at(f64::INFINITY).is_nan());
}

#[test]
fn tower_burning_cost_preserves_year_claim_and_layer_order() {
    let years = [2023, 2021, 2022].map(|year| HistoricalTreatyYear {
        year,
        subject_premium: 100_000.0,
        on_level_factor: 1.2,
        exposure_trend_factor: 1.05,
    });
    let claims = (0..100)
        .map(|i| HistoricalTreatyClaim {
            year: 2021 + i % 3,
            incurred: f64::from(i * 17 % 50),
            severity_trend_factor: 1.1,
            development_factor: 1.2,
        })
        .collect();
    let experience = TreatyExperience::try_new(years.to_vec(), claims).unwrap();
    for attachments in [[0.0, 10.0, 10.0, 60.0], [60.0, 10.0, 0.0, 10.0]] {
        let tower = LayerTower::try_new(
            attachments
                .map(|a| CommercialLayer::try_new(a, 20.0, 0.4).unwrap())
                .to_vec(),
        )
        .unwrap();
        let results = experience.burning_cost_tower(&tower).unwrap();
        for (result, layer) in results.iter().zip(tower.layers()) {
            assert_eq!(result, &experience.burning_cost(layer).unwrap());
            let payouts: Vec<_> = experience
                .claims()
                .iter()
                .map(|claim| {
                    layer.payout(
                        claim.incurred * claim.severity_trend_factor * claim.development_factor,
                    )
                })
                .collect();
            assert_eq!(result.total_layer_ceded_loss, payouts.iter().sum::<f64>());
            assert_eq!(
                result.total_layer_claims,
                payouts.iter().filter(|&&p| p > 0.0).count()
            );
            assert!(
                result
                    .by_year
                    .iter()
                    .map(|row| row.year)
                    .eq(years.map(|y| y.year))
            );
        }
    }
}

#[test]
fn fixed_claim_amount_keeps_the_count_lattice_and_truncation_checks() {
    let freq = FrequencyDistribution::Poisson { lambda: 900.5 };
    let severity = [0., 0., 1., 0.];
    for dist in [
        panjer_recursion(freq, &severity, 0.25, 4096).unwrap(),
        fft_aggregate_loss(freq, &severity, 0.25, 4096, None).unwrap(),
    ] {
        assert!((dist.mean() - 450.25).abs() < 1e-8);
        assert!((dist.variance() - 225.125).abs() < 1e-6);
        assert!(dist.pmf().iter().skip(1).step_by(2).all(|&p| p < 1e-12));
        for k in 880..920 {
            let ratio = dist.pmf()[2 * k] / dist.pmf()[2 * k - 2];
            assert!((ratio - 900.5 / k as f64).abs() < 1e-10);
        }
    }
    assert!(panjer_recursion(freq, &severity, 0.25, 1024).is_err());
    assert!(fft_aggregate_loss(freq, &severity, 0.25, 1024, None).is_err());
}

#[test]
fn ncci_extreme_ballast_preserves_the_finite_ratio() {
    let spec = NcciErpSpec {
        split_point: 1.0,
        expected_losses: 1e308,
        d_ratio: 0.5,
        weight_w: 1.0,
        ballast_b: 1e308,
        apply_era: false,
    };
    for (amount, expected) in [(0.0, 0.5), (1e308, 1.0)] {
        let claims = [ExperienceClaim {
            incurred: amount,
            is_medical_only: false,
        }];
        let result = spec.calculate(&claims).unwrap();
        assert_eq!(result.mod_factor_unrounded, expected);
        assert_eq!(result.mod_factor, expected);
    }
}
