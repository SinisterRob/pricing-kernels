//! Independent checks of weighted credibility, insurance charges and lattice moments.
use pricing_kernels::prelude::*;

#[track_caller]
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * expected.abs(),
        "{actual:e} vs {expected:e}"
    );
}

#[test]
fn credibility_survives_extreme_exposure_units() {
    // Means 1 and 3, EPV = w/2, VHM = 7/4, Z = 7/8.
    let losses: &[&[f64]] = &[&[0.5, 1.5], &[2.5, 3.5]];
    for w in [1., 1e-310, 8e307] {
        let fit = buhlmann_straub(losses, &[&[w, w][..]; 2]).unwrap();
        close(fit.epv / w, 0.5);
        close(fit.vhm, 1.75);
        close(fit.k / w, 2. / 7.);
        close(fit.grand_mean, 2.);
        for z in fit.credibilities {
            close(z, 0.875);
        }
        close(fit.blended_estimates[0], 1.125);
        close(fit.blended_estimates[1], 2.875);
    }
}

#[test]
fn credibility_is_translation_invariant_at_a_large_common_level() {
    // The two within-group means are halfway between representable input rates.
    let level = 2_f64.powi(53);
    let fit = buhlmann_straub(
        &[&[level, level + 2.], &[level + 8., level + 10.]],
        &[&[1.; 2][..]; 2],
    )
    .unwrap();
    close(fit.epv, 2.);
    close(fit.vhm, 31.);
    close(fit.k, 2. / 31.);
}

#[test]
fn credibility_handling_of_extreme_and_invalid_groups() {
    let constant = &[f64::MAX; 2][..];
    let fit = buhlmann_straub(&[constant; 2], &[&[1.; 2][..]; 2]).unwrap();
    assert_eq!(fit.grand_mean, f64::MAX);
    assert_eq!(fit.blended_estimates, [f64::MAX; 2]);
    assert_eq!(fit.k, f64::INFINITY);
    assert_eq!(fit.credibilities, [0.; 2]);
    assert!(matches!(
        buhlmann_straub(&[constant, &[-f64::MAX; 2]], &[&[1.; 2][..]; 2]),
        Err(PricingError::OutOfBounds(_))
    ));
    for weights in [&[&[1.; 2][..]][..], &[&[1.; 2], &[1.]]] {
        assert!(matches!(
            buhlmann_straub(&[constant; 2], weights),
            Err(PricingError::DimensionMismatch(_))
        ));
    }
}

#[test]
fn lookup_preserves_rare_savings_at_and_between_knots() {
    let p = 1e-20;
    let m = TableMEngine::from_discrete_pdf(&[0., 1.], &[p, 1.]).unwrap();
    let l = TableLEngine::from_limited_discrete_pdf(&[0., 0.5], &[p, 1.]).unwrap();
    for r in [0.125, 0.25, 0.5] {
        close(m.savings_at(r), p * r);
        close(l.savings_at(r), p * r);
    }
    close(m.savings_at(1.), p);
    assert_eq!(m.savings_at(-2.), 0.);
    assert_eq!(l.savings_at(2.), 1.5);
    assert!(m.savings_at(f64::INFINITY).is_nan());
    assert!(l.savings_at(f64::NAN).is_nan());
}

#[test]
fn limited_table_retains_excess_below_the_ler_roundoff() {
    let l = TableLEngine::from_limited_discrete_pdf(&[0.5, 1.], &[1., 1e-20]).unwrap();
    assert_eq!(l.loss_elimination_ratio, 0.5);
    close(l.aggregate_excess_charge_at(0.5), 5e-21);
    close(l.aggregate_excess_charge_at(0.75), 2.5e-21);
    assert_eq!(l.aggregate_excess_charge_at(1.), 0.);
}

#[test]
fn table_lookups_match_direct_payoffs_with_duplicate_unsorted_knots() {
    for scale in [1., 0.75] {
        let ratios = [2., 0., 1., 1.].map(|r| r * scale);
        let probabilities = [0.25; 4];
        let l = TableLEngine::from_limited_discrete_pdf(&ratios, &probabilities).unwrap();
        assert_eq!(l.rows().len(), 3);
        for k in 0..=20 {
            let r = f64::from(k) / 8.;
            let excess = ratios.iter().map(|x| (x - r).max(0.) / 4.).sum();
            let savings = ratios.iter().map(|x| (r - x).max(0.) / 4.).sum();
            close(l.aggregate_excess_charge_at(r), excess);
            close(l.savings_at(r), savings);
            close(l.charge_at(r), excess + (1. - scale));
        }
    }
}

#[test]
fn exponential_lattice_keeps_rare_tail_bins_and_the_capped_mean() {
    let dist = SeverityDistribution::Exponential { lambda: 1. };
    for (step, n) in [(1., 48), (50., 2), (1e20, 2)] {
        let p = discretize_severity_mean_preserving(&dist, step, n).unwrap();
        let layer = -(-step).exp_m1() / step;
        close(p[0], 1. - layer);
        for (j, &mass) in p.iter().enumerate().skip(1) {
            let tail = (-((j - 1) as f64) * step).exp() * layer;
            close(
                mass,
                if j + 1 == n {
                    tail
                } else {
                    tail * -(-step).exp_m1()
                },
            );
        }
        close(p.iter().sum(), 1.);
        close(
            p.iter().enumerate().map(|(i, p)| i as f64 * step * p).sum(),
            -(-((n - 1) as f64) * step).exp_m1(),
        );
    }
}

#[test]
fn large_finite_grid_does_not_double_an_overflowing_lev() {
    let dist = SeverityDistribution::SingleParameterPareto {
        alpha: 2.,
        x_m: f64::MAX,
    };
    let p = discretize_severity_mean_preserving(&dist, 5e307, 4).unwrap();
    assert_eq!(p, [0., 0., 0., 1.]);
    assert!(discretize_severity_mean_preserving(&dist, f64::MAX, 3).is_err());
}

#[test]
fn credibility_scales_variances_without_squaring_extreme_rates_first() {
    // Identical groups have zero VHM, even if the rate squared is not representable.
    for (x, w, epv) in [(1e-200, 1e200, 2e-200), (1e200, 1e-200, 2e200)] {
        let fit = buhlmann_straub(&[&[-x, x][..]; 2], &[&[w, w][..]; 2]).unwrap();
        close(fit.epv, epv);
        assert_eq!(fit.vhm, 0.);
        assert_eq!(fit.grand_mean, 0.);
    }
}

#[test]
fn severity_bins_match_capped_expectations_across_families() {
    use SeverityDistribution as S;
    for dist in [
        S::Lognormal {
            mu: 0.1,
            sigma: 1.2,
        },
        S::Lomax {
            alpha: 1.2,
            theta: 0.7,
        },
        S::SingleParameterPareto { alpha: 2., x_m: 1. },
        S::GeneralizedPareto { xi: 0.3, beta: 1. },
        S::Gamma {
            shape: 2.,
            scale: 1.2,
        },
        S::MixedExponential {
            weights: vec![0.2, 0.8],
            means: vec![0.3, 2.],
        },
        S::SplicedGammaPareto {
            shape: 1.3,
            scale: 1.,
            splice: 2.1,
            tail_alpha: 1.6,
        },
    ] {
        for (h, n) in [(0.1, 2), (0.75, 16), (1., 128)] {
            let bins = discretize_severity_mean_preserving(&dist, h, n).unwrap();
            assert_eq!(bins.len(), n);
            assert!(bins.iter().all(|&p| (0.0..=1.).contains(&p)));
            close(bins.iter().sum(), 1.);
            for cap in [1, n / 2, n - 1] {
                let discrete = bins
                    .iter()
                    .enumerate()
                    .map(|(i, p)| i.min(cap) as f64 * h * p)
                    .sum();
                close(
                    discrete,
                    dist.limited_expected_value(cap as f64 * h).unwrap(),
                );
            }
        }
    }
}

#[test]
fn beta_event_lattice_reproduces_uniform_event_moments() {
    // Uniform [0,4] discretized at unit width gives (1,2,2,2,1)/8.
    let event = EventLossEntry {
        event_id: 1,
        annual_rate: 0.75,
        mean_loss: 2.,
        std_dev_indep: (4_f64 / 3.).sqrt(),
        std_dev_corr: 0.,
        max_loss: 4.,
    };
    let agg = elt_aggregate_distribution(&[event], 1., 128, None).unwrap();
    close(agg.mean(), 1.5);
    close(agg.pmf()[0], (-0.75_f64 * 0.875).exp());
    close(agg.pmf()[1] / agg.pmf()[0], 0.75 * 0.25);
}
