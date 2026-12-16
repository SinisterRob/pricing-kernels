//! Independent layer identities and a dense Laplace reference fit.
use pricing_kernels::prelude::*;
use serde::Deserialize;

#[track_caller]
fn relative(got: f64, expected: f64, tolerance: f64) {
    assert!(
        (got - expected).abs() <= tolerance * expected.abs(),
        "{got:e} vs {expected:e}"
    );
}

fn splice(u: f64) -> SeverityDistribution {
    SeverityDistribution::SplicedGammaPareto {
        shape: 1.0,
        scale: 1.0,
        splice: u,
        tail_alpha: 2.0,
    }
}

#[test]
fn thin_layers_inside_and_across_splice() {
    // With shape one the body is exponential. At u=2 its hazard is
    // exactly the Pareto hazard, hence S(2)=exp(-2).
    let dist = splice(2.0);
    let l = 1e-17;
    relative(
        dist.layer_expected_loss(1.0, l).unwrap(),
        (-1.0_f64).exp() * l,
        1e-13,
    );
    let a = 2.0_f64.next_down();
    let d = 2.0 - a;
    let expected = (-2.0_f64).exp() * (d.exp_m1() + 2.0 * d / (2.0 + d));
    relative(
        dist.layer_expected_loss(a, 2.0 * d).unwrap(),
        expected,
        1e-12,
    );
    let wide = (-2.0_f64).exp() * (1.0_f64.exp_m1() + 2.0 / 3.0);
    relative(dist.layer_expected_loss(1.0, 2.0).unwrap(), wide, 1e-12);
}

#[test]
fn splice_retains_small_tail_weights() {
    let dist = splice(50.0);
    let tail = 25.0 * (-50.0_f64).exp() / (1.0 + 24.0 * (-50.0_f64).exp());
    relative(dist.survival(50.0).unwrap(), tail, 1e-13);
    relative(
        dist.layer_expected_loss(50.0, 50.0).unwrap(),
        25.0 * tail,
        1e-13,
    );
}

#[test]
fn evt_layers_preserve_small_exponential_tails() {
    for (model, a) in [
        (
            FittedEvtDistribution::Weibull {
                k: 1.0,
                lambda: 1.0,
            },
            40.0,
        ),
        (
            FittedEvtDistribution::Gpd {
                threshold: 4.0,
                xi: 0.0,
                beta: 1.0,
            },
            44.0,
        ),
        (
            FittedEvtDistribution::Gamma {
                alpha: 1.0,
                beta: 1.0,
            },
            40.0,
        ),
    ] {
        for limit in [1e-16, 0.25] {
            relative(
                model.layer_expected_loss(a, limit).unwrap(),
                (-40.0_f64).exp() * -(-limit).exp_m1(),
                1e-10,
            );
        }
    }
}

#[test]
fn alae_excess_preserves_thin_and_high_layers() {
    let dist = SeverityDistribution::Exponential { lambda: 1.0 };
    for dep in [
        AlaeDependenceModel::Proportional { k: 0.25 },
        AlaeDependenceModel::PowerLaw {
            c: 0.25,
            gamma: 1.0,
        },
    ] {
        for (a, l) in [(1.0_f64, 1e-18_f64), (55.0, 0.25)] {
            let layer = (-a).exp() * -(-l).exp_m1();
            for (policy, expected) in [
                (
                    AlaePolicyTreatment::Included,
                    1.25 * (-a / 1.25).exp() * -(-l / 1.25).exp_m1(),
                ),
                (AlaePolicyTreatment::ProRata, 1.25 * layer),
                (AlaePolicyTreatment::InAddition, layer),
            ] {
                relative(
                    alae_excess_layer_expected_loss(&dist, a, l, dep, policy).unwrap(),
                    expected,
                    1e-11,
                );
            }
        }
    }
}

#[derive(Deserialize)]
struct Fixtures {
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Case {
    x: Vec<f64>,
    y: Vec<f64>,
    ids: Vec<usize>,
    weights: Vec<f64>,
    offsets: Vec<f64>,
    beta: Vec<f64>,
    variance: f64,
    u: Vec<f64>,
    credibility: Vec<f64>,
    ll: f64,
    lower: bool,
}

#[test]
fn glmm_matches_dense_profile_with_offsets_and_boundary() {
    let data: Fixtures = serde_json::from_str(include_str!("fixtures/glmm.json")).unwrap();
    assert_eq!(data.cases.len(), 2);
    for c in data.cases {
        let x: Vec<_> = c.x.iter().flat_map(|v| [1.0, *v]).collect();
        let fit = fit_random_intercept_glmm(
            &x,
            c.y.len(),
            2,
            &c.y,
            &c.ids,
            c.u.len(),
            Some(&c.weights),
            Some(&c.offsets),
            &SolverOptions::default(),
        )
        .unwrap();
        assert!(fit.converged);
        assert_eq!(fit.tau_squared_at_lower_bound, c.lower);
        assert!(!fit.tau_squared_at_upper_bound);
        relative(fit.tau_squared, c.variance, 2e-6);
        relative(fit.laplace_log_likelihood, c.ll, 1e-10);
        relative(fit.intercept, c.beta[0], 1e-6);
        assert_eq!(fit.fixed_effects[0], 0.0);
        relative(fit.fixed_effects[1], c.beta[1], 1e-6);
        for (i, &u) in c.u.iter().enumerate() {
            assert!((fit.random_intercepts[i] - u).abs() < 1e-6);
            relative(fit.group_credibilities[i], c.credibility[i], 2e-6);
        }
    }
}

#[test]
fn narrow_nonlinear_expense_layers_follow_survival() {
    let width = 1e-18;
    let power = AlaeDependenceModel::PowerLaw { c: 1.0, gamma: 0.5 };
    let exp = SeverityDistribution::Exponential { lambda: 1.0 };
    let cost = |severity: &SeverityDistribution, dep, policy| {
        alae_excess_layer_expected_loss(severity, 1.0, width, dep, policy).unwrap() / width
    };
    // x + sqrt(x) = 1 and integral_1^infinity exp(-x)/sqrt(x) dx.
    relative(
        cost(&exp, power, AlaePolicyTreatment::Included),
        (-0.5 * (3.0 - 5.0_f64.sqrt())).exp(),
        1e-10,
    );
    relative(
        cost(&exp, power, AlaePolicyTreatment::ProRata),
        (-1.0_f64).exp() + 0.278_805_585_280_662,
        1e-10,
    );

    let lognormal = SeverityDistribution::Lognormal {
        mu: 0.0,
        sigma: 1.0,
    };
    let joint = AlaeDependenceModel::BivariateLognormal {
        mu_x: 0.0,
        sigma_x: 1.0,
        mu_a: 0.0,
        sigma_a: 1.0,
        rho: 0.5,
    };
    let conditional = AlaeDependenceModel::PowerLawLognormal {
        c: 0.375_f64.exp(),
        gamma: 0.5,
        cv: 0.75_f64.exp_m1().sqrt(),
    };
    for policy in [AlaePolicyTreatment::Included, AlaePolicyTreatment::ProRata] {
        let slope = cost(&lognormal, joint, policy);
        assert!(slope > 0.5);
        relative(slope, cost(&lognormal, conditional, policy), 1e-9);
    }
}

#[test]
fn shifted_bounded_gpd_stops_at_its_endpoint() {
    // xi=-1 gives a uniform distribution on [5,7].
    let uniform = FittedEvtDistribution::Gpd {
        threshold: 5.0,
        xi: -1.0,
        beta: 2.0,
    };
    relative(uniform.layer_expected_loss(4.0, 5.0).unwrap(), 2.0, 1e-13);
    relative(uniform.layer_expected_loss(6.0, 4.0).unwrap(), 0.25, 1e-13);
    assert_eq!(uniform.layer_expected_loss(7.0, 2.0).unwrap(), 0.0);
}

#[test]
fn erlang_two_tower_has_analytic_layer_costs() {
    // Integral of exp(-x)(1+x) over [a, a+l], including sub-ulp limits.
    for scale in [1e-8, 1.0, 50_000.0, 1e12] {
        let gamma = SeverityDistribution::Gamma { shape: 2.0, scale };
        for a in [0.5_f64, 1.5, 2.0, 5.0, 7.5, 40.0] {
            for width in [1e-17_f64, 1e-5, 0.5, 10.0] {
                let expected =
                    scale * (-a).exp() * ((a + 2.0) * -(-width).exp_m1() - width * (-width).exp());
                relative(
                    gamma.layer_expected_loss(a * scale, width * scale).unwrap(),
                    expected,
                    2e-10,
                );
            }
        }
    }
}
