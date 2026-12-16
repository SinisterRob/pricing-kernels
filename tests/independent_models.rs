//! Offline comparisons with statsmodels, exact rationals and scalar score equations.
use pricing_kernels::prelude::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct Oracles {
    glm: Design,
    credibility: Vec<Panel>,
}
#[derive(Deserialize)]
struct Design {
    x: Vec<f64>,
    offsets: Vec<f64>,
    weights: Vec<f64>,
    cases: Vec<Fit>,
}
#[derive(Deserialize)]
struct Fit {
    family: GlmFamily,
    y: Vec<f64>,
    beta: Vec<f64>,
    se: Vec<f64>,
    fitted: Vec<f64>,
    dispersion: f64,
    deviance: f64,
}
#[derive(Deserialize)]
struct Panel {
    losses: Vec<Vec<f64>>,
    weights: Vec<Vec<f64>>,
    epv: f64,
    vhm: f64,
    grand: f64,
    z: Vec<f64>,
    estimates: Vec<f64>,
}

fn oracles() -> Oracles {
    serde_json::from_str(include_str!("fixtures/pricing_oracles.json")).unwrap()
}

#[track_caller]
fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol * expected.abs().max(1.0),
        "{actual} vs {expected}"
    );
}

#[track_caller]
fn compare(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&x, &y) in actual.iter().zip(expected) {
        close(x, y, tol);
    }
}

#[test]
fn weighted_irls_with_offsets_matches_statsmodels() {
    let design = oracles().glm;
    assert_eq!(design.cases.len(), 7);
    for case in design.cases {
        let n = case.y.len();
        let p = case.beta.len();
        let fit = fit_glm_irls(
            case.family,
            &design.x,
            n,
            p,
            &case.y,
            &design.weights,
            &design.offsets,
            &GlmOptions::default().with_tol(1e-14),
        )
        .unwrap();
        assert!(!fit.separation_suspected, "{:?}", case.family);
        assert_eq!(fit.df_residual, n - p);
        let fitted = predict_glm(
            case.family,
            &design.x,
            n,
            p,
            &fit.coefficients,
            &design.offsets,
        )
        .unwrap();
        compare(&fit.coefficients, &case.beta, 1e-7);
        compare(&fit.standard_errors, &case.se, 1e-7);
        close(fit.dispersion, case.dispersion, 1e-7);
        close(fit.deviance, case.deviance, 1e-11);
        compare(&fitted, &case.fitted, 1e-7);
    }
}

#[test]
fn buhlmann_straub_matches_exact_pairwise_differences() {
    for panel in oracles().credibility {
        let losses: Vec<_> = panel.losses.iter().map(Vec::as_slice).collect();
        let weights: Vec<_> = panel.weights.iter().map(Vec::as_slice).collect();
        let fit = buhlmann_straub(&losses, &weights).unwrap();
        close(fit.epv, panel.epv, 1e-13);
        close(fit.vhm, panel.vhm, 1e-13);
        close(fit.grand_mean, panel.grand, 1e-13);
        compare(&fit.credibilities, &panel.z, 1e-13);
        compare(&fit.blended_estimates, &panel.estimates, 1e-13);
        if panel.vhm == 0.0 {
            assert_eq!(fit.k, f64::INFINITY);
        } else {
            close(fit.k, panel.epv / panel.vhm, 1e-13);
        }
    }
}

#[test]
fn hachemeister_balanced_panel_crosses_rank_boundary() {
    let times = [-1.0, 0.0, 1.0];
    // Orthogonal intercept and slope contrasts. Each residual vector [1,-2,1]
    // has squared norm 6 and one residual degree of freedom.
    for d in [1.0, 1.5, 2.0] {
        let contrasts = [(-3.0, -d), (-3.0, d), (3.0, -d), (3.0, d)];
        let rows = contrasts.map(|(b, m)| {
            [
                10.0 + b - (2.0 + m) + 1.0,
                10.0 + b - 2.0,
                10.0 + b + (2.0 + m) + 1.0,
            ]
        });
        let fit = hachemeister_credibility(
            &[times.as_slice(); 4],
            &rows.each_ref().map(<[_; 3]>::as_slice),
            &[&[1.0; 3][..]; 4],
        )
        .unwrap();
        let slope = (4.0 * d * d / 3.0 - 3.0_f64).max(0.0);
        close(fit.epv, 6.0, 1e-12);
        compare(&fit.collective_beta, &[10.0, 2.0], 1e-12);
        compare(
            &fit.vhm_matrix_raw,
            &[10.0, 0.0, 0.0, 4.0 * d * d / 3.0 - 3.0],
            1e-12,
        );
        compare(&fit.vhm_matrix, &[10.0, 0.0, 0.0, slope], 1e-12);
        for (group, (b, m)) in fit.groups.iter().zip(contrasts) {
            compare(
                &group.credibility_beta,
                &[10.0 + b * 10.0 / 12.0, 2.0 + m * slope / (slope + 3.0)],
                1e-12,
            );
        }
    }
}

#[test]
fn hachemeister_handles_a_dominant_exposure() {
    let fit = hachemeister_credibility(
        &[&[-1.0, 0.0, 1.0][..]; 2],
        &[&[2.0; 3], &[8.0, 9.0, 10.0]],
        &[&[1e18; 3], &[1.0; 3]],
    )
    .unwrap();
    // Two exactly fitted groups give half the outer product of the beta difference.
    compare(&fit.vhm_matrix, &[24.5, 3.5, 3.5, 0.5], 1e-12);
}

fn root(score: impl Fn(f64) -> f64) -> f64 {
    let (mut lo, mut hi) = (0.0_f64, 8.0);
    assert!(score(lo) <= 0.0 && score(hi) >= 0.0);
    for _ in 0..80 {
        let mid = lo.midpoint(hi);
        if score(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo.midpoint(hi)
}

#[test]
fn elastic_net_matches_profiled_poisson_score() {
    // Equal groups x = +/-1 have means 1 and 5. Profiling out the intercept
    // gives exp(intercept)*cosh(beta) = 3 with unit standardized covariate.
    for (lambda, alpha) in [(0.5, 0.0), (1.0, 0.5), (1.0, 1.0), (3.0, 1.0)] {
        let fit = fit_regularized_glm(
            &[-1.0, -1.0, 1.0, 1.0],
            4,
            1,
            &[0.0, 2.0, 4.0, 6.0],
            None,
            None,
            RegularizedGlmOptions {
                lambda,
                alpha,
                tolerance: 1e-12,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(fit.converged);
        let beta = if lambda * alpha >= 2.0 {
            0.0
        } else {
            root(|b| 3.0 * b.tanh() - 2.0 + lambda * (alpha + (1.0 - alpha) * b))
        };
        close(fit.coefficients[0], beta, 1e-9);
        close(fit.intercept, (3.0 / beta.cosh()).ln(), 1e-9);
    }
}

#[test]
fn hurdle_and_zip_match_intercept_only_likelihood() {
    let y = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0];
    let x = [1.0; 8];
    let rate = root(|r| {
        if r == 0.0 {
            -1.5
        } else {
            r / -(-r).exp_m1() - 2.5
        }
    });
    let hurdle = fit_hurdle_poisson(&x, 8, 1, &y, None, None, 0.0, 0.0).unwrap();
    let zip = |limit| fit_zero_inflated_poisson(&x, 8, 1, &y, None, None, 0.0, 0.0, limit).unwrap();
    assert!(!zip(1).converged);
    for (fit, prob) in [(hurdle, 0.5), (zip(300), 1.0 - 1.25 / rate)] {
        assert!(fit.converged);
        close(fit.count_part.intercept.exp(), rate, 1e-6);
        compare(&fit.zero_part.fitted_means, &[prob; 8], 1e-6);
        compare(&fit.fitted_means, &[1.25; 8], 1e-6);
    }
}

#[test]
fn jewell_two_risk_contrasts_survive_unequal_exposures() {
    let sector = |means: [f64; 2], weights: [f64; 2]| HierarchicalSector {
        label: None,
        risks: means
            .into_iter()
            .zip(weights)
            .map(|(m, w)| HierarchicalRisk {
                label: None,
                losses: vec![m; 2],
                weights: vec![w; 2],
            })
            .collect(),
    };
    // For two noiseless risks, the variance is half their squared difference
    // regardless of their exposures. Both risk credibilities are one.
    let fit = jewell_hierarchical_credibility(&[
        sector([2.0, 6.0], [1e18, 1.0]),
        sector([12.0, 16.0], [1.0, 1e18]),
    ])
    .unwrap();
    close(fit.epv, 0.0, 1e-13);
    close(fit.within_sector_vhm, 8.0, 1e-13);
    close(fit.between_sector_vhm, 50.0 - 8.0 / 2.0, 1e-13);
    close(fit.grand_mean, 9.0, 1e-13);
    close(fit.sectors[0].sector_estimate, 4.4, 1e-13);
    // The exposure-weighted fallback must retain the small sector too.
    let homogeneous = jewell_hierarchical_credibility(&[
        sector([2.0; 2], [1e18; 2]),
        sector([12.0; 2], [1.0; 2]),
    ])
    .unwrap();
    close(homogeneous.within_sector_vhm, 0.0, 1e-13);
    close(homogeneous.between_sector_vhm, 50.0, 1e-13);
    close(
        homogeneous.sectors[1].risks[0].credibility_estimate,
        12.0,
        1e-13,
    );
}

#[test]
fn partial_credibility_preserves_representable_square_roots() {
    let standard = ClassicalCredibility {
        full_credibility_standard: 2.0_f64.powi(600),
    };
    // The ratio 2^-1200 underflows. Its square root is a normal f64.
    assert_eq!(
        standard.credibility(2.0_f64.powi(-600)).unwrap(),
        2.0_f64.powi(-600)
    );
}
