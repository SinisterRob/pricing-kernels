use pricing_kernels::classification::{
    RegularizedGlmFamily, RegularizedGlmOptions, bspline_basis, fit_hurdle_poisson,
    fit_random_intercept_glmm, fit_regularized_glm, fit_zero_inflated_poisson,
    natural_cubic_spline_basis,
};
use pricing_kernels::error::SolverOptions;

#[test]
fn golden_elastic_net_kkt_optimality_and_nb_to_poisson_limit() {
    // Synthetic Poisson count dataset with 2 features (one active, one weak).
    let n = 20usize;
    let p = 2usize;
    let mut x = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = (i as f64 - 9.5) / 5.0;
        let x2 = ((i * 7) % 5) as f64 - 2.0;
        x.push(x1);
        x.push(x2);
        let mu = (0.5 + 0.4 * x1).exp();
        y.push(mu.round());
    }

    // Elastic Net KKT check on standardized features.
    let lambda = 0.15;
    let alpha = 0.5;
    let fit = fit_regularized_glm(
        &x,
        n,
        p,
        &y,
        None,
        None,
        RegularizedGlmOptions {
            family: RegularizedGlmFamily::Poisson,
            lambda,
            alpha,
            ..RegularizedGlmOptions::default()
        },
    )
    .expect("elastic net");
    assert!(fit.converged);

    // Unpenalized intercept KKT: (1/n) sum(y_i - mu_i) == 0.
    let res_sum: f64 = y
        .iter()
        .zip(fit.fitted_means.iter())
        .map(|(yi, mui)| yi - mui)
        .sum::<f64>()
        / n as f64;
    assert!(res_sum.abs() < 1e-6, "intercept KKT={res_sum}");

    // Standardized-feature KKT check.
    for j in 0..p {
        let m = (0..n).map(|i| x[i * p + j]).sum::<f64>() / n as f64;
        let sd = ((0..n).map(|i| (x[i * p + j] - m).powi(2)).sum::<f64>() / n as f64).sqrt();
        let b_std = fit.coefficients[j] * sd;
        let grad_j = (0..n)
            .map(|i| ((x[i * p + j] - m) / sd) * (y[i] - fit.fitted_means[i]))
            .sum::<f64>()
            / n as f64;
        if b_std.abs() > 1e-12 {
            let kkt = grad_j - lambda * (1.0 - alpha) * b_std - lambda * alpha * b_std.signum();
            assert!(kkt.abs() < 1e-5, "active KKT j={j}: {kkt}");
        } else {
            assert!(
                grad_j.abs() <= lambda * alpha + 1e-5,
                "inactive KKT j={j}: {grad_j}"
            );
        }
    }

    // Negative Binomial -> Poisson limit at theta = 1e8.
    let pois = fit_regularized_glm(
        &x,
        n,
        p,
        &y,
        None,
        None,
        RegularizedGlmOptions {
            family: RegularizedGlmFamily::Poisson,
            ..RegularizedGlmOptions::default()
        },
    )
    .expect("poisson");
    let nb = fit_regularized_glm(
        &x,
        n,
        p,
        &y,
        None,
        None,
        RegularizedGlmOptions {
            family: RegularizedGlmFamily::NegativeBinomial {
                fixed_theta: Some(1.0e8),
            },
            ..RegularizedGlmOptions::default()
        },
    )
    .expect("nb");
    assert!((pois.intercept - nb.intercept).abs() < 1e-6);
    for j in 0..p {
        assert!((pois.coefficients[j] - nb.coefficients[j]).abs() < 1e-6);
    }
}

#[test]
fn golden_bspline_partition_of_unity_and_natural_cubic_zero_second_derivative() {
    // Clamped cubic B-spline knots on [0, 1].
    let knots = [0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0];
    let xs = [0.0, 0.1, 0.25, 0.42, 0.5, 0.75, 0.91, 1.0];
    let (nb, mat) = bspline_basis(&xs, &knots, 3).expect("bspline");
    for r in 0..xs.len() {
        let sum: f64 = mat[r * nb..(r + 1) * nb].iter().sum();
        assert!((sum - 1.0).abs() < 1e-14, "row={r} sum={sum}");
    }

    // Natural cubic spline zero second derivative outside [xi_1, xi_K].
    let ns_knots = [0.0, 1.0, 2.0, 3.0];
    let h = 1e-2;
    let eval_pts = [-2.0 * h, -h, 0.0, 3.0, 3.0 + h, 3.0 + 2.0 * h];
    let (nk, ns) = natural_cubic_spline_basis(&eval_pts, &ns_knots).expect("ns");
    for col in 0..nk {
        let d2_lo = (ns[2 * nk + col] - 2.0 * ns[nk + col] + ns[col]) / (h * h);
        let d2_hi = (ns[5 * nk + col] - 2.0 * ns[4 * nk + col] + ns[3 * nk + col]) / (h * h);
        assert!(d2_lo.abs() < 1e-10, "col={col} d2_lo={d2_lo}");
        assert!(d2_hi.abs() < 1e-10, "col={col} d2_hi={d2_hi}");
    }
}

#[test]
fn hurdle_zip_and_random_intercept_glmm_fit_cleanly() {
    let x = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let y = [0.0, 0.0, 0.0, 2.0, 1.0, 3.0, 0.0, 4.0, 2.0, 5.0, 1.0, 3.0];
    let hurdle = fit_hurdle_poisson(&x, 12, 1, &y, None, None, 0.01, 0.0).expect("hurdle");
    assert!(
        hurdle
            .fitted_means
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
    );

    let zip = fit_zero_inflated_poisson(&x, 12, 1, &y, None, None, 0.01, 0.0, 30).expect("zip");
    assert!(zip.fitted_means.iter().all(|v| v.is_finite() && *v > 0.0));

    let groups = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    let glmm = fit_random_intercept_glmm(
        &x,
        12,
        1,
        &y,
        &groups,
        3,
        None,
        None,
        &SolverOptions::default().with_max_iter(15),
    )
    .expect("glmm");
    assert!(glmm.tau_squared >= 1e-8);
    assert!(
        glmm.group_credibilities
            .iter()
            .all(|&z| (0.0..=1.0).contains(&z))
    );
}
