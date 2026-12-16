use pricing_kernels::error::SolverOptions;
use pricing_kernels::layers::{
    EvtFamily, FittedEvtDistribution, SeverityDistribution, SeverityFamily, SeverityObservation,
    SpliceBodyFamily, SpliceContinuity, empirical_mean_excess, fit_evt_mle, fit_severity_mle,
};

#[test]
fn lognormal_information_matches_exact_frequency_weighted_fit() {
    // Log losses 1 and 3 have mean 2 and population standard deviation 1.
    for weight in [1., 4., 25.] {
        let observations = [1_f64, 3., 1., 3., 1., 3., 1., 3.]
            .map(|log_x| SeverityObservation::exact(log_x.exp()).with_weight(weight));
        let fit = fit_evt_mle(EvtFamily::Lognormal, &observations).unwrap();
        assert!(fit.converged);
        let n = observations.len() as f64 * weight;
        assert_eq!(fit.standard_errors.len(), 2);
        assert!((fit.standard_errors[0] * n.sqrt() - 1.).abs() < 1e-5);
        assert!((fit.standard_errors[1] * (2. * n).sqrt() - 1.).abs() < 1e-5);
    }
}

const KPW_DATA_B: [f64; 20] = [
    27.0, 82.0, 115.0, 126.0, 155.0, 161.0, 243.0, 294.0, 340.0, 384.0, 457.0, 680.0, 855.0, 877.0,
    974.0, 1193.0, 1340.0, 1884.0, 2558.0, 15743.0,
];

fn estimated_values(dist: &FittedEvtDistribution) -> Vec<f64> {
    match *dist {
        FittedEvtDistribution::Lognormal { mu, sigma } => vec![mu, sigma],
        FittedEvtDistribution::ParetoII { alpha, lambda } => vec![alpha, lambda],
        FittedEvtDistribution::Gpd { xi, beta, .. } => vec![xi, beta],
        FittedEvtDistribution::BurrXii {
            alpha,
            gamma,
            lambda,
        } => vec![alpha, gamma, lambda],
        FittedEvtDistribution::Weibull { k, lambda } => vec![k, lambda],
        FittedEvtDistribution::Gamma { alpha, beta } => vec![alpha, beta],
        FittedEvtDistribution::InverseGaussian { mu, lambda } => vec![mu, lambda],
        FittedEvtDistribution::SplicedBodyGpd {
            body_param1,
            body_param2,
            body_weight,
            xi,
            beta,
            ..
        } => vec![body_param1, body_param2, body_weight, xi, beta],
    }
}

/// Acklam rational approximation to the inverse standard normal CDF (for test data generation).
fn normal_inv_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[test]
fn golden_kpw_data_set_b_lognormal_pareto_weibull() {
    let obs: Vec<SeverityObservation> = KPW_DATA_B
        .iter()
        .map(|&x| SeverityObservation::exact(x))
        .collect();

    // Lognormal exact MLE on KPW Data Set B: mu = 6.13788, sigma = 1.38941, ll = -157.711
    let ln_fit = fit_evt_mle(EvtFamily::Lognormal, &obs).expect("lognormal");
    let FittedEvtDistribution::Lognormal { mu, sigma } = ln_fit.distribution else {
        panic!("expected Lognormal");
    };
    assert!((mu - 6.137_88).abs() < 1e-4, "mu={mu}");
    assert!((sigma - 1.389_408).abs() < 1e-4, "sigma={sigma}");
    assert!(
        (ln_fit.log_likelihood - (-157.711)).abs() < 0.05,
        "ll={}",
        ln_fit.log_likelihood
    );
    assert!(ln_fit.diagnostics.anderson_darling.is_some());

    // Pareto II (Lomax): verify exact parity against existing `fit_severity_mle(Lomax)`.
    let p_fit = fit_evt_mle(EvtFamily::ParetoII, &obs).expect("pareto");
    let FittedEvtDistribution::ParetoII { alpha, lambda } = p_fit.distribution else {
        panic!("expected ParetoII");
    };
    let ref_lomax = fit_severity_mle(SeverityFamily::Lomax, &obs, &SolverOptions::default())
        .expect("ref lomax");
    let SeverityDistribution::Lomax {
        alpha: ref_a,
        theta: ref_l,
    } = ref_lomax.distribution
    else {
        panic!("expected Lomax");
    };
    assert!((alpha - ref_a).abs() < 1e-4, "alpha={alpha} ref={ref_a}");
    assert!(
        (lambda - ref_l).abs() / ref_l < 1e-4,
        "lambda={lambda} ref={ref_l}"
    );
    assert!((p_fit.log_likelihood - ref_lomax.log_likelihood).abs() < 1e-5);

    // Weibull on KPW Data Set B: k ~ 0.659, ll ~ -159.45.
    let w_fit = fit_evt_mle(EvtFamily::Weibull, &obs).expect("weibull");
    let FittedEvtDistribution::Weibull { k, lambda } = w_fit.distribution else {
        panic!("expected Weibull");
    };
    assert!(k > 0.5 && k < 0.8, "k={k}");
    assert!(lambda > 500.0 && lambda < 1200.0, "lambda={lambda}");
    assert!(w_fit.log_likelihood.is_finite() && w_fit.converged);
}

#[test]
fn golden_pareto_ii_truncation_shift_invariance() {
    let d = 100.0;
    let trunc_obs: Vec<SeverityObservation> = KPW_DATA_B
        .iter()
        .filter(|&&x| x > d)
        .map(|&x| SeverityObservation::truncated(x, d))
        .collect();
    let shifted_obs: Vec<SeverityObservation> = KPW_DATA_B
        .iter()
        .filter(|&&x| x > d)
        .map(|&x| SeverityObservation::exact(x - d))
        .collect();

    let f_trunc = fit_evt_mle(EvtFamily::ParetoII, &trunc_obs).expect("trunc");
    let f_shift = fit_evt_mle(EvtFamily::ParetoII, &shifted_obs).expect("shift");
    let (
        FittedEvtDistribution::ParetoII {
            alpha: a1,
            lambda: l1,
        },
        FittedEvtDistribution::ParetoII {
            alpha: a2,
            lambda: l2,
        },
    ) = (f_trunc.distribution, f_shift.distribution)
    else {
        panic!("expected ParetoII");
    };
    assert!((a1 - a2).abs() < 1e-6, "a1={a1} a2={a2}");
    assert!(((l1 + d) - l2).abs() < 1e-4, "l1+d={} l2={l2}", l1 + d);
}

/// SplitMix64 (Steele, Lea & Flood 2014) seeded test generator.
struct SplitMix64(u64);

impl SplitMix64 {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        normal_inv_cdf(self.uniform())
    }
}

const TEST_SEED: u64 = 42069;
const RECOVERY_N: usize = 2_000;
/// Recovered parameters must lie within this many delta-method standard errors.
const RECOVERY_SE_MULT: f64 = 4.0;

fn assert_recovers(fam: EvtFamily, xs: &[f64], truth: &[f64]) {
    let obs: Vec<SeverityObservation> = xs.iter().map(|&x| SeverityObservation::exact(x)).collect();
    let res = fit_evt_mle(fam, &obs).expect("evt family fit");
    assert!(res.converged, "{fam:?} did not converge");
    assert!(res.log_likelihood.is_finite());
    assert!(res.diagnostics.ks_statistic >= 0.0 && res.diagnostics.ks_statistic <= 1.0);
    let est = estimated_values(&res.distribution);
    let names = res.distribution.parameter_names();
    for (i, &t) in truth.iter().enumerate() {
        let se = res.standard_errors[i];
        assert!(se.is_finite() && se > 0.0, "{fam:?} {}: se={se}", names[i]);
        assert!(
            (est[i] - t).abs() <= RECOVERY_SE_MULT * se,
            "{fam:?} {}: est {} truth {t} se {se}",
            names[i],
            est[i]
        );
    }
}

#[test]
fn gpd_burr_gamma_ig_and_spliced_recover_seeded_parameters_with_mean_excess() {
    let mut rng = SplitMix64(TEST_SEED);
    let n = RECOVERY_N;

    // GPD(xi = 0.3, beta = 500) excesses over u = 200.
    let (u, xi, beta) = (200.0, 0.3, 500.0);
    let gpd: Vec<f64> = (0..n)
        .map(|_| u + beta / xi * (rng.uniform().powf(-xi) - 1.0))
        .collect();
    assert_recovers(EvtFamily::Gpd { threshold: u }, &gpd, &[xi, beta]);

    // Burr XII(alpha = 2, gamma = 1.5, theta = 1000), lambda = theta^gamma.
    let (a, g, th): (f64, f64, f64) = (2.0, 1.5, 1000.0);
    let burr: Vec<f64> = (0..n)
        .map(|_| th * (rng.uniform().powf(-1.0 / a) - 1.0).powf(1.0 / g))
        .collect();
    assert_recovers(EvtFamily::BurrXii, &burr, &[a, g, th.powf(g)]);

    // Gamma(shape 3, rate 0.002) as a sum of three exponentials.
    let rate = 0.002;
    let gam: Vec<f64> = (0..n)
        .map(|_| (0..3).map(|_| -rng.uniform().ln() / rate).sum())
        .collect();
    assert_recovers(EvtFamily::Gamma, &gam, &[3.0, rate]);

    // Inverse Gaussian(mu = 1000, lambda = 2000), Michael–Schucany–Haas (1976).
    let (mu, lam) = (1000.0, 2000.0);
    let ig: Vec<f64> = (0..n)
        .map(|_| {
            let nu = rng.normal();
            let y = nu * nu;
            let x = mu + mu * mu * y / (2.0 * lam)
                - mu / (2.0 * lam) * (4.0 * mu * lam * y + mu * mu * y * y).sqrt();
            if rng.uniform() <= mu / (mu + x) {
                x
            } else {
                mu * mu / x
            }
        })
        .collect();
    assert_recovers(EvtFamily::InverseGaussian, &ig, &[mu, lam]);

    // C0 spliced Lognormal(6, 1) body on (0, 1000] + GPD(0.3, 600) tail; the body
    // weight is implied by density continuity w = F1(u) / (F1(u) + beta f1(u)).
    let (b_mu, b_sigma, su, t_xi, t_beta) = (6.0, 1.0, 1000.0, 0.3, 600.0);
    let body = FittedEvtDistribution::Lognormal {
        mu: b_mu,
        sigma: b_sigma,
    };
    let f1_u = body.cdf(su);
    let w = f1_u / (f1_u + t_beta * body.log_pdf(su).exp());
    let spliced: Vec<f64> = (0..n)
        .map(|_| {
            if rng.uniform() < w {
                let z = normal_inv_cdf(rng.uniform() * f1_u);
                b_sigma.mul_add(z, b_mu).exp()
            } else {
                su + t_beta / t_xi * (rng.uniform().powf(-t_xi) - 1.0)
            }
        })
        .collect();
    assert_recovers(
        EvtFamily::SplicedBodyGpd {
            body: SpliceBodyFamily::Lognormal,
            threshold: su,
            continuity: SpliceContinuity::C0Continuous,
        },
        &spliced,
        &[b_mu, b_sigma, w, t_xi, t_beta],
    );

    // C1 spliced fit on KPW Data Set B stays well-defined.
    let obs: Vec<SeverityObservation> = KPW_DATA_B
        .iter()
        .map(|&x| SeverityObservation::exact(x))
        .collect();
    let res = fit_evt_mle(
        EvtFamily::SplicedBodyGpd {
            body: SpliceBodyFamily::Lognormal,
            threshold: 1000.0,
            continuity: SpliceContinuity::C1Differentiable,
        },
        &obs,
    )
    .expect("C1 spliced fit");
    assert!(res.log_likelihood.is_finite());
    assert!(res.diagnostics.ks_statistic >= 0.0 && res.diagnostics.ks_statistic <= 1.0);

    let me1 = empirical_mean_excess(&KPW_DATA_B, 200.0).expect("me 200");
    let me2 = empirical_mean_excess(&KPW_DATA_B, 800.0).expect("me 800");
    assert!(me2 > me1, "heavy-tailed mean excess should increase");
}
