//! Regularized GLMs (Elastic Net / Ridge / LASSO via Penalized IRLS + Cyclic
//! Coordinate Descent), B-spline & Natural Cubic Spline bases, Negative Binomial /
//! Hurdle / Zero-Inflated Poisson frequency models, and Bühlmann-in-GLM /
//! Laplace-approximated Random-Intercept GLMMs for high-cardinality territories
//! and class codes.

use crate::error::PricingError;
use crate::special::{digamma, ln_gamma};
use crate::validate::{
    require_finite, require_non_negative, require_positive, require_unit_interval,
};
use actuarial_core::linalg::cholesky_solve;
use serde::{Deserialize, Serialize};

/// Overflow-safe bound on the linear predictor `|η|` (`exp(709.78)` is the `f64` limit).
/// A fit whose linear predictor leaves `[-ETA_OVERFLOW_BOUND, ETA_OVERFLOW_BOUND]` is
/// reported as [`PricingError::NonConvergence`] (prediction: [`PricingError::OutOfBounds`]).
pub const ETA_OVERFLOW_BOUND: f64 = 700.0;
/// Columns with weighted standard deviation below this are treated as constant and dropped.
const ZERO_SD_TOL: f64 = 1e-12;
/// Inner coordinate-descent stopping threshold on the largest coordinate change.
const CD_INNER_TOL: f64 = 1e-10;
/// Initial Negative Binomial dispersion `θ` when estimated by profile MLE.
const NB_THETA_INIT: f64 = 5.0;
/// Floor on the initial zero-truncated Poisson rate `λ_0 = max(ȳ - 1, floor)`.
const ZTP_INIT_RATE_FLOOR: f64 = 0.1;
/// Below this rate `λ`, zero-truncated Poisson mean/variance use their Taylor series.
const ZTP_SERIES_THRESHOLD: f64 = 1e-4;
/// Floor on IRLS working weights `V(μ)` used as divisors.
const IRLS_WEIGHT_FLOOR: f64 = 1e-12;
/// Floor on the initial mean `ȳ` used to set the intercept start `ln(ȳ)`.
const MEAN_INIT_FLOOR: f64 = 1e-4;
/// EM convergence threshold on the largest change in ZIP posterior structural-zero probabilities.
const ZIP_EM_TOL: f64 = 1e-6;
/// GLMM joint-mode Newton stop: Newton decrement `½ Δθᵀ∇h` (nats).
const GLMM_NEWTON_DECREMENT_TOL: f64 = 1e-10;
/// Maximum step-halvings per GLMM joint-mode Newton iteration.
const GLMM_MAX_STEP_HALVINGS: usize = 30;
/// Relative round-off slack accepted when testing ascent of the GLMM penalized log-likelihood.
const GLMM_ASCENT_SLACK: f64 = 1e-12;
/// Grid step on `ln τ²` for the GLMM variance search.
const GLMM_LN_TAU2_GRID_STEP: f64 = 1.0;
/// Initial upper end of the `ln τ²` grid (expanded while the maximum sits at the top).
const GLMM_LN_TAU2_GRID_HI: f64 = 2.0;
/// Golden-section stopping width on `ln τ²`.
const GLMM_LN_TAU2_TOL: f64 = 1e-6;
/// Maximum golden-section iterations on `ln τ²`.
const GLMM_TAU_GOLDEN_MAX_ITERS: usize = 100;
/// Hard upper bound on the GLMM random-effect variance `τ²` (log-scale sd 100).
const GLMM_TAU2_MAX: f64 = 1e4;
/// Lower bound on the GLMM random-effect variance `τ²`.
const GLMM_TAU2_FLOOR: f64 = 1e-8;
/// Clamp `[eps, 1 - eps]` on the mean response used to initialize Binomial intercepts.
const BINOMIAL_INIT_EPS: f64 = 1e-4;
/// Floor on Binomial variance / derivative terms used as IRLS divisors.
const BINOMIAL_VAR_FLOOR: f64 = 1e-9;

/// Return `lin` if it is finite and within [`ETA_OVERFLOW_BOUND`], else `NonConvergence`.
#[inline]
fn checked_eta(lin: f64) -> Result<f64, PricingError> {
    if lin.is_finite() && lin.abs() <= ETA_OVERFLOW_BOUND {
        Ok(lin)
    } else {
        Err(PricingError::NonConvergence(
            "linear predictor left the overflow-safe range |eta| <= ETA_OVERFLOW_BOUND",
        ))
    }
}

/// Zero-truncated Poisson conditional mean `m = λ / (1 - e^{-λ})` and variance
/// `v = m (1 + λ - m)` (`= dm/dη` for `η = ln λ`), with Taylor series for small `λ`.
#[inline]
fn ztp_mean_var(lambda: f64) -> (f64, f64) {
    if lambda < ZTP_SERIES_THRESHOLD {
        let l2 = lambda * lambda;
        (1.0 + 0.5 * lambda + l2 / 12.0, 0.5 * lambda + l2 / 6.0)
    } else {
        let m = lambda / -(-lambda).exp_m1();
        // m - lambda = m exp(-lambda). Avoid losing the 1 at large rates.
        (m, m * (1.0 - m * (-lambda).exp()))
    }
}

/// Complementary log-log inverse link `π = 1 - exp(-e^η)` (cancellation-free via `expm1`).
#[inline]
fn cloglog_mean(eta: f64) -> f64 {
    -(-eta.exp()).exp_m1()
}

/// Inverse link / conditional mean for a regularized family at linear predictor `e`.
#[inline]
fn family_mean(family: RegularizedGlmFamily, e: f64) -> f64 {
    match family {
        RegularizedGlmFamily::BinomialLogit => 1.0 / (1.0 + (-e).exp()),
        RegularizedGlmFamily::BinomialCloglog => cloglog_mean(e),
        RegularizedGlmFamily::ZeroTruncatedPoisson => ztp_mean_var(e.exp()).0,
        _ => e.exp(),
    }
}

// ===========================================================================
// 3.1 Penalized IRLS + Cyclic Coordinate Descent (Elastic Net GLM)
// ===========================================================================

/// Exponential-dispersion family for [`fit_regularized_glm`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RegularizedGlmFamily {
    /// Poisson log-link (`V(μ) = μ`).
    Poisson,
    /// Gamma log-link (`V(μ) = μ^2`).
    Gamma,
    /// Tweedie log-link (`V(μ) = μ^p`, `p ∈ (1, 2)`).
    Tweedie {
        /// Tweedie variance power `p ∈ (1, 2)`.
        power: f64,
    },
    /// Negative Binomial log-link (`V(μ) = μ + μ^2 / θ`) with optional fixed
    /// dispersion `theta` (`None` estimates `θ` via 1D Newton–Raphson profile MLE).
    NegativeBinomial {
        /// Optional fixed dispersion `θ > 0` (`None` = estimate via profile MLE).
        fixed_theta: Option<f64>,
    },
    /// Binary Logistic (`logit(π) = η`, used internally by ZIP and standalone).
    BinomialLogit,
    /// Binary complementary log-log (`ln(-ln(1 - π)) = η`, i.e. `π = 1 - exp(-e^η)`),
    /// fitted by Fisher scoring (McCullagh & Nelder 1989, §4.3.1). With offset `ln E_i`
    /// this is `P(N_i > 0)` for a Poisson process with rate `e^{x_i^T β}` over exposure
    /// `E_i`, so it is exposure-consistent; used by the Hurdle zero part.
    BinomialCloglog,
    /// Zero-truncated Poisson for positive counts `y >= 1` (`ln λ = η`,
    /// `E[Y | Y > 0] = λ / (1 - e^{-λ})`), fitted by exact Fisher scoring on
    /// `Σ w [y η - e^η - ln(1 - e^{-e^η})]`. Used by the Hurdle count part.
    /// `fitted_means` / `predict` return the conditional mean `E[Y | Y > 0]`.
    ZeroTruncatedPoisson,
}

/// Configuration for [`fit_regularized_glm`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegularizedGlmOptions {
    /// Distribution family.
    pub family: RegularizedGlmFamily,
    /// Overall regularization strength `λ >= 0` (`0.0` = unpenalized).
    pub lambda: f64,
    /// Elastic Net mixing parameter `α ∈ [0, 1]` (`0.0` = Ridge, `1.0` = LASSO).
    pub alpha: f64,
    /// Maximum outer IRLS iterations.
    pub max_outer_iter: usize,
    /// Maximum inner coordinate-descent sweeps per IRLS step.
    pub max_inner_iter: usize,
    /// Convergence tolerance for outer IRLS objective and parameter change.
    pub tolerance: f64,
}

impl Default for RegularizedGlmOptions {
    fn default() -> Self {
        Self {
            family: RegularizedGlmFamily::Poisson,
            lambda: 0.0,
            alpha: 0.0,
            max_outer_iter: 150,
            max_inner_iter: 200,
            tolerance: 1e-8,
        }
    }
}

/// Output of [`fit_regularized_glm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegularizedGlmResult {
    /// Unpenalized intercept `β_0` on the original feature scale.
    pub intercept: f64,
    /// Penalized slope coefficients `β_1..β_p` on the original feature scale.
    pub coefficients: Vec<f64>,
    /// Fitted means `μ_i` on the training observations.
    pub fitted_means: Vec<f64>,
    /// Fitted Negative Binomial dispersion `θ` (`Some` only for `NegativeBinomial`).
    pub nb_theta: Option<f64>,
    /// Penalized objective value at convergence.
    pub objective: f64,
    /// Outer IRLS iterations executed.
    pub iterations: usize,
    /// Whether outer IRLS converged within tolerance.
    pub converged: bool,
}

impl RegularizedGlmResult {
    /// Predict expected responses `μ_i = g⁻¹(β_0 + x_i^T β + offset_i)` on new data.
    pub fn predict(
        &self,
        family: RegularizedGlmFamily,
        x: &[f64],
        n: usize,
        p: usize,
        offsets: Option<&[f64]>,
    ) -> Result<Vec<f64>, PricingError> {
        if n == 0 || p == 0 {
            return Err(PricingError::EmptyInput("n and p must be >= 1"));
        }
        if p != self.coefficients.len() || n.checked_mul(p) != Some(x.len()) {
            return Err(PricingError::DimensionMismatch(
                "x dimensions must match n * coefficients.len()",
            ));
        }
        if let Some(os) = offsets
            && os.len() != n
        {
            return Err(PricingError::DimensionMismatch(
                "offsets length must match n",
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(PricingError::InvalidParameter(
                "design matrix entries must be finite",
            ));
        }
        if let Some(os) = offsets
            && os.iter().any(|v| !v.is_finite())
        {
            return Err(PricingError::InvalidParameter("offsets must be finite"));
        }

        let offsets = offsets
            .unwrap_or_default()
            .iter()
            .copied()
            .chain(std::iter::repeat(0.0));
        predicted_means(family, x, self.intercept, &self.coefficients, offsets).map_err(|_| {
            PricingError::OutOfBounds("linear predictor outside |eta| <= ETA_OVERFLOW_BOUND")
        })
    }

    /// Return `(name, exp(beta_j))` multiplicative relativities (intercept first, then slopes).
    pub fn relativities(
        &self,
        feature_names: Option<&[&str]>,
    ) -> Result<Vec<(String, f64)>, PricingError> {
        if let Some(names) = feature_names
            && names.len() != self.coefficients.len()
        {
            return Err(PricingError::DimensionMismatch(
                "feature_names length must match number of slope coefficients",
            ));
        }
        let mut names = feature_names.unwrap_or_default().iter().copied();
        let mut out = Vec::with_capacity(self.coefficients.len() + 1);
        out.push(("intercept".to_owned(), self.intercept.exp()));
        for (j, &b) in self.coefficients.iter().enumerate() {
            let name = names
                .next()
                .map_or_else(|| format!("x{}", j + 1), str::to_owned);
            out.push((name, b.exp()));
        }
        Ok(out)
    }
}

/// Fit and prediction use the same back-transformed coefficients. Callers
/// validate the row width and supply one offset per row (zero if omitted).
fn predicted_means(
    family: RegularizedGlmFamily,
    x: &[f64],
    intercept: f64,
    beta: &[f64],
    offsets: impl Iterator<Item = f64>,
) -> Result<Vec<f64>, PricingError> {
    x.chunks_exact(beta.len())
        .zip(offsets)
        .map(|(row, offset)| {
            let eta = row
                .iter()
                .zip(beta)
                .fold(intercept + offset, |e, (x, b)| e + x * b);
            Ok(family_mean(family, checked_eta(eta)?))
        })
        .collect()
}

#[inline]
fn soft_threshold(u: f64, tau: f64) -> f64 {
    if u > tau {
        u - tau
    } else if u < -tau {
        u + tau
    } else {
        0.0
    }
}

fn eval_neg_ll(
    family: RegularizedGlmFamily,
    y: &[f64],
    eta: &[f64],
    weights: &[f64],
    nb_theta: f64,
) -> f64 {
    let mut nll = 0.0;
    for ((&yi, &ei), &wi) in y.iter().zip(eta).zip(weights) {
        if wi == 0.0 {
            continue;
        }
        let term = match family {
            RegularizedGlmFamily::Poisson => ei.exp() - yi * ei,
            RegularizedGlmFamily::Gamma => yi * (-ei).exp() + ei,
            RegularizedGlmFamily::Tweedie { power } => {
                let mu = ei.exp();
                -(yi * mu.powf(1.0 - power) / (1.0 - power) - mu.powf(2.0 - power) / (2.0 - power))
            }
            RegularizedGlmFamily::NegativeBinomial { .. } => {
                let mu = ei.exp();
                let th = nb_theta;
                -(ln_gamma(yi + th) - ln_gamma(th) + th * th.ln() + yi * mu.max(1e-300).ln()
                    - (yi + th) * (mu + th).ln())
            }
            RegularizedGlmFamily::BinomialLogit => {
                // ln(1 + exp(ei)) - yi * ei
                let log1p_exp = if ei > 0.0 {
                    ei + (-ei).exp().ln_1p()
                } else {
                    ei.exp().ln_1p()
                };
                log1p_exp - yi * ei
            }
            RegularizedGlmFamily::BinomialCloglog => {
                // -[y ln π + (1 - y) ln(1 - π)] with ln(1 - π) = -e^η.
                let lam = ei.exp();
                -yi * (-(-lam).exp_m1()).ln() + (1.0 - yi) * lam
            }
            RegularizedGlmFamily::ZeroTruncatedPoisson => {
                // e^η - y η + ln(1 - e^{-e^η})
                let lam = ei.exp();
                lam - yi * ei + (-(-lam).exp_m1()).ln()
            }
        };
        nll += wi * term;
    }
    nll
}

/// 1D Newton–Raphson profile MLE for Negative Binomial dispersion `θ > 0`
/// using `digamma` and finite-difference trigamma.
fn update_nb_theta(y: &[f64], mu: &[f64], weights: &[f64], init_theta: f64) -> f64 {
    let score = |log_th: f64| -> f64 {
        let th = log_th.exp();
        let mut s = 0.0;
        for ((&yi, &mui), &wi) in y.iter().zip(mu).zip(weights) {
            if wi == 0.0 {
                continue;
            }
            s += wi
                * (digamma(yi + th) - digamma(th) + th.ln() + 1.0
                    - (mui + th).ln()
                    - (yi + th) / (mui + th));
        }
        s * th // d/d(ln theta)
    };

    let mut log_th = init_theta.clamp(1e-3, 1e8).ln();
    let h = 1e-4;
    for _ in 0..25 {
        let g = score(log_th);
        if !g.is_finite() || g.abs() < 1e-8 {
            break;
        }
        let d = (score(log_th + h) - score(log_th - h)) / (2.0 * h);
        if !d.is_finite() || d >= -1e-12 {
            // Concave ascent step fallback.
            log_th = (log_th + 0.1 * g.signum()).clamp(-6.0, 18.0);
        } else {
            let step = (-g / d).clamp(-1.5, 1.5);
            log_th = (log_th + step).clamp(-6.0, 18.0);
        }
    }
    log_th.exp()
}

/// Return the weighted information and the increment z - eta directly.
/// Subtracting eta from a rounded working response can erase small updates.
fn working_step(family: RegularizedGlmFamily, e: f64, y: f64, w: f64, theta: f64) -> (f64, f64) {
    if w == 0.0 {
        return (0.0, 0.0);
    }
    match family {
        RegularizedGlmFamily::BinomialLogit => {
            let prob = family_mean(family, e);
            let pq = (prob * (1.0 - prob)).max(BINOMIAL_VAR_FLOOR);
            (w * pq, (y - prob) / pq)
        }
        RegularizedGlmFamily::BinomialCloglog => {
            let lam = e.exp();
            let prob = cloglog_mean(e);
            let surv = (-lam).exp();
            let dmu = (lam * surv).max(BINOMIAL_VAR_FLOOR);
            let var = (prob * surv).max(BINOMIAL_VAR_FLOOR);
            (w * dmu * dmu / var, (y - prob) / dmu)
        }
        RegularizedGlmFamily::ZeroTruncatedPoisson => {
            let (m, v) = ztp_mean_var(e.exp());
            let v = v.max(IRLS_WEIGHT_FLOOR);
            (w * v, (y - m) / v)
        }
        RegularizedGlmFamily::Poisson => {
            let m = e.exp();
            (w * m, (y - m) / m.max(IRLS_WEIGHT_FLOOR))
        }
        RegularizedGlmFamily::Gamma => {
            let m = e.exp();
            (w, (y - m) / m.max(IRLS_WEIGHT_FLOOR))
        }
        RegularizedGlmFamily::Tweedie { power } => {
            let m = e.exp();
            (w * m.powf(2.0 - power), (y - m) / m.max(IRLS_WEIGHT_FLOOR))
        }
        RegularizedGlmFamily::NegativeBinomial { .. } => {
            let m = e.exp();
            (
                w * m / (1.0 + m / theta),
                (y - m) / m.max(IRLS_WEIGHT_FLOOR),
            )
        }
    }
}

/// Fit a penalized Elastic Net GLM (`Poisson`, `Gamma`, `Tweedie`,
/// `NegativeBinomial`, `BinomialLogit`, `BinomialCloglog`, or `ZeroTruncatedPoisson`)
/// via Penalized IRLS with cyclic coordinate descent.
///
/// * `x` — row-major `n × p` feature matrix (without intercept column; `p >= 1`).
/// * `y` — response vector of length `n`.
/// * `weights` — optional non-negative observation weights (defaults to `1.0`).
/// * `offsets` — optional linear-predictor offsets `o_i` (e.g. `ln(exposure_i)`, defaults to `0.0`).
pub fn fit_regularized_glm(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    weights: Option<&[f64]>,
    offsets: Option<&[f64]>,
    options: RegularizedGlmOptions,
) -> Result<RegularizedGlmResult, PricingError> {
    if n == 0 || p == 0 {
        return Err(PricingError::EmptyInput(
            "design matrix must have n > 0 and p > 0",
        ));
    }
    if n.checked_mul(p) != Some(x.len()) || y.len() != n {
        return Err(PricingError::DimensionMismatch(
            "x must have length n * p and y must have length n",
        ));
    }
    require_non_negative(options.lambda, "lambda must be >= 0")?;
    require_unit_interval(options.alpha, "alpha must be in [0, 1]")?;
    require_positive(options.tolerance, "tolerance must be > 0")?;
    if options.max_outer_iter == 0 || options.max_inner_iter == 0 {
        return Err(PricingError::InvalidParameter(
            "max_outer_iter and max_inner_iter must be >= 1",
        ));
    }
    if let RegularizedGlmFamily::Tweedie { power } = options.family
        && !(power.is_finite() && power > 1.0 && power < 2.0)
    {
        return Err(PricingError::InvalidParameter(
            "Tweedie power must lie in (1, 2)",
        ));
    }
    if let RegularizedGlmFamily::NegativeBinomial {
        fixed_theta: Some(th),
    } = options.family
    {
        require_positive(th, "fixed_theta must be > 0")?;
    }

    let unit_weights;
    let weights = if let Some(ws) = weights {
        if ws.len() != n {
            return Err(PricingError::DimensionMismatch(
                "weights length must equal n",
            ));
        }
        for &wi in ws {
            require_non_negative(wi, "weights must be >= 0")?;
        }
        ws
    } else {
        unit_weights = vec![1.0; n];
        &unit_weights
    };
    let zero_offsets;
    let offsets = if let Some(os) = offsets {
        if os.len() != n {
            return Err(PricingError::DimensionMismatch(
                "offsets length must equal n",
            ));
        }
        for &oi in os {
            require_finite(oi, "offsets must be finite")?;
        }
        os
    } else {
        zero_offsets = vec![0.0; n];
        &zero_offsets
    };

    for &xi in x {
        require_finite(xi, "design matrix entries must be finite")?;
    }
    for &yi in y {
        require_finite(yi, "response values must be finite")?;
        match options.family {
            RegularizedGlmFamily::Gamma => require_positive(yi, "Gamma response must be > 0")?,
            RegularizedGlmFamily::BinomialLogit | RegularizedGlmFamily::BinomialCloglog => {
                require_unit_interval(yi, "Binomial response must be in [0, 1]")?;
            }
            RegularizedGlmFamily::ZeroTruncatedPoisson => {
                if !(yi >= 1.0) {
                    return Err(PricingError::InvalidParameter(
                        "ZeroTruncatedPoisson response must be >= 1",
                    ));
                }
            }
            _ => require_non_negative(yi, "count/Tweedie response must be >= 0")?,
        }
    }

    let total_w: f64 = weights.iter().sum();
    require_positive(total_w, "sum of weights must be > 0")?;

    // Weighted column standardization (dropping zero-variance columns cleanly).
    let (col_means, col_sds) = weighted_column_moments(x, p, weights, total_w);
    let mut x_std = vec![0.0; n * p]; // column-major: col j at j*n..(j+1)*n
    for (j, (column, (&m, &sd))) in x_std
        .chunks_exact_mut(n)
        .zip(col_means.iter().zip(&col_sds))
        .enumerate()
    {
        if sd >= ZERO_SD_TOL {
            let values = x.iter().skip(j).step_by(p);
            for ((entry, &xi), &wi) in column.iter_mut().zip(values).zip(weights) {
                if wi > 0.0 {
                    *entry = standardize(xi, m, sd);
                }
            }
        }
    }

    // Initialize intercept from weighted mean response.
    let y_bar: f64 = y
        .iter()
        .zip(weights.iter())
        .map(|(yi, wi)| yi * wi)
        .sum::<f64>()
        / total_w;
    let off_bar: f64 = offsets
        .iter()
        .zip(weights.iter())
        .map(|(oi, wi)| oi * wi)
        .sum::<f64>()
        / total_w;
    let mut beta0 = if options.family == RegularizedGlmFamily::BinomialLogit {
        let p0 = y_bar.clamp(BINOMIAL_INIT_EPS, 1.0 - BINOMIAL_INIT_EPS);
        (p0 / (1.0 - p0)).ln() - off_bar
    } else if options.family == RegularizedGlmFamily::BinomialCloglog {
        let p0 = y_bar.clamp(BINOMIAL_INIT_EPS, 1.0 - BINOMIAL_INIT_EPS);
        (-(-p0).ln_1p()).ln() - off_bar
    } else {
        let start_mean = if options.family == RegularizedGlmFamily::ZeroTruncatedPoisson {
            (y_bar - 1.0).max(ZTP_INIT_RATE_FLOOR)
        } else {
            y_bar.max(MEAN_INIT_FLOOR)
        };
        start_mean.ln() - off_bar
    };
    let mut beta = vec![0.0; p];
    let mut nb_theta = match options.family {
        RegularizedGlmFamily::NegativeBinomial { fixed_theta } => {
            fixed_theta.unwrap_or(NB_THETA_INIT)
        }
        _ => 1.0,
    };

    let mut eta = vec![0.0; n];
    let mut irls_w = vec![0.0; n];
    let mut resid = vec![0.0; n];

    let mut prev_obj = f64::INFINITY;
    let mut converged = false;
    let mut iterations = 0usize;

    let l1_pen = options.lambda * options.alpha;
    let l2_pen = options.lambda * (1.0 - options.alpha);

    for (e, &offset) in eta.iter_mut().zip(offsets) {
        *e = checked_eta(beta0 + offset)?;
    }
    let mut prev_beta = vec![0.0; p];
    for outer in 0..options.max_outer_iter {
        iterations = outer + 1;
        let prev_beta0 = beta0;
        prev_beta.copy_from_slice(&beta);

        let samples = y.iter().zip(weights).zip(&eta);
        for (((&yi, &wi), &e), (weight, residual)) in samples.zip(irls_w.iter_mut().zip(&mut resid))
        {
            (*weight, *residual) = working_step(options.family, e, yi, wi, nb_theta);
        }

        let sum_irls_w: f64 = irls_w.iter().sum();
        if !(sum_irls_w > 0.0) || !sum_irls_w.is_finite() {
            return Err(PricingError::NonConvergence(
                "IRLS working weights collapsed",
            ));
        }

        // Cyclic coordinate descent on the weighted quadratic approximation.
        for _inner in 0..options.max_inner_iter {
            let mut max_delta = 0.0_f64;

            // 1. Unpenalized intercept update.
            let num0: f64 = irls_w.iter().zip(resid.iter()).map(|(w, r)| w * r).sum();
            let d0 = num0 / sum_irls_w;
            if d0.abs() > 0.0 {
                beta0 += d0;
                for r in &mut resid {
                    *r -= d0;
                }
                max_delta = max_delta.max(d0.abs());
            }

            // 2. Penalized coordinates j = 0..p.
            for ((col, &sd), coefficient) in x_std.chunks_exact(n).zip(&col_sds).zip(&mut beta) {
                if sd < ZERO_SD_TOL {
                    continue;
                }
                let bj = *coefficient;
                let mut u_j = 0.0;
                let mut v_j = 0.0;
                for ((&xij, &wi), &r) in col.iter().zip(&irls_w).zip(&resid) {
                    u_j += wi * xij * (r + xij * bj);
                    v_j += wi * xij * xij;
                }
                u_j /= total_w;
                v_j /= total_w;
                let b_new = soft_threshold(u_j, l1_pen) / (v_j + l2_pen).max(1e-15);
                let db = b_new - bj;
                if db != 0.0 {
                    *coefficient = b_new;
                    for (r, &xij) in resid.iter_mut().zip(col) {
                        *r -= xij * db;
                    }
                    max_delta = max_delta.max(db.abs());
                }
            }

            if max_delta < CD_INNER_TOL {
                break;
            }
        }

        // Refresh the predictor once for the likelihood and the next IRLS step.
        for (e, &offset) in eta.iter_mut().zip(offsets) {
            *e = beta0 + offset;
        }
        for (col, &b) in x_std.chunks_exact(n).zip(&beta) {
            if b != 0.0 {
                for (e, &xi) in eta.iter_mut().zip(col) {
                    *e += xi * b;
                }
            }
        }
        for &e in &eta {
            checked_eta(e)?;
        }

        if let RegularizedGlmFamily::NegativeBinomial { fixed_theta: None } = options.family {
            // The residual workspace is free until the next working step.
            for (mean, &e) in resid.iter_mut().zip(&eta) {
                *mean = e.exp();
            }
            nb_theta = update_nb_theta(y, &resid, weights, nb_theta);
        }

        let nll = eval_neg_ll(options.family, y, &eta, weights, nb_theta) / total_w;
        let l1: f64 = beta.iter().map(|b| b.abs()).sum();
        let l2: f64 = beta.iter().map(|b| b * b).sum();
        let obj = nll + l1_pen * l1 + 0.5 * l2_pen * l2;

        let max_param_diff = (beta0 - prev_beta0).abs().max(
            beta.iter()
                .zip(prev_beta.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max),
        );
        if !obj.is_finite() {
            return Err(PricingError::NonConvergence(
                "penalized objective became non-finite",
            ));
        }
        if (obj - prev_obj).abs() <= options.tolerance * (1.0 + obj.abs())
            && max_param_diff <= options.tolerance
        {
            prev_obj = obj;
            converged = true;
            break;
        }
        prev_obj = obj;
    }

    // Back-transform coefficients to original feature scale.
    let mut orig_intercept = beta0;
    for ((b, &mean), &sd) in beta.iter_mut().zip(&col_means).zip(&col_sds) {
        if sd >= ZERO_SD_TOL {
            *b /= sd;
            orig_intercept -= mean * *b;
        }
    }

    let fitted_means = predicted_means(
        options.family,
        x,
        orig_intercept,
        &beta,
        offsets.iter().copied(),
    )?;
    Ok(RegularizedGlmResult {
        intercept: orig_intercept,
        coefficients: beta,
        fitted_means,
        nb_theta: matches!(
            options.family,
            RegularizedGlmFamily::NegativeBinomial { .. }
        )
        .then_some(nb_theta),
        objective: prev_obj,
        iterations,
        converged,
    })
}

// ===========================================================================
// Hurdle Poisson & Zero-Inflated Poisson (ZIP) Frequency Models
// ===========================================================================

/// Output of [`fit_hurdle_poisson`] and [`fit_zero_inflated_poisson`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZeroModifiedPoissonResult {
    /// Binary part: for Hurdle, `P(Y > 0)` from a complementary log-log GLM with the
    /// exposure offset ([`RegularizedGlmFamily::BinomialCloglog`]; predict with that family
    /// and `ln E` offsets); for ZIP, the logistic structural-zero probability `π`
    /// ([`RegularizedGlmFamily::BinomialLogit`], no offset — `π` is exposure-independent).
    pub zero_part: RegularizedGlmResult,
    /// Count part: zero-truncated Poisson fit on `y > 0` for Hurdle
    /// ([`RegularizedGlmFamily::ZeroTruncatedPoisson`]; `intercept`/`coefficients` are on
    /// `ln λ`, `fitted_means` are `E[Y | Y > 0]` on the positive rows); Poisson component for ZIP.
    pub count_part: RegularizedGlmResult,
    /// Predicted unconditional means `E[Y_i]` on training observations.
    pub fitted_means: Vec<f64>,
    /// EM iterations executed (`1` for Hurdle).
    pub iterations: usize,
    /// `true` iff both final GLM fits converged and (ZIP) the EM loop met its tolerance.
    pub converged: bool,
}

/// Validate `x`/`y` dimensions plus optional `weights` (finite, `>= 0`) and `offsets` (finite).
fn validate_zero_modified_inputs(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    weights: Option<&[f64]>,
    offsets: Option<&[f64]>,
) -> Result<(), PricingError> {
    if n == 0 || p == 0 {
        return Err(PricingError::EmptyInput("n and p must be >= 1"));
    }
    if n.checked_mul(p) != Some(x.len()) || y.len() != n {
        return Err(PricingError::DimensionMismatch(
            "x must have length n * p and y must have length n",
        ));
    }
    if let Some(ws) = weights {
        if ws.len() != n {
            return Err(PricingError::DimensionMismatch(
                "weights length must equal n",
            ));
        }
        for &wi in ws {
            require_non_negative(wi, "weights must be finite and >= 0")?;
        }
    }
    if let Some(os) = offsets {
        if os.len() != n {
            return Err(PricingError::DimensionMismatch(
                "offsets length must equal n",
            ));
        }
        for &oi in os {
            require_finite(oi, "offsets must be finite")?;
        }
    }
    for &yi in y {
        require_non_negative(yi, "count response must be finite and >= 0")?;
    }
    Ok(())
}

/// Fit a Hurdle Poisson model: (1) a complementary log-log binary GLM for `P(Y > 0)`
/// and (2) a true zero-truncated Poisson GLM ([`RegularizedGlmFamily::ZeroTruncatedPoisson`])
/// on the positive counts `y_i > 0`, so that `E[Y | Y > 0] = λ / (1 - e^{-λ})` is
/// calibrated to the observed positive counts (intercept score equation).
///
/// **Exposure handling.** Both parts use `offsets` (`ln E_i`). The zero part is
/// `P(Y_i > 0) = 1 - exp(-E_i e^{x_i^T γ})` ([`RegularizedGlmFamily::BinomialCloglog`]
/// with offset `ln E_i`): the hurdle probability of a Poisson process with rate
/// `e^{x_i^T γ}` observed over exposure `E_i`, so it scales correctly with exposure
/// (a logit zero part without offset would make `P(Y > 0)` exposure-independent).
/// The count part uses `ln λ_i = x_i^T β + ln E_i`.
///
/// `E[Y_i] = P(Y_i > 0) · λ_i / (1 - e^{-λ_i})`.
#[allow(clippy::too_many_arguments)]
pub fn fit_hurdle_poisson(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    weights: Option<&[f64]>,
    offsets: Option<&[f64]>,
    lambda: f64,
    alpha: f64,
) -> Result<ZeroModifiedPoissonResult, PricingError> {
    validate_zero_modified_inputs(x, n, p, y, weights, offsets)?;
    let y_bin: Vec<f64> = y.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }).collect();
    let zero_part = fit_regularized_glm(
        x,
        n,
        p,
        &y_bin,
        weights,
        offsets,
        RegularizedGlmOptions {
            family: RegularizedGlmFamily::BinomialCloglog,
            lambda,
            alpha,
            ..RegularizedGlmOptions::default()
        },
    )?;

    let mut pos_x = Vec::new();
    let mut pos_y = Vec::new();
    let mut pos_w = Vec::new();
    let mut pos_o = Vec::new();
    let mut ws = weights.unwrap_or_default().iter().copied();
    let mut os = offsets.unwrap_or_default().iter().copied();
    for (row, &count) in x.chunks_exact(p).zip(y) {
        let w = ws.next().unwrap_or(1.0);
        let offset = os.next().unwrap_or(0.0);
        if count > 0.0 {
            pos_x.extend_from_slice(row);
            pos_y.push(count);
            pos_w.push(w);
            pos_o.push(offset);
        }
    }
    if pos_y.is_empty() {
        return Err(PricingError::InvalidParameter(
            "Hurdle Poisson requires at least one positive count observation",
        ));
    }
    let count_family = RegularizedGlmFamily::ZeroTruncatedPoisson;
    let count_part = fit_regularized_glm(
        &pos_x,
        pos_y.len(),
        p,
        &pos_y,
        Some(&pos_w),
        Some(&pos_o),
        RegularizedGlmOptions {
            family: count_family,
            lambda,
            alpha,
            ..RegularizedGlmOptions::default()
        },
    )?;

    let ztp_means = count_part.predict(count_family, x, n, p, offsets)?;
    let fitted_means: Vec<f64> = zero_part
        .fitted_means
        .iter()
        .zip(ztp_means.iter())
        .map(|(&pi_pos, &m)| pi_pos * m)
        .collect();
    let converged = zero_part.converged && count_part.converged;

    Ok(ZeroModifiedPoissonResult {
        zero_part,
        count_part,
        fitted_means,
        iterations: 1,
        converged,
    })
}

/// Fit a Zero-Inflated Poisson (ZIP) model via Expectation-Maximization (EM).
///
/// The EM loop stops once the largest change in posterior structural-zero probabilities
/// on positive-weight rows falls below `1e-6`. `converged` reports whether that happened
/// within `max_em_iter` and both final inner fits converged.
#[allow(clippy::too_many_arguments)]
pub fn fit_zero_inflated_poisson(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    weights: Option<&[f64]>,
    offsets: Option<&[f64]>,
    lambda: f64,
    alpha: f64,
    max_em_iter: usize,
) -> Result<ZeroModifiedPoissonResult, PricingError> {
    validate_zero_modified_inputs(x, n, p, y, weights, offsets)?;
    if max_em_iter == 0 {
        return Err(PricingError::InvalidParameter("max_em_iter must be >= 1"));
    }
    let unit_weights;
    let base_w = if let Some(w) = weights {
        w
    } else {
        unit_weights = vec![1.0; n];
        &unit_weights
    };
    let zero_opts = RegularizedGlmOptions {
        family: RegularizedGlmFamily::BinomialLogit,
        lambda,
        alpha,
        ..RegularizedGlmOptions::default()
    };
    let count_opts = RegularizedGlmOptions {
        family: RegularizedGlmFamily::Poisson,
        lambda,
        alpha,
        ..RegularizedGlmOptions::default()
    };

    // Both initial fits must use the same posterior allocation. Otherwise
    // the first E-step can appear stationary before the count fit is updated.
    let mut gamma: Vec<f64> = y
        .iter()
        .map(|&v| if v == 0.0 { 0.5 } else { 0.0 })
        .collect();
    let mut count_w: Vec<_> = base_w
        .iter()
        .zip(&gamma)
        .map(|(w, g)| w * (1.0 - g))
        .collect();
    let mut zero_part = fit_regularized_glm(x, n, p, &gamma, Some(base_w), None, zero_opts)?;
    let mut count_part = fit_regularized_glm(x, n, p, y, Some(&count_w), offsets, count_opts)?;

    let mut iterations = 0usize;
    let mut em_converged = false;
    for iter in 0..max_em_iter {
        iterations = iter + 1;
        let mut max_diff = 0.0_f64;
        let means = zero_part.fitted_means.iter().zip(&count_part.fitted_means);
        let allocation = gamma.iter_mut().zip(&mut count_w);
        for (((&yi, &w), (&pi, &rate)), (g, cw)) in y.iter().zip(base_w).zip(means).zip(allocation)
        {
            if yi > 0.0 || w == 0.0 {
                continue;
            }
            // Compute both shares directly. A floor on the count share
            // would give high-exposure structural zeros artificial weight.
            let poisson_zero = (1.0 - pi) * (-rate).exp();
            let total = pi + poisson_zero;
            let new_g = pi / total;
            max_diff = max_diff.max((new_g - *g).abs());
            *g = new_g;
            *cw = w * (poisson_zero / total);
        }

        zero_part = fit_regularized_glm(x, n, p, &gamma, Some(base_w), None, zero_opts)?;
        count_part = fit_regularized_glm(x, n, p, y, Some(&count_w), offsets, count_opts)?;

        if max_diff < ZIP_EM_TOL {
            em_converged = true;
            break;
        }
    }

    let fitted_means: Vec<f64> = zero_part
        .fitted_means
        .iter()
        .zip(&count_part.fitted_means)
        .map(|(&pi, &rate)| (1.0 - pi) * rate)
        .collect();
    let converged = em_converged && zero_part.converged && count_part.converged;

    Ok(ZeroModifiedPoissonResult {
        zero_part,
        count_part,
        fitted_means,
        iterations,
        converged,
    })
}

// ===========================================================================
// 3.2 B-Splines (Cox–de Boor) & Natural Cubic Splines
// ===========================================================================

fn spline_matrix(rows: usize, cols: usize) -> Result<Vec<f64>, PricingError> {
    let len = rows.checked_mul(cols).ok_or(PricingError::OutOfBounds(
        "spline basis matrix dimensions overflow usize",
    ))?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| PricingError::OutOfBounds("spline basis matrix exceeds available capacity"))?;
    out.resize(len, 0.0);
    Ok(out)
}

// One Cox–de Boor term. Only active spans contain x. Evaluating the ratio
// elsewhere can overflow even though the term is identically zero.
fn bspline_term(x: f64, start: f64, end: f64, weight: f64) -> f64 {
    if weight == 0.0 || start == end {
        return 0.0;
    }
    let width = end - start;
    let fraction = if width.is_finite() {
        (x - start) / width
    } else {
        (0.5 * x - 0.5 * start) / (0.5 * end - 0.5 * start)
    };
    fraction * weight
}

/// Evaluate the B-spline basis of degree `degree` at points `xs` over
/// non-decreasing knot vector `knots` (`t_0 <= t_1 <= ... <= t_M`) via the
/// Cox–de Boor recursion (`0/0 ≡ 0`).
///
/// The basis is a partition of unity only on the valid domain
/// `[t_degree, t_{M-degree}]`; points outside it return [`PricingError::OutOfBounds`].
/// Each `x` is located in the knot span `[t_k, t_{k+1})` (half-open, `t_k < t_{k+1}`,
/// `degree <= k < M - degree`); at the right endpoint `x = t_{M-degree}` the last non-empty
/// span is used, i.e. the left limit (de Boor 1978). For clamped knots (end multiplicity
/// `degree + 1`) this gives `B_{last}(t_M) = 1`; for unclamped knots it is the continuous
/// left-limit value.
///
/// Returns `(n_basis, row_major_matrix)` where `n_basis = knots.len() - degree - 1`.
pub fn bspline_basis(
    xs: &[f64],
    knots: &[f64],
    degree: usize,
) -> Result<(usize, Vec<f64>), PricingError> {
    if xs.is_empty() {
        return Err(PricingError::EmptyInput("xs must not be empty"));
    }
    let min_knots = degree.checked_mul(2).and_then(|v| v.checked_add(2)).ok_or(
        PricingError::InvalidParameter("B-spline degree overflows usize"),
    )?;
    if knots.len() < min_knots {
        return Err(PricingError::InvalidParameter(
            "knots.len() must be at least 2 * degree + 2",
        ));
    }
    for &[left, right] in knots.array_windows() {
        if !left.is_finite() || !right.is_finite() || right < left {
            return Err(PricingError::InvalidParameter(
                "knots must be finite and non-decreasing",
            ));
        }
    }
    let m = knots.len() - 1;
    let n_basis = m - degree;
    let Some(&[lo, .., hi]) = knots.get(degree..=n_basis) else {
        return Err(PricingError::InvalidParameter("B-spline domain is empty"));
    };
    if !(hi > lo) {
        return Err(PricingError::InvalidParameter(
            "B-spline valid domain [t_degree, t_{M-degree}] must have positive length",
        ));
    }
    let mut out = spline_matrix(xs.len(), n_basis)?;
    let mut prev = vec![0.0; m];
    let mut curr = vec![0.0; m];
    for (row, &x) in out.chunks_exact_mut(n_basis).zip(xs) {
        require_finite(x, "evaluation point x must be finite")?;
        if x < lo || x > hi {
            return Err(PricingError::OutOfBounds(
                "B-spline evaluation point outside valid domain [t_degree, t_{M-degree}]",
            ));
        }
        // Degree zero has half-open spans, reversed at hi to take the left limit.
        for (value, &[left, right]) in prev.iter_mut().zip(knots.array_windows()) {
            let active = if x == hi {
                left < x && x <= right
            } else {
                left <= x && x < right
            };
            *value = f64::from(active);
        }
        for k in 1..=degree {
            // At step k the shifted knot pairs bound exactly m-k output entries.
            let endpoints = knots.array_windows().zip(knots.array_windows().skip(k));
            for ((value, &[u, v]), (&[a, b], &[c, d])) in
                curr.iter_mut().zip(prev.array_windows()).zip(endpoints)
            {
                *value = bspline_term(x, a, c, u) + bspline_term(x, d, b, v);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        for (value, &basis) in row.iter_mut().zip(&prev) {
            *value = basis;
        }
    }

    Ok((n_basis, out))
}

/// Evaluate the Natural Cubic Spline basis of dimension `K = knots.len()`
/// over strictly increasing knots `ξ_1 < ξ_2 < ... < ξ_K` (`K >= 3`).
///
/// Guarantees linear extrapolation outside `[ξ_1, ξ_K]` (`N_k'' = 0` at and
/// beyond both boundary knots). Returns `(K, row_major_matrix)`.
pub fn natural_cubic_spline_basis(
    xs: &[f64],
    knots: &[f64],
) -> Result<(usize, Vec<f64>), PricingError> {
    if xs.is_empty() {
        return Err(PricingError::EmptyInput("xs must not be empty"));
    }
    let k_len = knots.len();
    let &[ref inner @ .., penultimate, last] = knots else {
        return Err(PricingError::InvalidParameter(
            "natural cubic spline requires at least 3 strictly increasing knots",
        ));
    };
    if inner.is_empty()
        || knots
            .array_windows()
            .any(|&[a, b]| !a.is_finite() || !b.is_finite() || b <= a)
    {
        return Err(PricingError::InvalidParameter(
            "natural cubic spline requires at least 3 finite strictly increasing knots",
        ));
    }
    let mut out = spline_matrix(xs.len(), k_len)?;
    let tail = last - penultimate;
    for (row, &x) in out.chunks_exact_mut(k_len).zip(xs) {
        require_finite(x, "evaluation point x must be finite")?;
        let [intercept, linear, columns @ ..] = row else {
            return Err(PricingError::DimensionMismatch(
                "natural spline row is too short",
            ));
        };
        *intercept = 1.0;
        *linear = x;
        for (value, &knot) in columns.iter_mut().zip(inner) {
            let span = last - knot;
            let gap = penultimate - knot;
            // Factor the difference of truncated cubes before evaluating it.
            // Beyond the last knot the cubic and quadratic terms cancel exactly.
            *value = if x <= knot {
                0.0
            } else if x >= last {
                gap * span + gap * tail + 3.0 * (gap * (x - last))
            } else if x <= penultimate {
                let r = x - knot;
                r * (r / span) * r
            } else {
                let r = x - knot;
                let u = x - penultimate;
                gap * (r * (r / span) + r * (u / span) + (u * (u / span)) * (1.0 - u / tail))
            };
            if !value.is_finite() || !span.is_finite() {
                return Err(PricingError::OutOfBounds(
                    "natural cubic spline exceeds floating-point range",
                ));
            }
        }
    }

    Ok((k_len, out))
}

// ===========================================================================
// 3.3 Bühlmann-in-GLM / Laplace-Approximated Random-Intercept GLMM
// ===========================================================================

/// Output of [`fit_random_intercept_glmm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomInterceptGlmmResult {
    /// Fixed-effect intercept `β_0` (unpenalized; estimated jointly with the random intercepts).
    pub intercept: f64,
    /// Fixed-effect slopes `β_1..β_p` (one per input column; `0.0` for a dropped constant
    /// column).
    pub fixed_effects: Vec<f64>,
    /// Fitted random-effect variance `τ^2 ∈ [1e-8, 1e4]`.
    pub tau_squared: f64,
    /// Conditional-mode (BLUP) random intercepts `û_j` for each group `j = 0..n_groups`.
    /// At the joint mode the intercept score equation implies `Σ_j û_j = 0`.
    pub random_intercepts: Vec<f64>,
    /// Implied Bühlmann–Straub credibility weight `Z_j = Σ μ_{ij} / (Σ μ_{ij} + 1/τ^2)` per group.
    pub group_credibilities: Vec<f64>,
    /// Laplace-approximated marginal log-likelihood (including `-ln y!`) at the optimum.
    pub laplace_log_likelihood: f64,
    /// Number of profiled Laplace log-likelihood evaluations (candidate `τ²` values).
    pub iterations: usize,
    /// `τ²` optimum is at the lower bound `1e-8` (no detectable between-group
    /// heterogeneity; a legitimate boundary MLE, does not affect `converged`).
    #[serde(default)]
    pub tau_squared_at_lower_bound: bool,
    /// `τ²` optimum hit the hard upper bound `1e4`; the reported `τ²` is not an interior
    /// optimum and `converged` is `false`.
    #[serde(default)]
    pub tau_squared_at_upper_bound: bool,
    /// `true` iff every joint-mode Newton solve converged, the `ln τ²` search met its
    /// tolerance, and `τ²` is not at the upper bound.
    pub converged: bool,
}

/// Each standardized design row includes a leading 1, even for intercept-only fits.
struct GlmmData<'a> {
    x: Vec<f64>,
    q: usize,
    y: &'a [f64],
    w: Vec<f64>,
    o: Vec<f64>,
    group_ids: &'a [usize],
    n_groups: usize,
    /// `Σ_i w_i ln Γ(y_i + 1)`.
    log_factorial_sum: f64,
}

/// Joint conditional mode `(β̂(τ²), û(τ²))` and the Laplace marginal log-likelihood there.
#[derive(Clone)]
struct JointMode {
    /// `[β_0, β_1..β_p]`.
    beta: Vec<f64>,
    u: Vec<f64>,
    laplace_ll: f64,
    converged: bool,
}

/// One row of the fixed/random cross block and the corresponding random-effect terms.
struct GroupStep<'a> {
    cross: &'a mut [f64],
    diagonal: f64,
    gradient: f64,
    delta: f64,
}

/// Accumulate the lower triangle of scale × x xᵀ in a square row-major matrix.
fn add_outer_product(matrix: &mut [f64], x: &[f64], scale: f64) {
    for (i, (row, &xi)) in matrix.chunks_exact_mut(x.len()).zip(x).enumerate() {
        let factor = scale * xi;
        for (entry, &xj) in row.iter_mut().zip(x).take(i + 1) {
            *entry += factor * xj;
        }
    }
}

impl GlmmData<'_> {
    fn observations(&self) -> impl Iterator<Item = (&[f64], f64, f64, usize)> {
        self.x
            .chunks_exact(self.q)
            .zip(self.y)
            .zip(&self.w)
            .zip(self.group_ids)
            .map(|(((row, &y), &weight), &group)| (row, y, weight, group))
    }

    /// Linear predictors for active rows. Inactive rows have no likelihood contribution.
    fn eta(&self, beta: &[f64], u: &[f64], eta: &mut [f64]) -> Result<(), PricingError> {
        for ((row, _, weight, group), (&offset, out)) in
            self.observations().zip(self.o.iter().zip(eta))
        {
            if weight == 0.0 {
                *out = 0.0;
                continue;
            }
            let effect = u
                .get(group)
                .ok_or(PricingError::OutOfBounds("missing GLMM group effect"))?;
            let lin = row
                .iter()
                .zip(beta)
                .fold(offset + effect, |v, (x, b)| v + x * b);
            *out = checked_eta(lin)?;
        }
        Ok(())
    }

    /// Penalized log-likelihood without the constant factorial term.
    fn penalized_ll(&self, beta: &[f64], u: &[f64], inv_t2: f64, eta: &mut [f64]) -> Option<f64> {
        self.eta(beta, u, eta).ok()?;
        let mut h = 0.0;
        for ((&y, &w), &e) in self.y.iter().zip(&self.w).zip(eta.iter()) {
            if w > 0.0 {
                h += w * (y * e - e.exp());
            }
        }
        h -= 0.5 * inv_t2 * u.iter().map(|v| v * v).sum::<f64>();
        h.is_finite().then_some(h)
    }

    fn group_means(&self, eta: &[f64]) -> Result<Vec<f64>, PricingError> {
        let mut sums = vec![0.0; self.n_groups];
        for ((&group, &w), &e) in self.group_ids.iter().zip(&self.w).zip(eta) {
            let total = sums
                .get_mut(group)
                .ok_or(PricingError::OutOfBounds("missing GLMM group total"))?;
            *total += w * e.exp();
        }
        Ok(sums)
    }

    /// Penalized Newton–Raphson (= PIRLS for the canonical log link) on `θ = [β; u]` with
    /// ridge `1/τ²` on `u` only, solved by Schur complement on the diagonal `u` block.
    fn joint_mode(
        &self,
        tau2: f64,
        start: &JointMode,
        max_iter: usize,
        param_rtol: f64,
    ) -> Result<JointMode, PricingError> {
        let q = self.q;
        let g_n = self.n_groups;
        let inv_t2 = 1.0 / tau2;
        let mut beta = start.beta.clone();
        let mut u = start.u.clone();
        let mut eta = vec![0.0; self.y.len()];
        let mut h =
            self.penalized_ll(&beta, &u, inv_t2, &mut eta)
                .ok_or(PricingError::NonConvergence(
                    "GLMM linear predictor overflowed at the start point",
                ))?;
        let mut converged = false;

        let mut a_mat = vec![0.0; q * q];
        let mut b_mat = vec![0.0; g_n * q]; // row g: Σ_{i∈g} w μ x̃_i
        let mut groups: Vec<_> = b_mat
            .chunks_exact_mut(q)
            .map(|cross| GroupStep {
                cross,
                diagonal: 0.0,
                gradient: 0.0,
                delta: 0.0,
            })
            .collect();
        let mut g_beta = vec![0.0; q];
        let mut rhs = vec![0.0; q];
        let mut trial_beta = vec![0.0; q];
        let mut trial_u = vec![0.0; g_n];

        for _ in 0..max_iter {
            a_mat.fill(0.0);
            g_beta.fill(0.0);
            for (group, &ug) in groups.iter_mut().zip(&u) {
                group.diagonal = inv_t2;
                group.gradient = -ug * inv_t2;
                group.cross.fill(0.0);
            }
            for ((x, y, w, id), &e) in self.observations().zip(&eta) {
                if w == 0.0 {
                    continue;
                }
                let group = groups
                    .get_mut(id)
                    .ok_or(PricingError::OutOfBounds("missing GLMM group block"))?;
                let mu = e.exp();
                let wm = w * mu;
                let residual = w * (y - mu);
                for ((gradient, cross), &v) in g_beta.iter_mut().zip(group.cross.iter_mut()).zip(x)
                {
                    *gradient += residual * v;
                    *cross += wm * v;
                }
                add_outer_product(&mut a_mat, x, wm);
                group.gradient += residual;
                group.diagonal += wm;
            }

            // Schur complement S = A - B^T D^{-1} B, rhs = g_β - B^T D^{-1} g_u.
            rhs.copy_from_slice(&g_beta);
            for group in &groups {
                let inv_d = 1.0 / group.diagonal;
                for (value, &cross) in rhs.iter_mut().zip(group.cross.iter()) {
                    *value -= cross * inv_d * group.gradient;
                }
                add_outer_product(&mut a_mat, group.cross, -inv_d);
            }
            // Copy the lower triangle into the upper triangle before the core solve.
            for j in 1..q {
                let (earlier, current) = a_mat.split_at_mut(j * q);
                for (upper, &lower) in earlier.iter_mut().skip(j).step_by(q).zip(current.iter()) {
                    *upper = lower;
                }
            }
            let d_beta = cholesky_solve(&a_mat, q, &rhs)?;
            let mut decrement = 0.0;
            let mut max_rel_step = 0.0_f64;
            for ((&d, &g), &b) in d_beta.iter().zip(&g_beta).zip(&beta) {
                decrement += d * g;
                max_rel_step = max_rel_step.max(d.abs() / (1.0 + b.abs()));
            }
            for (group, &ug) in groups.iter_mut().zip(&u) {
                let dot: f64 = group.cross.iter().zip(&d_beta).map(|(b, d)| b * d).sum();
                group.delta = (group.gradient - dot) / group.diagonal;
                decrement += group.delta * group.gradient;
                max_rel_step = max_rel_step.max(group.delta.abs() / (1.0 + ug.abs()));
            }
            if !(decrement.is_finite() && max_rel_step.is_finite()) {
                return Err(PricingError::NonConvergence(
                    "GLMM joint-mode Newton step is non-finite",
                ));
            }

            // Backtracking on the concave penalized log-likelihood.
            let mut t = 1.0;
            let mut accepted = false;
            for _ in 0..=GLMM_MAX_STEP_HALVINGS {
                for ((trial, &value), &delta) in trial_beta.iter_mut().zip(&beta).zip(&d_beta) {
                    *trial = value + t * delta;
                }
                for ((trial, &value), group) in trial_u.iter_mut().zip(&u).zip(&groups) {
                    *trial = value + t * group.delta;
                }
                if let Some(h_new) = self.penalized_ll(&trial_beta, &trial_u, inv_t2, &mut eta)
                    && h_new >= h - GLMM_ASCENT_SLACK * (1.0 + h.abs())
                {
                    h = h_new;
                    accepted = true;
                    break;
                }
                t *= 0.5;
            }
            if !accepted {
                // Restore `eta` at the current iterate and stop (reported as non-converged).
                self.eta(&beta, &u, &mut eta)?;
                break;
            }
            std::mem::swap(&mut beta, &mut trial_beta);
            std::mem::swap(&mut u, &mut trial_u);
            if 0.5 * decrement <= GLMM_NEWTON_DECREMENT_TOL && max_rel_step <= param_rtol {
                converged = true;
                break;
            }
        }

        // Laplace marginal log-likelihood at the joint mode:
        // Σ w (y η - μ - ln y!) - Σ u²/(2τ²) - ½ Σ_g ln(1 + τ² Σ_{i∈g} w μ).
        let sum_wmu = self.group_means(&eta)?;
        let log_det: f64 = sum_wmu.iter().map(|s| (tau2 * s).ln_1p()).sum();
        let laplace_ll = h - self.log_factorial_sum - 0.5 * log_det;
        if !laplace_ll.is_finite() {
            return Err(PricingError::NonConvergence(
                "GLMM Laplace log-likelihood is non-finite",
            ));
        }
        Ok(JointMode {
            beta,
            u,
            laplace_ll,
            converged,
        })
    }
}

fn standardize(value: f64, mean: f64, sd: f64) -> f64 {
    let diff = value - mean;
    if diff.is_finite() {
        diff / sd
    } else {
        value / sd - mean / sd
    }
}

/// Weighted column means and (population) standard deviations of row-major `n × p` `x`.
/// Columns with `sd < ZERO_SD_TOL` are constant (e.g. an explicit intercept column) and are
/// dropped by [`fit_regularized_glm`] and [`fit_random_intercept_glmm`], which already carry
/// their own unpenalized intercept.
fn weighted_column_moments(x: &[f64], p: usize, w: &[f64], total_w: f64) -> (Vec<f64>, Vec<f64>) {
    (0..p)
        .map(|j| {
            let column = x
                .iter()
                .skip(j)
                .step_by(p)
                .zip(w)
                .filter(|&(_, &wi)| wi > 0.0);
            // Work in units of the largest active magnitude. Squaring a raw dollar
            // amount can overflow even when the standard deviation is representable.
            let scale = column.clone().map(|(&xi, _)| xi.abs()).fold(0.0, f64::max);
            if scale == 0.0 {
                return (0.0, 0.0);
            }
            let mean = column
                .clone()
                .map(|(&xi, &wi)| wi * (xi / scale))
                .sum::<f64>()
                / total_w;
            let variance = column
                .map(|(&xi, &wi)| {
                    let d = xi / scale - mean;
                    (wi / total_w) * d * d
                })
                .sum::<f64>();
            (scale * mean, scale * variance.min(1.0).sqrt())
        })
        .unzip()
}

/// Fit a Laplace-approximated Poisson random-intercept GLMM
/// `η_{ij} = β_0 + x_{ij}^T β + o_{ij} + u_j`, `u_j ~ N(0, τ^2)`
/// for high-cardinality territories or class codes (`group_ids[i] ∈ 0..n_groups`).
///
/// **Method** (Bates, Mächler, Bolker & Walker 2015, *JSS* 67(1), `glmer(nAGQ = 0)`;
/// Klinker 2011). For each `τ²` the joint conditional mode `(β̂, û)` maximizes the
/// penalized log-likelihood `Σ w (y η - μ) - Σ_j u_j² / (2τ²)` by penalized Newton/IRLS on
/// `[β; u]` (ridge `1/τ²` on `u` only, intercept unpenalized), solved by a Schur complement
/// on the diagonal `u` block (`O(n p² + G p²)` per step). Solving jointly removes the
/// intercept/random-effect confounding of alternating updates; at the mode `Σ_j û_j = 0`.
/// Each Newton solve stops when the Newton decrement `½ Δθᵀ∇h ≤ 1e-10` and
/// `max |Δθ_k| / (1 + |θ_k|) ≤ 1e-8` (scale-free, not relative to `|ℓ|`).
///
/// `τ²` maximizes the profiled Laplace marginal log-likelihood
/// `ℓ_L(τ²) = Σ w (y η̂ - μ̂ - ln y!) - Σ û²/(2τ²) - ½ Σ_j ln(1 + τ² Σ_{i∈j} w μ̂)`:
/// a unit-step grid on `ln τ²` from `ln 1e-8` to `2`, expanded upward while the maximum is at
/// the top (hard bound `τ² ≤ 1e4`), then golden-section refinement to `|Δ ln τ²| ≤ 1e-6`.
/// An optimum at the upper bound sets `tau_squared_at_upper_bound` and `converged = false`
/// instead of being silently clamped.
///
/// * `options.max_iter` — maximum penalized-Newton iterations per joint-mode solve (`>= 1`).
/// * `options.tol` — relative parameter-step tolerance of each joint-mode solve (`> 0`);
///   the solve also requires the Newton decrement to fall below `1e-10`.
///
/// Constant columns of `x` (weighted standard deviation `< 1e-12`, e.g. an explicit
/// intercept column as carried by [`crate::classification::DesignMatrix`]) are dropped
/// exactly as in [`fit_regularized_glm`]: they are absorbed by the model intercept and their
/// entry in `fixed_effects` is reported as `0.0` (so `fixed_effects.len() == p` always).
/// The Newton solve uses centered, standardized columns and returns coefficients
/// on the original scale. The remaining columns together with the intercept must have full column rank
/// (otherwise [`PricingError::SingularMatrix`]).
#[allow(clippy::too_many_arguments)]
pub fn fit_random_intercept_glmm(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    group_ids: &[usize],
    n_groups: usize,
    weights: Option<&[f64]>,
    offsets: Option<&[f64]>,
    options: &crate::error::SolverOptions,
) -> Result<RandomInterceptGlmmResult, PricingError> {
    if n == 0 || p == 0 || n_groups == 0 {
        return Err(PricingError::EmptyInput(
            "n, p, and n_groups must all be >= 1",
        ));
    }
    if options.max_iter == 0 {
        return Err(PricingError::InvalidParameter("max_iter must be >= 1"));
    }
    if !options.tol.is_finite() || !(options.tol > 0.0) {
        return Err(PricingError::InvalidParameter(
            "tolerance must be finite and positive",
        ));
    }
    if n.checked_mul(p) != Some(x.len()) || y.len() != n || group_ids.len() != n {
        return Err(PricingError::DimensionMismatch(
            "x, y, and group_ids dimensions must match",
        ));
    }
    validate_zero_modified_inputs(x, n, p, y, weights, offsets)?;
    for &xi in x {
        require_finite(xi, "design matrix entries must be finite")?;
    }
    for &g in group_ids {
        if g >= n_groups {
            return Err(PricingError::OutOfBounds("group_id >= n_groups"));
        }
    }
    let w_vec: Vec<f64> = match weights {
        Some(w) => w.to_vec(),
        None => vec![1.0; n],
    };
    let o_vec: Vec<f64> = match offsets {
        Some(o) => o.to_vec(),
        None => vec![0.0; n],
    };
    let log_factorial_sum = y
        .iter()
        .zip(&w_vec)
        .filter(|&(_, &wi)| wi > 0.0)
        .map(|(&yi, &wi)| wi * ln_gamma(yi + 1.0))
        .sum();

    // Start: ordinary Poisson GLM (u = 0).
    let fixed_opts = RegularizedGlmOptions {
        family: RegularizedGlmFamily::Poisson,
        ..RegularizedGlmOptions::default()
    };
    let glm = fit_regularized_glm(x, n, p, y, Some(&w_vec), Some(&o_vec), fixed_opts)?;

    // Apply the same column selection rule as the starting Poisson fit.
    let total_w: f64 = w_vec.iter().sum();
    let (means, col_sds) = weighted_column_moments(x, p, &w_vec, total_w);
    let p_kept = col_sds.iter().filter(|&&sd| sd >= ZERO_SD_TOL).count();
    // The Schur complement needs q × q and n_groups × q workspaces.
    // The group count is supplied independently of the input slice lengths.
    let q = p_kept + 1;
    if q > n {
        return Err(PricingError::SingularMatrix(
            "too few rows for the GLMM fixed effects",
        ));
    }
    if n.max(n_groups)
        .checked_mul(q)
        .and_then(|len| std::alloc::Layout::array::<f64>(len).ok())
        .is_none()
        || std::alloc::Layout::array::<GroupStep<'_>>(n_groups).is_err()
    {
        return Err(PricingError::OutOfBounds(
            "GLMM workspace dimensions overflow",
        ));
    }
    // Center and scale before forming the Newton matrix. Include the intercept
    // here so a model with no remaining slopes still has row width one.
    let mut design = Vec::with_capacity(n * q);
    for (row, &w) in x.chunks_exact(p).zip(&w_vec) {
        design.push(1.0);
        for ((&value, &mean), &sd) in row.iter().zip(&means).zip(&col_sds) {
            if sd >= ZERO_SD_TOL {
                design.push(if w == 0.0 {
                    0.0
                } else {
                    standardize(value, mean, sd)
                });
            }
        }
    }
    let data = GlmmData {
        x: design,
        q,
        y,
        w: w_vec,
        o: o_vec,
        group_ids,
        n_groups,
        log_factorial_sum,
    };
    let mut beta_start = Vec::with_capacity(q);
    let intercept = glm
        .coefficients
        .iter()
        .zip(&means)
        .fold(glm.intercept, |v, (b, m)| v + b * m);
    beta_start.push(intercept);
    beta_start.extend(
        glm.coefficients
            .iter()
            .zip(&col_sds)
            .filter_map(|(&b, &sd)| (sd >= ZERO_SD_TOL).then_some(b * sd)),
    );
    let start = JointMode {
        beta: beta_start,
        u: vec![0.0; n_groups],
        laplace_ll: f64::NEG_INFINITY,
        converged: true,
    };

    let mut evaluations = 0usize;
    let mut all_converged = true;
    let mut eval = |s: f64, from: &JointMode| -> Result<JointMode, PricingError> {
        evaluations += 1;
        let m = data.joint_mode(s.exp(), from, options.max_iter, options.tol)?;
        all_converged &= m.converged;
        Ok(m)
    };

    // 1. Unit-step grid on ln τ², warm-started upward; expand while the maximum is at the top.
    let ln_min = GLMM_TAU2_FLOOR.ln();
    let ln_max = GLMM_TAU2_MAX.ln();
    let mut grid: Vec<(f64, JointMode)> = Vec::new();
    let mut s = ln_min;
    let mut prev = start;
    loop {
        let m = eval(s, &prev)?;
        grid.push((s, m.clone()));
        prev = m;
        if s >= ln_max {
            break;
        }
        let best_is_last = grid
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.1.laplace_ll.total_cmp(&b.1.1.laplace_ll))
            .is_some_and(|(k, _)| k + 1 == grid.len());
        if s >= GLMM_LN_TAU2_GRID_HI && !best_is_last {
            break;
        }
        s = (s + GLMM_LN_TAU2_GRID_STEP).min(ln_max);
    }
    let (k_best, (grid_s, grid_mode)) = grid
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.laplace_ll.total_cmp(&b.1.1.laplace_ll))
        .ok_or(PricingError::NonConvergence("GLMM tau^2 grid is empty"))?;
    let at_lower = k_best == 0;
    let at_upper = k_best + 1 == grid.len() && *grid_s >= ln_max;

    // 2. Golden-section refinement on the bracketing grid cells.
    let mut search_converged = true;
    let (mut best_s, mut best) = (*grid_s, grid_mode.clone());
    if !at_lower && !at_upper {
        let warm = grid_mode;
        let bracket = grid.windows(3).nth(k_best - 1);
        let Some([(left, _), _, (right, _)]) = bracket else {
            return Err(PricingError::NonConvergence(
                "GLMM variance search has no bracket",
            ));
        };
        let mut a = *left;
        let mut b = *right;
        let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut c = b - gr * (b - a);
        let mut d = a + gr * (b - a);
        let mut mc = eval(c, warm)?;
        let mut md = eval(d, warm)?;
        search_converged = false;
        for _ in 0..GLMM_TAU_GOLDEN_MAX_ITERS {
            if b - a <= GLMM_LN_TAU2_TOL {
                search_converged = true;
                break;
            }
            if mc.laplace_ll < md.laplace_ll {
                a = c;
                c = d;
                mc = md;
                d = a + gr * (b - a);
                md = eval(d, warm)?;
            } else {
                b = d;
                d = c;
                md = mc;
                c = b - gr * (b - a);
                mc = eval(c, warm)?;
            }
        }
        let (s_c, m_c) = if mc.laplace_ll >= md.laplace_ll {
            (c, mc)
        } else {
            (d, md)
        };
        if m_c.laplace_ll >= best.laplace_ll {
            best_s = s_c;
            best = m_c;
        }
    }
    let tau_sq = best_s.exp();

    let inv_t2 = 1.0 / tau_sq;
    let mut eta = vec![0.0; n];
    data.eta(&best.beta, &best.u, &mut eta)?;
    let sum_mu = data.group_means(&eta)?;
    let group_credibilities: Vec<f64> = sum_mu.iter().map(|s| s / (s + inv_t2)).collect();
    let converged = all_converged && search_converged && !at_upper;

    let (&constant, slopes) = best
        .beta
        .split_first()
        .ok_or(PricingError::DimensionMismatch("missing GLMM intercept"))?;
    let mut slopes = slopes.iter();
    let mut intercept = constant;
    let mut fixed_effects = vec![0.0; p];
    for ((effect, &mean), &sd) in fixed_effects.iter_mut().zip(&means).zip(&col_sds) {
        if sd >= ZERO_SD_TOL {
            *effect = slopes
                .next()
                .ok_or(PricingError::DimensionMismatch("missing GLMM slope"))?
                / sd;
            intercept -= mean * *effect;
        }
    }
    if !intercept.is_finite() || fixed_effects.iter().any(|b| !b.is_finite()) {
        return Err(PricingError::OutOfBounds(
            "GLMM coefficients outside floating-point range",
        ));
    }

    Ok(RandomInterceptGlmmResult {
        intercept,
        fixed_effects,
        tau_squared: tau_sq,
        random_intercepts: best.u,
        group_credibilities,
        laplace_log_likelihood: best.laplace_ll,
        iterations: evaluations,
        tau_squared_at_lower_bound: at_lower,
        tau_squared_at_upper_bound: at_upper,
        converged,
    })
}
