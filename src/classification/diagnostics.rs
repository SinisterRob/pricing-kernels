//! Actuarial classification model diagnostics: exposure-weighted Gini index and Lorenz curve
//! (Frees, Meyers & Cummings 2011), double-lift charts, AIC/BIC, and Variance Inflation Factors.
//!
//! References:
//! - E. W. Frees, G. Meyers & A. D. Cummings (2011), *"Summarizing Insurance Scores Using a
//!   Gini Index"*, *Journal of the American Statistical Association*, Vol. 106(495), pp. 1085–1098.
//! - M. Goldburd, A. Khare & D. Tevet, *Generalized Linear Models for Insurance Rating*,
//!   CAS Monograph No. 5, Ch. 6–7.

use super::irls_glm::GlmFamily;
use super::tweedie::{TweedieSeries, maximize_over_dispersion, tweedie_log_likelihood};
use crate::error::PricingError;
use crate::linalg::cholesky_invert;
use crate::special::ln_gamma;
use serde::{Deserialize, Serialize};

/// Point on an exposure-weighted Lorenz curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LorenzCurvePoint {
    /// Cumulative share of earned exposure in `[0, 1]`.
    pub cumulative_exposure: f64,
    /// Cumulative share of observed loss in `[0, 1]`.
    pub cumulative_loss: f64,
}

/// Exposure-weighted Gini index and Lorenz curve output (Frees, Meyers & Cummings 2011).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GiniResult {
    /// Normalized Gini index `G = 1 - 2 * Area(Lorenz)` in `[-1, 1]`.
    /// Higher values indicate stronger risk-ordering lift (`0.0` = flat/random pricing).
    pub gini_index: f64,
    /// Lorenz curve points starting at `(0, 0)` and ending at `(1, 1)`.
    pub lorenz_curve: Vec<LorenzCurvePoint>,
}

/// Compute the exposure-weighted Lorenz curve and normalized Gini index for a rating plan.
///
/// Policies are ordered ascending by `predicted_pure_premium`, with tied predictions grouped
/// symmetrically so the Gini index is strictly permutation-invariant.
pub fn weighted_gini_index(
    exposures: &[f64],
    actual_losses: &[f64],
    predicted_pure_premium: &[f64],
) -> Result<GiniResult, PricingError> {
    let n = exposures.len();
    if n == 0 {
        return Err(PricingError::EmptyInput(
            "exposures must not be empty for Gini calculation",
        ));
    }
    if actual_losses.len() != n || predicted_pure_premium.len() != n {
        return Err(PricingError::DimensionMismatch(
            "exposures, actual_losses, and predicted_pure_premium must have equal length",
        ));
    }

    let mut rows = Vec::with_capacity(n);
    for ((&exposure, &loss), &premium) in exposures
        .iter()
        .zip(actual_losses)
        .zip(predicted_pure_premium)
    {
        if !exposure.is_finite() || !loss.is_finite() || !premium.is_finite() {
            return Err(PricingError::InvalidParameter("Gini inputs must be finite"));
        }
        if exposure <= 0.0 || loss < 0.0 {
            return Err(PricingError::InvalidParameter(
                "exposures must be > 0 and actual_losses must be >= 0",
            ));
        }
        rows.push((premium, exposure, loss));
    }
    // Sum in a reproducible order, including within ties. Using the same order for
    // totals and cumulative amounts also keeps the final Lorenz point at (1, 1).
    rows.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
    });
    let total_exp: f64 = rows.iter().map(|&(_, exposure, _)| exposure).sum();
    let total_loss: f64 = rows.iter().map(|&(_, _, loss)| loss).sum();
    if !total_exp.is_finite() || !(total_exp > 0.0) {
        return Err(PricingError::OutOfBounds(
            "total exposures overflowed or is non-positive",
        ));
    }
    if !total_loss.is_finite() || !(total_loss > 0.0) {
        return Err(PricingError::NonPositiveValue(
            "total actual_losses must be finite and positive for Lorenz/Gini calculation",
        ));
    }

    let mut curve = Vec::with_capacity(n + 1);
    curve.push(LorenzCurvePoint {
        cumulative_exposure: 0.0,
        cumulative_loss: 0.0,
    });

    let mut cum_exp = 0.0;
    let mut cum_loss = 0.0;
    let mut area = 0.0;
    let mut prev_x = 0.0;
    let mut prev_y = 0.0;

    // An absolute tolerance would change the ranking with currency units.
    for tied in rows.chunk_by(|a, b| a.0 == b.0) {
        for &(_, exposure, loss) in tied {
            cum_exp += exposure;
            cum_loss += loss;
        }
        let x = cum_exp / total_exp;
        let y = cum_loss / total_loss;
        area += 0.5 * (x - prev_x) * (y + prev_y);
        curve.push(LorenzCurvePoint {
            cumulative_exposure: x,
            cumulative_loss: y,
        });
        prev_x = x;
        prev_y = y;
    }

    Ok(GiniResult {
        gini_index: 1.0 - 2.0 * area,
        lorenz_curve: curve,
    })
}

/// Single quantile bucket of a double-lift chart comparing candidate vs. incumbent rating plans.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DoubleLiftBucket {
    /// Zero-based quantile bucket index (`0..n_buckets`).
    pub bucket: usize,
    /// Total earned exposure in this bucket.
    pub exposure: f64,
    /// Observed actual pure premium (`sum actual_loss / sum exposure`).
    pub actual_pure_premium: f64,
    /// Incumbent model (Model A) predicted pure premium.
    pub model_a_pure_premium: f64,
    /// Candidate model (Model B) predicted pure premium.
    pub model_b_pure_premium: f64,
    /// Exposure-weighted average sort ratio (`Model B / Model A`).
    pub mean_ratio_b_to_a: f64,
}

/// Construct an exposure-weighted double-lift chart comparing incumbent (`pred_a`) against
/// candidate (`pred_b`) pure-premium predictions across `n_buckets` quantiles sorted by `pred_b / pred_a`
/// (CAS Monograph No. 5, Ch. 7).
///
/// Buckets are filled greedily to roughly equal exposure, but each bucket always receives at
/// least one observation, so exactly `n_buckets` non-empty buckets are returned. Requesting
/// more buckets than observations is an error ([`PricingError::InvalidParameter`]) rather
/// than silently returning fewer buckets.
/// Equal ratios retain input order. An unrepresentable ratio or bucket mean, including a
/// positive mean rounded to zero by underflow, returns [`PricingError::OutOfBounds`].
pub fn double_lift_chart(
    exposures: &[f64],
    actual_losses: &[f64],
    pred_a: &[f64],
    pred_b: &[f64],
    n_buckets: usize,
) -> Result<Vec<DoubleLiftBucket>, PricingError> {
    let n = exposures.len();
    if n == 0 || n_buckets == 0 {
        return Err(PricingError::EmptyInput(
            "exposures and n_buckets must be non-zero",
        ));
    }
    if actual_losses.len() != n || pred_a.len() != n || pred_b.len() != n {
        return Err(PricingError::DimensionMismatch(
            "exposures, actual_losses, pred_a, and pred_b must have equal length",
        ));
    }
    if n_buckets > n {
        return Err(PricingError::InvalidParameter(
            "n_buckets must not exceed the number of observations",
        ));
    }

    let mut total_exp = 0.0;
    let mut rows = Vec::with_capacity(n);
    for (((&exposure, &loss), &a), &b) in
        exposures.iter().zip(actual_losses).zip(pred_a).zip(pred_b)
    {
        if !exposure.is_finite()
            || !loss.is_finite()
            || !a.is_finite()
            || !b.is_finite()
            || exposure <= 0.0
            || a <= 0.0
            || b <= 0.0
            || loss < 0.0
        {
            return Err(PricingError::InvalidParameter(
                "exposures and predictions must be finite and positive, actual_losses >= 0",
            ));
        }
        total_exp += exposure;
        let ratio = b / a;
        if !total_exp.is_finite() || !ratio.is_finite() || ratio == 0.0 {
            return Err(PricingError::OutOfBounds(
                "double-lift exposure or ratio outside floating-point range",
            ));
        }
        rows.push((ratio, exposure, loss, a, b));
    }

    // A tie may span buckets, so preserve input order for equal ratios.
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut remaining = rows.as_slice();
    let mut buckets = Vec::with_capacity(n_buckets);
    let bucket_target = total_exp / (n_buckets as f64);

    for b in 0..n_buckets {
        let mut b_exp = 0.0;
        let mut b_actual = 0.0;
        let mut b_a = 0.0;
        let mut b_b = 0.0;
        let mut b_ratio_sum = 0.0;

        // Reserve one row per later bucket. The last bucket takes the entire tail.
        let reserve = n_buckets - b - 1;
        while let Some((&(ratio, exposure, loss, model_a, model_b), rest)) = remaining.split_first()
        {
            if rest.len() < reserve
                || (reserve > 0 && b_exp > 0.0 && b_exp + 0.5 * exposure > bucket_target)
            {
                break;
            }
            b_exp += exposure;
            b_actual += loss;
            b_a += exposure * model_a;
            b_b += exposure * model_b;
            b_ratio_sum += exposure * ratio;
            remaining = rest;
        }

        // `b_exp > 0`: every bucket takes at least one positive-exposure observation.
        let bucket = DoubleLiftBucket {
            bucket: b,
            exposure: b_exp,
            actual_pure_premium: b_actual / b_exp,
            model_a_pure_premium: b_a / b_exp,
            model_b_pure_premium: b_b / b_exp,
            mean_ratio_b_to_a: b_ratio_sum / b_exp,
        };
        if ![
            bucket.actual_pure_premium,
            bucket.model_a_pure_premium,
            bucket.model_b_pure_premium,
            bucket.mean_ratio_b_to_a,
        ]
        .iter()
        .all(|x| x.is_finite())
            || bucket.model_a_pure_premium == 0.0
            || bucket.model_b_pure_premium == 0.0
            || bucket.mean_ratio_b_to_a == 0.0
            || (b_actual > 0.0 && bucket.actual_pure_premium == 0.0)
        {
            return Err(PricingError::OutOfBounds(
                "double-lift bucket outside floating-point range",
            ));
        }
        buckets.push(bucket);
    }

    Ok(buckets)
}

/// Goodness-of-fit information criteria for a fitted GLM.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InformationCriteria {
    /// Scaled deviance `D / phi` using the caller-supplied `dispersion`.
    pub scaled_deviance: f64,
    /// Pearson chi-squared statistic `sum w_i (y_i - mu_i)^2 / V(mu_i)`.
    pub pearson_chi2: f64,
    /// Full log-likelihood `ℓ(μ̂, φ̂)` (including normalizing constants), evaluated at the
    /// maximum-likelihood dispersion `φ̂` for free-dispersion families.
    pub log_likelihood: f64,
    /// Dispersion used in `log_likelihood`: the profile ML estimate `φ̂` for `Gamma`,
    /// `InverseGaussian`, and `Tweedie`; `1.0` for `Poisson`, `NegativeBinomial`, `Binomial`.
    pub ml_dispersion: f64,
    /// Akaike Information Criterion `-2ℓ + 2k` (`k` counts `φ` when it is estimated).
    pub aic: f64,
    /// Bayesian Information Criterion `-2ℓ + ln(n_active) k`.
    pub bic: f64,
}

/// Per-observation log-likelihood for fixed-dispersion families with prior weight `w`
/// treated as a frequency (Poisson, Negative Binomial) or trial count (Binomial, `y` a proportion).
fn fixed_dispersion_log_lik(family: GlmFamily, yi: f64, mui: f64, wi: f64) -> f64 {
    match family {
        GlmFamily::Poisson => wi * (yi * mui.ln() - mui - ln_gamma(yi + 1.0)),
        GlmFamily::NegativeBinomial { alpha } => {
            let r = 1.0 / alpha;
            wi * (ln_gamma(yi + r) - ln_gamma(r) - ln_gamma(yi + 1.0)
                + yi * (alpha * mui / (1.0 + alpha * mui)).ln()
                - r * (alpha * mui).ln_1p())
        }
        GlmFamily::Binomial => {
            let successes = wi * yi;
            let failures = wi * (1.0 - yi);
            let ln_choose =
                ln_gamma(wi + 1.0) - ln_gamma(successes + 1.0) - ln_gamma(failures + 1.0);
            let t1 = if successes > 0.0 {
                successes * mui.ln()
            } else {
                0.0
            };
            let t2 = if failures > 0.0 {
                failures * (-mui).ln_1p()
            } else {
                0.0
            };
            ln_choose + t1 + t2
        }
        // Free-dispersion families are handled by `free_dispersion_log_lik`.
        GlmFamily::QuasiPoisson
        | GlmFamily::Gamma
        | GlmFamily::Tweedie { .. }
        | GlmFamily::InverseGaussian => f64::NAN,
    }
}

/// Gamma or Inverse Gaussian log-likelihood at dispersion `phi` (row dispersion `phi / w_i`).
fn severity_log_lik(family: GlmFamily, y: &[f64], mu: &[f64], w: &[f64], phi: f64) -> f64 {
    let mut ll = 0.0;
    for ((&yi, &mui), &wi) in y.iter().zip(mu).zip(w) {
        if wi <= 0.0 {
            continue;
        }
        let phi_i = phi / wi;
        ll += if family == GlmFamily::Gamma {
            let shape = 1.0 / phi_i;
            let r = yi / mui;
            shape * (shape * r).ln() - shape * r - yi.ln() - ln_gamma(shape)
        } else {
            // Inverse Gaussian.
            let ratio = (yi - mui) / mui;
            -0.5 * (std::f64::consts::TAU.ln()
                + phi_i.ln()
                + 3.0 * yi.ln()
                + ratio * ratio / (phi_i * yi))
        };
    }
    ll
}

/// Compute likelihood-based `AIC = -2ℓ + 2k`, `BIC = -2ℓ + ln(n) k`, scaled deviance, and
/// Pearson `chi^2` for a fitted GLM.
///
/// The log-likelihood is the full density (normalizing constants included, matching R's
/// `logLik.glm`/`AIC`):
/// - `Poisson`, `NegativeBinomial` (fixed `alpha`): prior weights act as frequency weights.
/// - `Binomial`: `y` is a proportion and `w` the number of trials.
/// - `Gamma`, `InverseGaussian`, `Tweedie` (Dunn & Smyth 2005 series density): row dispersion
///   `φ / w_i`, with `φ` set to its profile maximum-likelihood estimate given `mu`
///   (closed form `Σ w d / n` for Inverse Gaussian; golden-section on `ln φ` otherwise).
///   `k = n_features + 1` for these families.
///
/// The supplied `dispersion` only scales `scaled_deviance`. `QuasiPoisson` has no likelihood
/// and is rejected.
pub fn glm_information_criteria(
    family: GlmFamily,
    y: &[f64],
    mu: &[f64],
    weights: &[f64],
    dispersion: f64,
    n_features: usize,
) -> Result<InformationCriteria, PricingError> {
    family.validate()?;
    if matches!(family, GlmFamily::QuasiPoisson) {
        return Err(PricingError::InvalidParameter(
            "QuasiPoisson is a quasi-likelihood: AIC/BIC are undefined",
        ));
    }
    let n = y.len();
    if n == 0 || mu.len() != n || weights.len() != n {
        return Err(PricingError::DimensionMismatch(
            "y, mu, and weights must have matching non-empty length",
        ));
    }
    if !dispersion.is_finite() || !(dispersion > 0.0) {
        return Err(PricingError::NonPositiveValue(
            "dispersion must be finite and positive",
        ));
    }

    let mut deviance = 0.0;
    let mut pearson_chi2 = 0.0;
    let mut n_active = 0usize;
    let mut fixed_ll = 0.0;

    for ((&yi, &mui), &wi) in y.iter().zip(mu).zip(weights) {
        if !yi.is_finite() || !mui.is_finite() || !wi.is_finite() || wi < 0.0 {
            return Err(PricingError::InvalidParameter(
                "y, mu, and weights must be finite with weights >= 0",
            ));
        }
        if wi <= 0.0 {
            continue;
        }
        match family {
            GlmFamily::Binomial => {
                if !((0.0..=1.0).contains(&yi) && mui > 0.0 && mui < 1.0) {
                    return Err(PricingError::InvalidParameter(
                        "Binomial information criteria require y in [0, 1] and mu in (0, 1)",
                    ));
                }
            }
            GlmFamily::Gamma | GlmFamily::InverseGaussian => {
                if !(yi > 0.0) || !(mui > 0.0) {
                    return Err(PricingError::NonPositiveValue(
                        "Gamma/InverseGaussian information criteria require y > 0 and mu > 0",
                    ));
                }
            }
            _ => {
                if !(yi >= 0.0) || !(mui > 0.0) {
                    return Err(PricingError::InvalidParameter(
                        "count/Tweedie information criteria require y >= 0 and mu > 0",
                    ));
                }
            }
        }
        n_active += 1;
        deviance += wi * family.unit_deviance(yi, mui);
        let residual = family.pearson_residual(yi, mui);
        pearson_chi2 += wi * residual * residual;
        if !family.has_free_dispersion() {
            fixed_ll += fixed_dispersion_log_lik(family, yi, mui, wi);
        }
    }
    if n_active == 0 {
        return Err(PricingError::EmptyInput(
            "at least one positively weighted observation is required",
        ));
    }
    let n_eff = n_active as f64;

    let (log_likelihood, ml_dispersion) = match family {
        GlmFamily::InverseGaussian => {
            let phi = deviance / n_eff;
            if !(phi > 0.0) {
                return Err(PricingError::NonPositiveValue(
                    "Inverse Gaussian ML dispersion is zero (perfect fit)",
                ));
            }
            (severity_log_lik(family, y, mu, weights, phi), phi)
        }
        GlmFamily::Gamma => {
            let phi0 = deviance / n_eff;
            if !(phi0 > 0.0) {
                return Err(PricingError::NonPositiveValue(
                    "Gamma ML dispersion is zero (perfect fit)",
                ));
            }
            let (phi, ll) = maximize_over_dispersion(phi0, |phi| {
                Ok(severity_log_lik(family, y, mu, weights, phi))
            })?;
            (ll, phi)
        }
        GlmFamily::Tweedie { power } => {
            let phi0 = deviance / n_eff;
            if !(phi0 > 0.0) {
                return Err(PricingError::NonPositiveValue(
                    "Tweedie ML dispersion is zero (perfect fit)",
                ));
            }
            let mut series = TweedieSeries::new(power)?;
            let (phi, ll) = maximize_over_dispersion(phi0, |phi| {
                tweedie_log_likelihood(&mut series, y, mu, weights, phi)
            })?;
            (ll, phi)
        }
        _ => (fixed_ll, 1.0),
    };
    if !log_likelihood.is_finite() {
        return Err(PricingError::NonConvergence(
            "GLM log-likelihood is not finite",
        ));
    }

    let scaled_deviance = deviance / dispersion;
    let extra_disp_param = if family.has_free_dispersion() {
        1.0
    } else {
        0.0
    };
    let k = (n_features as f64) + extra_disp_param;
    let aic = -2.0 * log_likelihood + 2.0 * k;
    let bic = -2.0 * log_likelihood + n_eff.ln() * k;

    if ![aic, bic, pearson_chi2, scaled_deviance]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(PricingError::OutOfBounds(
            "GLM diagnostics exceed floating-point range",
        ));
    }
    Ok(InformationCriteria {
        scaled_deviance,
        pearson_chi2,
        log_likelihood,
        ml_dispersion,
        aic,
        bic,
    })
}

#[derive(Clone, Copy, Default)]
struct VifColumn {
    scale: f64,
    mean: f64,
    norm: f64,
}

/// Compute Variance Inflation Factors (VIF) for non-constant predictor columns of a
/// row-major design matrix (`n_samples × n_features`, excluding any intercept column).
///
/// Pass only the predictor columns (without the constant intercept column); returns
/// `VIF_j = (R^-1)_{jj} >= 1.0` for each column `j = 0..n_features`.
pub fn variance_inflation_factors(
    predictors: &[f64],
    n_samples: usize,
    n_features: usize,
) -> Result<Vec<f64>, PricingError> {
    if n_samples < 2 || n_features == 0 {
        return Err(PricingError::EmptyInput(
            "at least 2 samples and 1 predictor column are required for VIF",
        ));
    }
    if n_samples.checked_mul(n_features) != Some(predictors.len()) {
        return Err(PricingError::DimensionMismatch(
            "predictors length != n_samples * n_features",
        ));
    }
    if predictors.iter().any(|v| !v.is_finite()) {
        return Err(PricingError::InvalidParameter(
            "predictors contain non-finite value",
        ));
    }

    // Centered columns span at most n_samples - 1 dimensions. Reject
    // impossible ranks before allocating the square correlation matrix.
    if n_features >= n_samples {
        return Err(PricingError::SingularMatrix(
            "VIF requires fewer predictors than samples",
        ));
    }
    // Scale before summation. A finite column can overflow its raw mean or norm.
    // Keep the entire calculation in scaled units, including small subnormals.
    let rows = predictors.chunks_exact(n_features);
    let mut columns = vec![VifColumn::default(); n_features];
    for row in rows.clone() {
        for (column, &value) in columns.iter_mut().zip(row) {
            column.scale = column.scale.max(value.abs());
        }
    }
    if columns.iter().any(|col| col.scale == 0.0) {
        return Err(PricingError::SingularMatrix("constant zero column in VIF"));
    }
    for row in rows.clone() {
        for (column, &value) in columns.iter_mut().zip(row) {
            column.mean += value / column.scale;
        }
    }
    for column in &mut columns {
        column.mean /= n_samples as f64;
    }
    for row in rows.clone() {
        for (column, &value) in columns.iter_mut().zip(row) {
            let centered = value / column.scale - column.mean;
            column.norm += centered * centered;
        }
    }
    for column in &mut columns {
        column.norm = column.norm.sqrt();
        if column.norm <= 1e-14 * column.mean.abs() {
            return Err(PricingError::SingularMatrix(
                "constant predictor column encountered in VIF (exclude intercept column)",
            ));
        }
    }
    if n_features == 1 {
        return Ok(vec![1.0]);
    }

    let mut corr = vec![0.0; n_features * n_features];
    let mut z = vec![0.0; n_features];
    for row in rows {
        for ((value, &x), col) in z.iter_mut().zip(row).zip(&columns) {
            *value = (x / col.scale - col.mean) / col.norm;
        }
        for (target, &a) in corr.chunks_exact_mut(n_features).zip(&z) {
            for (entry, &b) in target.iter_mut().zip(&z) {
                *entry += a * b;
            }
        }
    }
    for d in corr.iter_mut().step_by(n_features + 1) {
        *d = 1.0;
    }
    let inv_corr = cholesky_invert(&corr, n_features)?;
    Ok(inv_corr
        .iter()
        .step_by(n_features + 1)
        .map(|v| v.max(1.0))
        .collect())
}
