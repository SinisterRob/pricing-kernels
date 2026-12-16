//! Bailey (1963) balance-principle and Bailey–Simon (1960) chi-squared minimum bias
//! classification ratemaking solvers.

use crate::error::{PricingError, SolverOptions};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct RatingTableRepr {
    n_rows: usize,
    n_cols: usize,
    exposures: Vec<f64>,
    losses: Vec<f64>,
}

/// Validated two-dimensional classification rating table (`n_rows × n_cols`) of
/// exposures and observed average loss costs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RatingTableRepr")]
pub struct RatingTable {
    n_rows: usize,
    n_cols: usize,
    exposures: Vec<f64>,
    losses: Vec<f64>,
}

impl TryFrom<RatingTableRepr> for RatingTable {
    type Error = PricingError;

    fn try_from(repr: RatingTableRepr) -> Result<Self, Self::Error> {
        Self::try_new(repr.n_rows, repr.n_cols, repr.exposures, repr.losses)
    }
}

impl RatingTable {
    /// Construct and validate a row-major `n_rows × n_cols` rating table.
    pub fn try_new(
        n_rows: usize,
        n_cols: usize,
        exposures: Vec<f64>,
        losses: Vec<f64>,
    ) -> Result<Self, PricingError> {
        validate_grid(n_rows, n_cols, &exposures, &losses, 1, 1e-6)?;
        Ok(Self {
            n_rows,
            n_cols,
            exposures,
            losses,
        })
    }

    /// Number of dimension-1 levels (rows).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Number of dimension-2 levels (columns).
    #[inline]
    pub const fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Flat row-major exposure slice.
    #[inline]
    pub fn exposures(&self) -> &[f64] {
        &self.exposures
    }

    /// Flat row-major average loss-cost slice.
    #[inline]
    pub fn losses(&self) -> &[f64] {
        &self.losses
    }

    /// Fit Bailey (1963) multiplicative balance-principle relativities.
    pub fn bailey_simon_multiplicative(
        &self,
        options: &SolverOptions,
    ) -> Result<MinimumBiasResult, PricingError> {
        bailey_simon_multiplicative(
            self.n_rows,
            self.n_cols,
            &self.exposures,
            &self.losses,
            options,
        )
    }

    /// Fit Bailey & Simon (1960) chi-squared minimum bias relativities.
    pub fn bailey_simon_chi_squared(
        &self,
        options: &SolverOptions,
    ) -> Result<MinimumBiasResult, PricingError> {
        bailey_simon_chi_squared(
            self.n_rows,
            self.n_cols,
            &self.exposures,
            &self.losses,
            options,
        )
    }
}

/// Multiplicative Minimum Bias Model result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimumBiasResult {
    /// Fitted relativities for dimension 1 (e.g., driver class or territory),
    /// normalized so the reference level (first positive row) equals `1.0`.
    pub relativities_dim1: Vec<f64>,
    /// Fitted relativities for dimension 2 (e.g., merit rating or vehicle group),
    /// normalized so the reference level (first positive column) equals `1.0`.
    pub relativities_dim2: Vec<f64>,
    /// Base loss cost (scale factor) at the reference cell `(ref_row, ref_col)`.
    pub base_rate: f64,
    /// Number of iterations until convergence.
    pub iterations: usize,
    /// Final maximum change across normalized relativities and relative `base_rate` between the last two iterations.
    pub max_diff: f64,
    /// Weighted Chi-squared goodness-of-fit diagnostic: `sum_ij P_ij * (A_ij - fitted_ij)^2 / fitted_ij`.
    pub chi_squared: f64,
}

fn validate_grid(
    n_rows: usize,
    n_cols: usize,
    exposures: &[f64],
    losses: &[f64],
    max_iter: usize,
    tol: f64,
) -> Result<(f64, f64), PricingError> {
    if n_rows == 0 || n_cols == 0 {
        return Err(PricingError::EmptyInput(
            "rows and columns must be non-zero",
        ));
    }
    if max_iter == 0 {
        return Err(PricingError::InvalidParameter("max_iter must be > 0"));
    }
    if !tol.is_finite() || !(tol > 0.0) {
        return Err(PricingError::InvalidParameter(
            "tolerance must be finite and positive",
        ));
    }
    let Some(total_cells) = n_rows.checked_mul(n_cols) else {
        return Err(PricingError::DimensionMismatch(
            "n_rows * n_cols overflowed usize",
        ));
    };
    if exposures.len() != total_cells || losses.len() != total_cells {
        return Err(PricingError::DimensionMismatch(
            "slice length does not match n_rows * n_cols",
        ));
    }
    let mut max_weight = 0.0_f64;
    let mut max_loss = 0.0_f64;
    for (&p, &a) in exposures.iter().zip(losses.iter()) {
        if !p.is_finite() || !a.is_finite() || p < 0.0 || a < 0.0 {
            return Err(PricingError::InvalidParameter(
                "exposures and losses must be finite and non-negative",
            ));
        }
        max_weight = max_weight.max(p);
        if a > max_loss && p > 0.0 {
            max_loss = a;
        }
    }
    if max_loss == 0.0 {
        return Err(PricingError::NonPositiveValue(
            "total weighted loss must be positive",
        ));
    }
    Ok((max_weight, max_loss))
}

fn compute_chi_squared(
    exposures: &[f64],
    losses: &[f64],
    base_rate: f64,
    r: &[f64],
    c: &[f64],
) -> Result<f64, PricingError> {
    let rows = exposures
        .chunks_exact(c.len())
        .zip(losses.chunks_exact(c.len()));
    let mut chi_sq = 0.0;
    for ((weights, costs), &row) in rows.zip(r) {
        for ((&p, &a), &column) in weights.iter().zip(costs).zip(c) {
            if p == 0.0 {
                continue;
            }
            let fitted = base_rate * row * column;
            if fitted == 0.0 && a == 0.0 {
                continue;
            }
            let diff = a - fitted;
            let term = p * (diff / fitted) * diff;
            chi_sq += if term.is_finite() && (term != 0.0 || diff == 0.0) {
                term
            } else {
                // Reorder extreme products when the ratio or weighted ratio overflows.
                let residual = (a - fitted) / fitted.sqrt();
                p * residual * residual
            };
        }
    }
    if !chi_sq.is_finite() {
        return Err(PricingError::OutOfBounds(
            "minimum bias chi-squared is not finite",
        ));
    }
    Ok(chi_sq)
}

/// Normalize `(r, c)` against the first positive row/column, write normalized row
/// relativities into `norm_r`, and return `(base_rate, max_diff)` vs previous iterate.
fn normalize_and_diff(
    r: &[f64],
    c: &mut [f64],
    norm_r: &mut [f64],
    prev_c: &mut [f64],
    prev_base: &mut f64,
) -> Result<(f64, f64), PricingError> {
    let ref_c = c
        .iter()
        .copied()
        .find(|&v| v > 0.0)
        .ok_or(PricingError::SingularMatrix(
            "all column relativities collapsed to zero",
        ))?;
    let base_rate =
        r.iter()
            .map(|&row| row * ref_c)
            .find(|&v| v > 0.0)
            .ok_or(PricingError::SingularMatrix(
                "all row relativities collapsed to zero",
            ))?;
    let mut max_diff = (base_rate - *prev_base).abs() / base_rate;
    let mut finite = base_rate.is_finite();
    for (dst, &src) in norm_r.iter_mut().zip(r.iter()) {
        let prev = *dst;
        *dst = (src * ref_c) / base_rate;
        finite &= dst.is_finite();
        max_diff = max_diff.max((*dst - prev).abs());
    }
    for (cv, prev) in c.iter_mut().zip(prev_c) {
        *cv /= ref_c;
        finite &= cv.is_finite();
        max_diff = max_diff.max((*cv - *prev).abs());
        *prev = *cv;
    }
    if !finite {
        return Err(PricingError::OutOfBounds(
            "minimum bias relativities are not finite",
        ));
    }
    *prev_base = base_rate;
    Ok((base_rate, max_diff))
}

/// Fit a two-dimensional multiplicative rating model using the **Bailey (1963)**
/// balance-principle minimum bias procedure (mathematically equivalent to a
/// Poisson log-link GLM; Brown 1988):
///
/// `sum_j P_ij * (A_ij - r_i * c_j) = 0` for all `i`, and
/// `sum_i P_ij * (A_ij - r_i * c_j) = 0` for all `j`.
///
/// - `exposures`: Row-major slice of size `n_rows * n_cols` (`P_ij`).
/// - `losses`: Row-major slice of average loss costs / claim frequencies (`A_ij`).
/// - `options`: Convergence controls (`max_iter`, `tol`).
pub fn bailey_simon_multiplicative(
    n_rows: usize,
    n_cols: usize,
    exposures: &[f64],
    losses: &[f64],
    options: &SolverOptions,
) -> Result<MinimumBiasResult, PricingError> {
    fit_minimum_bias(
        n_rows,
        n_cols,
        exposures,
        losses,
        options,
        Criterion::Balance,
    )
}

/// Fit a two-dimensional multiplicative rating model using the original
/// **Bailey & Simon (1960)** weighted Chi-squared minimum bias procedure:
///
/// Minimizes `sum_ij P_ij * (A_ij - r_i * c_j)^2 / (r_i * c_j)` via the closed-form
/// coordinate updates:
/// `r_i = sqrt( (sum_j P_ij * A_ij^2 / c_j) / (sum_j P_ij * c_j) )`,
/// `c_j = sqrt( (sum_i P_ij * A_ij^2 / r_i) / (sum_i P_ij * r_i) )`.
pub fn bailey_simon_chi_squared(
    n_rows: usize,
    n_cols: usize,
    exposures: &[f64],
    losses: &[f64],
    options: &SolverOptions,
) -> Result<MinimumBiasResult, PricingError> {
    fit_minimum_bias(
        n_rows,
        n_cols,
        exposures,
        losses,
        options,
        Criterion::ChiSquared,
    )
}

#[derive(Clone, Copy)]
enum Criterion {
    Balance,
    ChiSquared,
}

// Keep small positive costs even when their squares round to zero.
fn chi_factor<'a>(cells: impl Iterator<Item = ((&'a f64, &'a f64), &'a f64)>, scale: f64) -> f64 {
    let mut norm = 0.0_f64;
    let mut denominator = 0.0;
    for ((&weight, &cost), &other) in cells {
        if weight > 0.0 && other > 0.0 {
            denominator += weight * other;
            norm = norm.hypot(weight.sqrt() * (cost / scale) / other.sqrt());
        }
    }
    if denominator == 0.0 {
        0.0
    } else {
        norm / denominator.sqrt()
    }
}

fn fit_minimum_bias(
    n_rows: usize,
    n_cols: usize,
    exposures: &[f64],
    losses: &[f64],
    options: &SolverOptions,
    criterion: Criterion,
) -> Result<MinimumBiasResult, PricingError> {
    let SolverOptions { max_iter, tol } = *options;
    let (weight_scale, cost_scale) =
        validate_grid(n_rows, n_cols, exposures, losses, max_iter, tol)?;
    // A common exposure multiplier cancels from every update. Only copy the
    // weights when their magnitude puts weighted sums at risk.
    let scaled_weights;
    let weights = if (f64::MIN_POSITIVE.sqrt()..=f64::MAX.sqrt()).contains(&weight_scale) {
        exposures
    } else {
        scaled_weights = exposures
            .iter()
            .map(|w| w / weight_scale)
            .collect::<Vec<_>>();
        &scaled_weights
    };
    let rows = weights
        .chunks_exact(n_cols)
        .zip(losses.chunks_exact(n_cols));
    let mut r = vec![1.0; n_rows];
    let mut c = vec![1.0; n_cols];
    let mut norm_r = vec![1.0; n_rows];
    let mut prev_c = vec![1.0; n_cols];
    let mut prev_base = 0.0;
    // Balance numerators are observed margins, independent of the current fit.
    let mut row_totals = Vec::new();
    let mut column_totals = Vec::new();
    let mut denominators = Vec::new();
    if matches!(criterion, Criterion::Balance) {
        row_totals.reserve(n_rows);
        column_totals.resize(n_cols, 0.0);
        denominators.resize(n_cols, 0.0);
        let inverse_scale = cost_scale.recip();
        for (w, a) in rows.clone() {
            let mut total = 0.0;
            for ((&weight, &cost), column) in w.iter().zip(a).zip(&mut column_totals) {
                if weight > 0.0 {
                    // Fall back to division for extreme scales with an unusable reciprocal.
                    let scaled_cost = if inverse_scale.is_normal() {
                        cost * inverse_scale
                    } else {
                        cost / cost_scale
                    };
                    let loss = weight * scaled_cost;
                    total += loss;
                    *column += loss;
                }
            }
            row_totals.push(total);
        }
    }

    for iter in 1..=max_iter {
        match criterion {
            Criterion::Balance => {
                denominators.fill(0.0);
                for (((w, _), &total), row) in rows.clone().zip(&row_totals).zip(&mut r) {
                    let den: f64 = w.iter().zip(&c).map(|(p, col)| p * col).sum();
                    *row = if den > 0.0 { total / den } else { 0.0 };
                    for (col, &weight) in denominators.iter_mut().zip(w) {
                        *col += weight * *row;
                    }
                }
                for ((col, &total), &den) in c.iter_mut().zip(&column_totals).zip(&denominators) {
                    *col = if den > 0.0 { total / den } else { 0.0 };
                }
            }
            Criterion::ChiSquared => {
                for ((w, a), row) in rows.clone().zip(&mut r) {
                    *row = chi_factor(w.iter().zip(a).zip(&c), cost_scale);
                }
                for (j, col) in c.iter_mut().enumerate() {
                    let cells = weights.iter().zip(losses).skip(j).step_by(n_cols);
                    *col = chi_factor(cells.zip(&r), cost_scale);
                }
            }
        }

        let (base_rate, max_diff) =
            normalize_and_diff(&r, &mut c, &mut norm_r, &mut prev_c, &mut prev_base)?;
        if max_diff <= tol {
            let base_rate = base_rate * cost_scale;
            if !base_rate.is_finite() || base_rate == 0.0 {
                return Err(PricingError::OutOfBounds(
                    "minimum bias base rate outside floating-point range",
                ));
            }
            let chi_squared = compute_chi_squared(exposures, losses, base_rate, &norm_r, &c)?;
            return Ok(MinimumBiasResult {
                relativities_dim1: norm_r,
                relativities_dim2: c,
                base_rate,
                iterations: iter,
                max_diff,
                chi_squared,
            });
        }
    }

    Err(PricingError::NonConvergence(match criterion {
        Criterion::Balance => {
            "Bailey multiplicative minimum bias failed to converge within max_iter"
        }
        Criterion::ChiSquared => {
            "Bailey-Simon chi-squared minimum bias failed to converge within max_iter"
        }
    }))
}
