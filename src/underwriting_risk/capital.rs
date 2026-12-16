//! Coherent underwriting risk measures (`VaR`, `TVaR`, `RVaR`) and capital allocation
//! via Tasche's (2008) Euler principle and Myers & Read's (2001) marginal default-put method.
//!
//! References:
//! - D. Tasche (2008), *"Capital Allocation to Business Units and Sub-Portfolios: the Euler
//!   Principle"*, in *Pillar II in the New Basel Accord*, pp. 423–453.
//! - S. C. Myers & J. A. Read (2001), *"Capital Allocation for Insurance Companies"*,
//!   *Journal of Risk and Insurance*, Vol. 68(4), pp. 545–580.
//! - S. J. Mildenhall & J. A. Major, *Introduction to Capital Modeling and Portfolio Management*,
//!   CAS Monograph No. 15, §3 & §5.

use crate::error::PricingError;
use crate::numerics::{CompensatedSum, compensated_sum};
use actuarial_core::capital_allocation as allocation;
pub use allocation::{EulerAllocationResult, MyersReadAllocationResult};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct ScenarioMatrixRepr {
    line_names: Vec<String>,
    lines: Vec<Vec<f64>>,
    #[serde(default)]
    n_scenarios: Option<usize>,
}

/// Named multi-line underwriting loss scenario matrix (`n_lines × n_scenarios`) for coherent
/// risk measurement and capital allocation (Euler TVaR/RVaR/SD and Myers–Read).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ScenarioMatrixRepr")]
pub struct ScenarioMatrix {
    line_names: Vec<String>,
    lines: Vec<Vec<f64>>,
    n_scenarios: usize,
}

impl TryFrom<ScenarioMatrixRepr> for ScenarioMatrix {
    type Error = PricingError;

    fn try_from(repr: ScenarioMatrixRepr) -> Result<Self, Self::Error> {
        let m = Self::try_new(repr.line_names, repr.lines)?;
        if let Some(n) = repr.n_scenarios
            && n != m.n_scenarios
        {
            return Err(PricingError::DimensionMismatch(
                "n_scenarios does not match scenario vector length",
            ));
        }
        Ok(m)
    }
}

impl ScenarioMatrix {
    /// Construct and validate a [`ScenarioMatrix`] from named per-line scenario vectors.
    pub fn try_new(line_names: Vec<String>, lines: Vec<Vec<f64>>) -> Result<Self, PricingError> {
        let n_scenarios = validate_lines(&lines)?;
        if line_names.len() != lines.len() {
            return Err(PricingError::DimensionMismatch(
                "line_names length must match number of lines",
            ));
        }
        Ok(Self {
            line_names,
            lines,
            n_scenarios,
        })
    }

    /// Number of lines of business in the portfolio.
    #[inline]
    pub fn n_lines(&self) -> usize {
        self.lines.len()
    }

    /// Number of scenarios per line.
    #[inline]
    pub const fn n_scenarios(&self) -> usize {
        self.n_scenarios
    }

    /// Ordered line-of-business names.
    #[inline]
    pub fn line_names(&self) -> &[String] {
        &self.line_names
    }

    /// Portfolio aggregate loss vector `S_k = sum_i L_{i,k}` across all scenarios.
    pub fn portfolio_totals(&self) -> Vec<f64> {
        portfolio_totals(&self.as_slices())
    }

    fn as_slices(&self) -> Vec<&[f64]> {
        self.lines.iter().map(Vec::as_slice).collect()
    }

    /// Allocate portfolio `TVaR_alpha` risk capital across lines via Tasche's Euler principle.
    pub fn euler_tvar(&self, alpha: f64) -> Result<EulerAllocationResult, PricingError> {
        let slices = self.as_slices();
        euler_tvar_allocation(&slices, alpha)
    }

    /// Allocate portfolio `RVaR_{p_low, p_high}` risk capital across lines via Tasche's Euler principle.
    pub fn euler_rvar(
        &self,
        p_low: f64,
        p_high: f64,
    ) -> Result<EulerAllocationResult, PricingError> {
        let slices = self.as_slices();
        euler_rvar_allocation(&slices, p_low, p_high)
    }

    /// Allocate portfolio standard-deviation capital `E[S] + multiplier * SD(S)` via Euler principle.
    pub fn euler_sd(&self, multiplier: f64) -> Result<EulerAllocationResult, PricingError> {
        let slices = self.as_slices();
        euler_sd_allocation(&slices, multiplier)
    }

    /// Allocate portfolio surplus at total asset level `portfolio_assets` (`A = L + Q`)
    /// via the Myers & Read (2001) marginal default-put method.
    pub fn myers_read(
        &self,
        portfolio_assets: f64,
    ) -> Result<MyersReadAllocationResult, PricingError> {
        let slices = self.as_slices();
        myers_read_allocation(&slices, portfolio_assets)
    }
}

pub(super) fn signed_sum(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let value = compensated_sum(values.clone());
    if value.is_finite() {
        value
    } else {
        // A partial sum can overflow even if the signed total is finite.
        let divisor = values.clone().count().next_power_of_two() as f64;
        compensated_sum(values.map(|x| x / divisor)) * divisor
    }
}

/// Callers validate rectangular inputs before aggregating. Like core's
/// allocation kernels, traverse each line in contiguous blocks.
pub(super) fn portfolio_totals(lines: &[&[f64]]) -> Vec<f64> {
    const BLOCK: usize = 128;
    let n = match lines {
        [] => return Vec::new(),
        [one] => return one.to_vec(),
        [a, b] => return a.iter().zip(*b).map(|(x, y)| x + y).collect(),
        [first, ..] => first.len(),
    };
    let mut totals = vec![0.0; n];
    for (block, out) in totals.chunks_mut(BLOCK).enumerate() {
        let start = block * BLOCK;
        let sum_block = |divisor: f64| {
            let mut sums = [CompensatedSum::default(); BLOCK];
            for line in lines {
                for (sum, &x) in sums.iter_mut().zip(line.iter().skip(start)) {
                    sum.add(x / divisor);
                }
            }
            sums
        };
        for (slot, sum) in out.iter_mut().zip(sum_block(1.0)) {
            *slot = sum.total();
        }
        if out.iter().any(|x| !x.is_finite()) {
            // Only replace overflowing columns. A neighbouring subnormal
            // total could otherwise disappear during the scaled retry.
            let divisor = lines.len().next_power_of_two() as f64;
            for (slot, sum) in out.iter_mut().zip(sum_block(divisor)) {
                if !slot.is_finite() {
                    *slot = sum.total() * divisor;
                }
            }
        }
    }
    totals
}

fn validate_samples(samples: &[f64]) -> Result<(), PricingError> {
    if samples.is_empty() {
        return Err(PricingError::EmptyInput("samples must not be empty"));
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err(PricingError::InvalidParameter(
            "samples must contain only finite values",
        ));
    }
    Ok(())
}

pub(super) fn validate_lines(lines: &[impl AsRef<[f64]>]) -> Result<usize, PricingError> {
    let first = lines.first().ok_or(PricingError::EmptyInput(
        "at least one line of business is required",
    ))?;
    let n = first.as_ref().len();
    if n == 0 {
        return Err(PricingError::EmptyInput(
            "scenario vectors must be non-empty",
        ));
    }
    for line in lines {
        let line = line.as_ref();
        if line.len() != n {
            return Err(PricingError::DimensionMismatch(
                "all lines must have the same number of scenarios",
            ));
        }
        if line.iter().any(|v| !v.is_finite()) {
            return Err(PricingError::InvalidParameter(
                "scenario values must be finite",
            ));
        }
    }
    Ok(n)
}

/// Empirical Value-at-Risk `VaR_alpha(X)` (least-quantile order statistic) for `alpha in (0, 1)`.
///
/// Selects the order statistic in `O(n)` using [`sample_var_index`], comparing `alpha` against
/// empirical CDF boundaries `rank / n` in probability space.
pub fn sample_var(samples: &[f64], alpha: f64) -> Result<f64, PricingError> {
    validate_samples(samples)?;
    let idx = sample_var_index(samples.len(), alpha)?;
    let mut buf = samples.to_vec();
    let (_, nth, _) = buf.select_nth_unstable_by(idx, f64::total_cmp);
    Ok(*nth)
}

/// Zero-based index of [`sample_var`] in a sample sorted in ascending order.
///
/// Each empirical CDF boundary is the fraction `rank / sample_count` rounded to `f64`.
/// At a boundary, this returns that rank's index; immediately above it, the next index.
/// Requires `sample_count >= 1` and finite `alpha` in `(0, 1)`, matching [`sample_var`].
pub fn sample_var_index(sample_count: usize, alpha: f64) -> Result<usize, PricingError> {
    if sample_count == 0 {
        return Err(PricingError::EmptyInput("samples must not be empty"));
    }
    if !alpha.is_finite() || !(alpha > 0.0) || !(alpha < 1.0) {
        return Err(PricingError::InvalidParameter(
            "confidence level alpha must be finite and in (0, 1)",
        ));
    }
    Ok(lower_quantile_index(sample_count, alpha))
}

/// Zero-based order-statistic index of the lower empirical quantile
/// `inf { x : F_n(x) >= alpha }` for `n >= 1` and finite `alpha`.
///
/// Compares `alpha` to the empirical CDF boundary `rank / n` in probability space:
/// `alpha * n` can land just above an integer even when `alpha` equals the rounded CDF
/// value, or round to the same integer for adjacent probability floats.
pub(crate) fn lower_quantile_index(n: usize, alpha: f64) -> usize {
    if alpha <= 0.0 {
        return 0;
    }
    if alpha >= 1.0 {
        return n.saturating_sub(1);
    }
    let size = n as f64;
    let nearest = (alpha * size).round();
    let rank = (nearest as usize).saturating_add(usize::from(alpha > nearest / size));
    rank.saturating_sub(1).min(n.saturating_sub(1))
}

// If the band lies in one empirical cell, its endpoints are immaterial.
// Keep both inside the cell so multiplication by n in core cannot move
// an adjacent float onto the wrong side of a rounded CDF boundary.
fn core_band(n: usize, low: f64, high: f64) -> (f64, f64) {
    let cell = lower_quantile_index(n, high) as f64;
    let size = n as f64;
    if n > 1 && low >= cell / size {
        ((cell + 0.25) / size, (cell + 0.75) / size)
    } else if low < cell / size && (high - low) * size < 0.125 {
        // A very narrow band straddles just one boundary. Widen both
        // sides by the same power of two to preserve their relative mass.
        let boundary = cell / size;
        (
            boundary - 8.0 * (boundary - low),
            boundary + 8.0 * (high - boundary),
        )
    } else {
        (low, high)
    }
}

/// Exact coherent sample Range Value-at-Risk `RVaR_{p_low, p_high}(X)` (average of quantile
/// function over `[p_low, p_high]`, CAS Monograph No. 15 Algorithm 3.4.3).
pub fn sample_rvar(samples: &[f64], p_low: f64, p_high: f64) -> Result<f64, PricingError> {
    validate_samples(samples)?;
    validate_interval(p_low, p_high)?;
    let (low, high) = core_band(samples.len(), p_low, p_high);
    actuarial_core::distribution::rvar(samples, low, high).map_err(allocation_error)
}

/// Exact coherent sample Tail Value-at-Risk `TVaR_alpha(X) = RVaR_{alpha, 1}(X)` for `alpha in (0, 1)`.
pub fn sample_tvar(samples: &[f64], alpha: f64) -> Result<f64, PricingError> {
    if !alpha.is_finite() || !(alpha > 0.0) || !(alpha < 1.0) {
        return Err(PricingError::InvalidParameter(
            "confidence level alpha must be finite and in (0, 1)",
        ));
    }
    sample_rvar(samples, alpha, 1.0)
}

fn validate_interval(low: f64, high: f64) -> Result<(), PricingError> {
    if !(low >= 0.0 && low < high && high <= 1.0) {
        return Err(PricingError::InvalidParameter(
            "must satisfy 0.0 <= p_low < p_high <= 1.0",
        ));
    }
    Ok(())
}

// A finite portfolio measure alone does not guarantee finite contributions.
fn checked_euler(
    result: Result<EulerAllocationResult, actuarial_core::CoreError>,
) -> Result<EulerAllocationResult, PricingError> {
    let r = result.map_err(allocation_error)?;
    if ![
        r.portfolio_risk_measure,
        r.portfolio_mean,
        r.portfolio_risk_capital,
        r.diversification_ratio,
    ]
    .iter()
    .chain(&r.standalone_means)
    .chain(&r.standalone_risk_measures)
    .chain(&r.allocated_total)
    .chain(&r.allocated_capital)
    .chain(&r.allocation_shares)
    .chain(&r.diversification_credit)
    .all(|v| v.is_finite())
    {
        return Err(PricingError::OutOfBounds(
            "Euler allocation overflowed floating-point range",
        ));
    }
    Ok(r)
}

fn allocation_error(err: actuarial_core::CoreError) -> PricingError {
    match err {
        // Inputs were checked before the call, so this is arithmetic overflow.
        actuarial_core::CoreError::NotFinite => {
            PricingError::OutOfBounds("allocation overflowed floating-point range")
        }
        _ => err.into(),
    }
}

/// Allocate the average portfolio quantile over `[p_low, p_high]` symmetrically across ties.
pub fn euler_rvar_allocation(
    lines: &[&[f64]],
    p_low: f64,
    p_high: f64,
) -> Result<EulerAllocationResult, PricingError> {
    let n = validate_lines(lines)?;
    validate_interval(p_low, p_high)?;
    let (p_low, p_high) = core_band(n, p_low, p_high);
    checked_euler(allocation::euler_rvar_allocation(lines, p_low, p_high))
}

/// Allocate portfolio TVaR symmetrically across ties for `0 < alpha < 1`.
pub fn euler_tvar_allocation(
    lines: &[&[f64]],
    alpha: f64,
) -> Result<EulerAllocationResult, PricingError> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(PricingError::InvalidParameter(
            "confidence level alpha must be finite and in (0, 1)",
        ));
    }
    validate_lines(lines)?;
    checked_euler(allocation::euler_tvar_allocation(lines, alpha))
}

/// Allocate `E[S] + kappa * sigma(S)` using the population standard deviation
/// of the equally probable pricing scenarios. A single scenario has zero spread.
pub fn euler_sd_allocation(
    lines: &[&[f64]],
    kappa: f64,
) -> Result<EulerAllocationResult, PricingError> {
    let n = validate_lines(lines)?;
    if !kappa.is_finite() || kappa < 0.0 {
        return Err(PricingError::InvalidParameter(
            "standard deviation multiplier kappa must be finite and non-negative",
        ));
    }
    // Core uses sample SD. The same correction applies to cov(X,S) / sd(S).
    let multiplier = kappa * ((n - 1) as f64 / n as f64).sqrt();
    checked_euler(allocation::euler_sd_allocation(lines, multiplier))
}

/// Allocate surplus by the Myers & Read (2001) marginal default-put method.
/// Assets and expected portfolio liability must be positive, with at least
/// one scenario whose loss strictly exceeds the assets. Returns
/// [`PricingError::OutOfBounds`] if cancellation materially changes signed
/// liability or conditional loss estimates in the underlying calculation.
pub fn myers_read_allocation(
    lines: &[&[f64]],
    portfolio_assets: f64,
) -> Result<MyersReadAllocationResult, PricingError> {
    validate_lines(lines)?;
    if !portfolio_assets.is_finite() || portfolio_assets <= 0.0 {
        return Err(PricingError::NonPositiveValue(
            "portfolio_assets must be finite and positive",
        ));
    }
    let r = allocation::myers_read_allocation(lines, portfolio_assets).map_err(|err| {
        // Core groups the liability and empty-tail cases under InvalidParameter.
        // Distinguish them by the portfolio mean only on this error path.
        if let actuarial_core::CoreError::InvalidParameter(_) = err {
            let mean = actuarial_core::distribution::mean(&portfolio_totals(lines));
            if !matches!(mean, Ok(m) if m > 0.0) {
                return PricingError::NonPositiveValue(
                    "portfolio expected liability must be finite and positive",
                );
            }
            return PricingError::OutOfBounds(
                "no scenarios exceed portfolio_assets; cannot estimate conditional default tail",
            );
        }
        allocation_error(err)
    })?;
    if ![
        r.portfolio_liability,
        r.portfolio_surplus,
        r.default_probability,
        r.default_put_value,
        r.default_value_ratio,
        r.portfolio_surplus_ratio,
    ]
    .iter()
    .chain(&r.line_liabilities)
    .chain(&r.conditional_tail_losses)
    .chain(&r.allocated_assets)
    .chain(&r.allocated_surplus)
    .chain(&r.surplus_ratios)
    .all(|v| v.is_finite())
    {
        return Err(PricingError::OutOfBounds(
            "Myers-Read allocation overflowed floating-point range",
        ));
    }
    // Core 0.2.3 compensates totals across lines, but Myers–Read still
    // sums along the scenario axis without compensation. Check the means
    // that determine all allocations before publishing a signed result.
    if lines.iter().any(|line| line.iter().any(|&x| x < 0.0)) {
        check_signed_liabilities(lines, &r)?;
    }
    Ok(r)
}

fn check_signed_liabilities(
    lines: &[&[f64]],
    result: &MyersReadAllocationResult,
) -> Result<(), PricingError> {
    let totals = portfolio_totals(lines);
    if result.line_liabilities.len() != lines.len()
        || result.conditional_tail_losses.len() != lines.len()
    {
        return Err(PricingError::DimensionMismatch(
            "Myers-Read result must include every line",
        ));
    }
    let check = |actual: f64, values: &[f64]| {
        let expected = actuarial_core::distribution::mean(values).map_err(allocation_error)?;
        if (actual - expected).abs() > 1e-10 * actual.abs().max(expected.abs()) {
            return Err(PricingError::OutOfBounds(
                "signed cancellation makes Myers-Read liability estimates unreliable",
            ));
        }
        Ok(())
    };
    check(result.portfolio_liability, &totals)?;
    let mut conditional = Vec::new();
    let estimates = result
        .line_liabilities
        .iter()
        .zip(&result.conditional_tail_losses);
    for (&line, (&liability, &tail_loss)) in lines.iter().zip(estimates) {
        check(liability, line)?;
        conditional.clear();
        conditional.extend(
            line.iter()
                .zip(&totals)
                .filter_map(|(&x, &total)| (total > result.portfolio_assets).then_some(x)),
        );
        check(tail_loss, &conditional)?;
    }
    Ok(())
}
