//! Catastrophe Event Loss Table (ELT) engine for Occurrence Exceedance Probability (OEP),
//! Aggregate Exceedance Probability (AEP), Probable Maximum Loss (PML), and cat XL layer pricing.
//!
//! References:
//! - G. Homer & D. Li (2017), *"Notes on Using Property Catastrophe Model Results"*, *CAS E-Forum*.
//! - D. R. Clark (2014), *Basics of Reinsurance Pricing*, CAS Study Note, Ch. 6.
//! - S. J. Mildenhall & J. A. Major, *Introduction to Capital Modeling and Portfolio Management*,
//!   CAS Monograph No. 15.

use super::aggregate::{
    AggregateLossDistribution, FrequencyDistribution, fft_aggregate_loss,
    mean_preserving_pmf_from_lev,
};
use super::capital::lower_quantile_index;
use crate::error::PricingError;
use crate::layers::CommercialLayer;
use crate::special::regularized_incomplete_beta;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct EventLossTableRepr {
    entries: Vec<EventLossEntry>,
}

/// Validated catastrophe Event Loss Table (ELT) container anchoring OEP, PML,
/// occurrence layer pricing, and FFT aggregate exceedance probability methods.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "EventLossTableRepr")]
pub struct EventLossTable {
    entries: Vec<EventLossEntry>,
}

impl TryFrom<EventLossTableRepr> for EventLossTable {
    type Error = PricingError;

    fn try_from(repr: EventLossTableRepr) -> Result<Self, Self::Error> {
        Self::try_new(repr.entries)
    }
}

impl EventLossTable {
    /// Construct and validate an Event Loss Table from event records.
    pub fn try_new(entries: Vec<EventLossEntry>) -> Result<Self, PricingError> {
        if entries.is_empty() {
            return Err(PricingError::EmptyInput(
                "ELT must contain at least one event entry",
            ));
        }
        for entry in &entries {
            entry.validate()?;
        }
        Ok(Self { entries })
    }

    /// Underlying slice of validated [`EventLossEntry`] records.
    #[inline]
    pub fn entries(&self) -> &[EventLossEntry] {
        &self.entries
    }

    /// Number of events in the table.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the table has no events.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Deterministically simulate a [`YearLossTable`] of `n_years` simulation years from this
    /// validated Event Loss Table using a seeded `Xoshiro256**` PRNG.
    pub fn simulate_ylt(&self, n_years: u32, seed: u64) -> Result<YearLossTable, PricingError> {
        simulate_ylt_from_elt(&self.entries, n_years, seed)
    }

    /// Analytical ELT summary (total arrival rate, AAL, aggregate annual variance and SD).
    pub fn summary(&self) -> Result<EltSummary, PricingError> {
        elt_summary(&self.entries)
    }

    /// Occurrence Exceedance Probability `OEP(x) = P(max_k X_k > x)`.
    pub fn oep(&self, loss_threshold: f64) -> Result<f64, PricingError> {
        elt_oep(&self.entries, loss_threshold)
    }

    /// Occurrence Probable Maximum Loss at `return_period` years (e.g., `100.0` for 1-in-100).
    pub fn oep_pml(&self, return_period: f64) -> Result<f64, PricingError> {
        elt_oep_pml(&self.entries, return_period)
    }

    /// Expected annual occurrence ceded loss for a catastrophe XL `layer`.
    pub fn occurrence_layer_expected_loss(
        &self,
        layer: &CommercialLayer,
    ) -> Result<f64, PricingError> {
        elt_occurrence_layer_expected_loss(&self.entries, layer)
    }

    /// Compound Poisson annual aggregate loss distribution via tilted radix-2 FFT.
    pub fn aggregate_distribution(
        &self,
        step: f64,
        fft_size: usize,
        tilt_theta: Option<f64>,
    ) -> Result<AggregateLossDistribution, PricingError> {
        elt_aggregate_distribution(&self.entries, step, fft_size, tilt_theta)
    }
}

/// Single catastrophe event record in an Event Loss Table (ELT).
///
/// Follows the standard RMS / AIR ELT convention: annual Poisson event rate `lambda_i`,
/// conditional mean loss `mean_loss`, independent and correlated severity standard deviations
/// (`std_dev_indep`, `std_dev_corr`), and maximum possible event loss `max_loss`.
/// When `total_std_dev() > 0`, event severity `X / max_loss` follows a Beta distribution
/// fitted by method of moments; when `total_std_dev() == 0`, the event has deterministic
/// point-mass severity `mean_loss`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EventLossEntry {
    /// Event identifier.
    pub event_id: u64,
    /// Annual Poisson arrival rate `lambda_i >= 0`.
    pub annual_rate: f64,
    /// Conditional expected event loss `mu_i >= 0`.
    pub mean_loss: f64,
    /// Independent severity standard deviation `sigma_{indep, i} >= 0`.
    pub std_dev_indep: f64,
    /// Correlated severity standard deviation `sigma_{corr, i} >= 0`.
    pub std_dev_corr: f64,
    /// Maximum possible loss for this event `M_i >= mean_loss`.
    pub max_loss: f64,
}

impl EventLossEntry {
    /// Total conditional event severity standard deviation `sqrt(sd_indep^2 + sd_corr^2)`.
    ///
    /// **Assumption:** the independent and correlated components are combined in quadrature,
    /// i.e. treated as uncorrelated variance components of the single-event severity. Some
    /// vendor ELT formats instead define the total as the linear sum `sd_indep + sd_corr`
    /// (the correlated component being perfectly correlated across the locations that make up
    /// the event loss). The crate does not adopt that convention without a cited source; if your
    /// ELT reports a precombined linear total, pass it as `std_dev_indep` with
    /// `std_dev_corr = 0.0`. This choice drives the Beta fit, [`elt_summary`] variance, OEP/AEP,
    /// and [`simulate_ylt_from_elt`].
    #[inline]
    pub fn total_std_dev(&self) -> f64 {
        self.std_dev_indep.hypot(self.std_dev_corr)
    }

    /// Validate event loss table entry parameters and Beta moment feasibility.
    pub fn validate(&self) -> Result<(), PricingError> {
        if !self.annual_rate.is_finite()
            || !self.mean_loss.is_finite()
            || !self.std_dev_indep.is_finite()
            || !self.std_dev_corr.is_finite()
            || !self.max_loss.is_finite()
        {
            return Err(PricingError::InvalidParameter(
                "ELT entry fields must be finite",
            ));
        }
        if !(self.annual_rate >= 0.0)
            || !(self.mean_loss >= 0.0)
            || !(self.std_dev_indep >= 0.0)
            || !(self.std_dev_corr >= 0.0)
            || !(self.max_loss >= self.mean_loss)
        {
            return Err(PricingError::InvalidParameter(
                "ELT requires non-negative rate/mean/sd and max_loss >= mean_loss",
            ));
        }
        let sd = self.total_std_dev();
        if sd > 0.0 {
            if !(self.max_loss > 0.0) || !(self.mean_loss > 0.0) || self.mean_loss >= self.max_loss
            {
                return Err(PricingError::InvalidParameter(
                    "positive ELT severity sd requires 0 < mean_loss < max_loss",
                ));
            }
            let mu0 = self.mean_loss / self.max_loss;
            let var0 = (sd / self.max_loss).powi(2);
            let common = mu0 * (1.0 - mu0) / var0 - 1.0;
            if var0 >= mu0 * (1.0 - mu0) || !(common > 0.0) || !common.is_finite() {
                return Err(PricingError::InvalidParameter(
                    "ELT variance exceeds maximum feasible Beta variance mu0 * (1 - mu0)",
                ));
            }
        }
        Ok(())
    }

    /// Fitted `(alpha, beta)` parameters for `X / max_loss ~ Beta(alpha, beta)`, or `None` if point-mass.
    pub fn beta_params(&self) -> Result<Option<(f64, f64)>, PricingError> {
        self.validate()?;
        let sd = self.total_std_dev();
        if sd == 0.0 {
            return Ok(None);
        }
        let mu0 = self.mean_loss / self.max_loss;
        let var0 = (sd / self.max_loss).powi(2);
        let common = mu0 * (1.0 - mu0) / var0 - 1.0;
        Ok(Some((mu0 * common, (1.0 - mu0) * common)))
    }

    #[inline]
    fn survival_with_params(&self, x: f64, beta_params: Option<(f64, f64)>) -> f64 {
        if x < 0.0 {
            return 1.0;
        }
        match beta_params {
            None => {
                if x < self.mean_loss {
                    1.0
                } else {
                    0.0
                }
            }
            Some((alpha, beta)) => {
                if x >= self.max_loss {
                    return 0.0;
                }
                let u = x / self.max_loss;
                let cdf = regularized_incomplete_beta(u, alpha, beta);
                (1.0 - cdf).clamp(0.0, 1.0)
            }
        }
    }

    /// Conditional event severity survival function `S_i(x) = P(X_i > x)`.
    pub fn survival(&self, x: f64) -> Result<f64, PricingError> {
        if !x.is_finite() {
            return Err(PricingError::InvalidParameter("threshold x must be finite"));
        }
        let params = self.beta_params()?;
        Ok(self.survival_with_params(x, params))
    }
}

/// Summary metrics for an Event Loss Table (exact compound Poisson analytical moments).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EltSummary {
    /// Total annual event arrival rate `Lambda = sum lambda_i`.
    pub total_annual_rate: f64,
    /// Analytical Average Annual Loss `AAL = sum lambda_i * mu_i`.
    pub average_annual_loss: f64,
    /// Analytical aggregate annual variance `Var(S) = sum lambda_i * (mu_i^2 + sd_i^2)`.
    pub aggregate_variance: f64,
    /// Analytical aggregate annual standard deviation `sqrt(Var(S))`.
    pub aggregate_std_dev: f64,
}

/// Compute exact analytical compound-Poisson ELT moments (`AAL`, aggregate variance, total rate).
pub fn elt_summary(entries: &[EventLossEntry]) -> Result<EltSummary, PricingError> {
    if entries.is_empty() {
        return Err(PricingError::EmptyInput("ELT entries must not be empty"));
    }
    let mut total_rate = 0.0;
    let mut aal = 0.0;
    let mut agg_var = 0.0;
    for entry in entries {
        entry.validate()?;
        let sd = entry.total_std_dev();
        total_rate += entry.annual_rate;
        aal += entry.annual_rate * entry.mean_loss;
        agg_var += entry.annual_rate * (entry.mean_loss * entry.mean_loss + sd * sd);
    }
    Ok(EltSummary {
        total_annual_rate: total_rate,
        average_annual_loss: aal,
        aggregate_variance: agg_var,
        aggregate_std_dev: agg_var.sqrt(),
    })
}

/// Exact Poisson Occurrence Exceedance Probability `OEP(x) = 1 - exp(-sum_i lambda_i * S_i(x))`.
pub fn elt_oep(entries: &[EventLossEntry], loss_threshold: f64) -> Result<f64, PricingError> {
    if entries.is_empty() {
        return Err(PricingError::EmptyInput("ELT entries must not be empty"));
    }
    if !loss_threshold.is_finite() || !(loss_threshold >= 0.0) {
        return Err(PricingError::InvalidParameter(
            "loss_threshold must be finite and non-negative",
        ));
    }
    let mut rate_exceeding = 0.0;
    for entry in entries {
        rate_exceeding += entry.annual_rate * entry.survival(loss_threshold)?;
    }
    Ok((-(-rate_exceeding).exp_m1()).clamp(0.0, 1.0))
}

/// Invert the exact OEP curve via bisection to find the Occurrence Probable Maximum Loss (PML)
/// at a target return period `return_period > 1.0` (e.g. `100.0` for 1-in-100, `250.0` for 1-in-250).
pub fn elt_oep_pml(entries: &[EventLossEntry], return_period: f64) -> Result<f64, PricingError> {
    if entries.is_empty() {
        return Err(PricingError::EmptyInput("ELT entries must not be empty"));
    }
    if !return_period.is_finite() || !(return_period > 1.0) {
        return Err(PricingError::InvalidParameter(
            "return_period must be finite and > 1.0",
        ));
    }
    let target_prob = 1.0 / return_period;
    let mut prepared = Vec::with_capacity(entries.len());
    let mut max_possible = 0.0_f64;
    for entry in entries {
        let params = entry.beta_params()?;
        max_possible = max_possible.max(entry.max_loss);
        prepared.push((entry, params));
    }

    let eval_oep = |threshold: f64| -> f64 {
        let mut rate_exceeding = 0.0;
        for &(entry, params) in &prepared {
            rate_exceeding += entry.annual_rate * entry.survival_with_params(threshold, params);
        }
        (-(-rate_exceeding).exp_m1()).clamp(0.0, 1.0)
    };

    if eval_oep(0.0) <= target_prob {
        return Ok(0.0);
    }

    let mut lo = 0.0;
    let mut hi = max_possible;
    for _ in 0..80 {
        let mid = f64::midpoint(lo, hi);
        let p = eval_oep(mid);
        if p > target_prob {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1e-9 * hi.max(1.0) {
            break;
        }
    }
    Ok(f64::midpoint(lo, hi))
}

/// Expected annual ceded loss to a per-occurrence catastrophe excess-of-loss layer `layer`
/// from an Event Loss Table.
///
/// Exact for both severity types: point-mass events pay `layer.payout(mean_loss)`, and
/// Beta-uncertain events use the closed-form limited-expected-value difference
/// `integral_a^{a+l} S_i(x) dx = E[X ^ (a + l)] - E[X ^ a]` (Klugman, Panjer & Willmot, Ch. 3)
/// with `E[X ^ d]` from the regularized incomplete beta function.
pub fn elt_occurrence_layer_expected_loss(
    entries: &[EventLossEntry],
    layer: &CommercialLayer,
) -> Result<f64, PricingError> {
    if entries.is_empty() {
        return Err(PricingError::EmptyInput("ELT entries must not be empty"));
    }
    layer.validate()?;
    let attach = layer.attachment;
    let detach = attach + layer.limit;
    let mut total_ceded = 0.0;

    for entry in entries {
        let params = entry.beta_params()?;
        if entry.annual_rate == 0.0 {
            continue;
        }
        match params {
            None => total_ceded += entry.annual_rate * layer.payout(entry.mean_loss),
            Some((alpha, beta)) => {
                if attach >= entry.max_loss {
                    continue;
                }
                let integral = (beta_scaled_lev(entry, alpha, beta, detach)
                    - beta_scaled_lev(entry, alpha, beta, attach))
                .max(0.0);
                total_ceded += entry.annual_rate * layer.participation * integral;
            }
        }
    }
    Ok(total_ceded)
}

/// Limited expected value `E[X ^ d]` of a Beta event severity `X = M * U`, `U ~ Beta(a, b)`:
/// `E[X ^ d] = M * (mu0 * I_u(a + 1, b) + u * (1 - I_u(a, b)))` with `u = d / M`, `mu0 = a / (a + b)`.
fn beta_scaled_lev(entry: &EventLossEntry, alpha: f64, beta: f64, d: f64) -> f64 {
    if d <= 0.0 {
        return 0.0;
    }
    if d >= entry.max_loss {
        return entry.mean_loss;
    }
    let u = d / entry.max_loss;
    let mu0 = alpha / (alpha + beta);
    let partial_mean = mu0 * regularized_incomplete_beta(u, alpha + 1.0, beta);
    let survival = 1.0 - regularized_incomplete_beta(u, alpha, beta);
    entry.max_loss * (partial_mean + u * survival)
}

/// Build the exact compound-Poisson Aggregate Exceedance Probability (AEP) distribution
/// from an Event Loss Table via FFT convolution (`step` = grid spacing, `fft_size` = power of 2).
///
/// Event severities are discretized mean-preservingly (point masses split linearly between
/// bracketing grid points; Beta severities via the Klugman–Panjer–Willmot limited-expected-value
/// method), so the discrete severity mixture reproduces the ELT AAL exactly. Returns
/// [`PricingError::OutOfBounds`] if any event's `max_loss` (Beta) or `mean_loss` (point mass)
/// lies beyond the grid `(fft_size - 1) * step`, and propagates the FFT aliasing guard of
/// [`fft_aggregate_loss`].
pub fn elt_aggregate_distribution(
    entries: &[EventLossEntry],
    step: f64,
    fft_size: usize,
    tilt: Option<f64>,
) -> Result<AggregateLossDistribution, PricingError> {
    let summary = elt_summary(entries)?;
    if !(summary.total_annual_rate > 0.0) {
        return Err(PricingError::NonPositiveValue(
            "ELT total annual rate must be positive",
        ));
    }
    if !step.is_finite() || !(step > 0.0) {
        return Err(PricingError::NonPositiveValue(
            "step must be finite and positive",
        ));
    }
    if fft_size < 2 || !fft_size.is_power_of_two() || fft_size > MAX_CAT_FFT_SIZE {
        return Err(PricingError::InvalidParameter(
            "fft_size must be a power of two in 2..=4_194_304",
        ));
    }

    let last_bin = fft_size - 1;
    let mut mix_pmf = vec![0.0; fft_size];
    for entry in entries {
        if entry.annual_rate == 0.0 {
            continue;
        }
        let weight = entry.annual_rate / summary.total_annual_rate;
        match entry.beta_params()? {
            None => {
                // Point mass: linear split between the two bracketing grid points (mean-preserving).
                let exact_bin = entry.mean_loss / step;
                let lo_f = exact_bin.floor();
                let frac = exact_bin - lo_f;
                if lo_f > last_bin as f64 || (frac > 0.0 && lo_f >= last_bin as f64) {
                    return Err(PricingError::OutOfBounds(
                        "ELT event loss exceeds severity grid (fft_size - 1) * step; increase step or fft_size",
                    ));
                }
                let lo = lo_f as usize;
                mix_pmf[lo] += weight * (1.0 - frac);
                if frac > 0.0 {
                    mix_pmf[lo + 1] += weight * frac;
                }
            }
            Some((alpha, beta)) => {
                let max_bin_f = (entry.max_loss / step).ceil();
                if max_bin_f > last_bin as f64 {
                    return Err(PricingError::OutOfBounds(
                        "ELT event max_loss exceeds severity grid (fft_size - 1) * step; increase step or fft_size",
                    ));
                }
                let max_bin = max_bin_f as usize;
                let lev: Vec<f64> = (0..=max_bin)
                    .map(|j| beta_scaled_lev(entry, alpha, beta, (j as f64) * step))
                    .collect();
                let sev_pmf = mean_preserving_pmf_from_lev(&lev, step);
                for (slot, &p) in mix_pmf.iter_mut().zip(sev_pmf.iter()) {
                    *slot += weight * p;
                }
            }
        }
    }

    fft_aggregate_loss(
        FrequencyDistribution::Poisson {
            lambda: summary.total_annual_rate,
        },
        &mix_pmf,
        step,
        fft_size,
        tilt,
    )
}

// ===========================================================================
// Catastrophe Year Loss Table (YLT) & Aggregate XL (AAD / AAL)
// ===========================================================================

/// Maximum allowed FFT grid size for catastrophe ELT aggregation (`4_194_304`).
const MAX_CAT_FFT_SIZE: usize = 1 << 22;
/// Maximum allowed simulation years in a `YearLossTable` (`10_000_000`).
const MAX_YLT_YEARS: u32 = 10_000_000;
/// Maximum allowed simulated events in `simulate_ylt_from_elt` (`50_000_000`).
const MAX_YLT_EVENTS: usize = 50_000_000;

/// Single simulated catastrophe event occurrence in a Year Loss Table (YLT).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct YltEvent {
    /// Zero-based simulation year index (`0..n_years`).
    pub year: u32,
    /// Catalog event identifier. Independent occurrences of that event may repeat within a year.
    pub event_id: u64,
    /// Simulated gross occurrence loss (`>= 0`).
    pub loss: f64,
}

#[derive(Deserialize)]
struct YearLossTableRepr {
    n_years: u32,
    events: Vec<YltEvent>,
}

/// Validated Catastrophe Year Loss Table (YLT) supporting empirical OEP/AEP/PML,
/// per-occurrence XL, and aggregate XL (Annual Aggregate Deductible / Annual
/// Aggregate Limit) catastrophe treaty pricing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "YearLossTableRepr")]
pub struct YearLossTable {
    n_years: u32,
    events: Vec<YltEvent>,
}

impl TryFrom<YearLossTableRepr> for YearLossTable {
    type Error = PricingError;

    fn try_from(repr: YearLossTableRepr) -> Result<Self, Self::Error> {
        Self::try_new(repr.n_years, repr.events)
    }
}

impl YearLossTable {
    /// Construct and validate a [`YearLossTable`] spanning `n_years >= 1` simulation years.
    pub fn try_new(n_years: u32, events: Vec<YltEvent>) -> Result<Self, PricingError> {
        if n_years == 0 || n_years > MAX_YLT_YEARS {
            return Err(PricingError::InvalidParameter(
                "YearLossTable requires 1 <= n_years <= 10_000_000",
            ));
        }
        for ev in &events {
            if ev.year >= n_years {
                return Err(PricingError::OutOfBounds(
                    "YLT event year must be < n_years",
                ));
            }
            if !ev.loss.is_finite() || !(ev.loss >= 0.0) {
                return Err(PricingError::InvalidParameter(
                    "YLT event loss must be finite and non-negative",
                ));
            }
        }
        Ok(Self { n_years, events })
    }

    /// Number of simulated years in the YLT.
    #[inline]
    pub const fn n_years(&self) -> u32 {
        self.n_years
    }

    /// Underlying simulated event records.
    #[inline]
    pub fn events(&self) -> &[YltEvent] {
        &self.events
    }

    /// Annual maximum (occurrence) loss vector of length `n_years` (`0.0` in event-free years).
    pub fn annual_occurrence_losses(&self) -> Vec<f64> {
        let mut maxes = vec![0.0_f64; self.n_years as usize];
        for ev in &self.events {
            let slot = &mut maxes[ev.year as usize];
            if ev.loss > *slot {
                *slot = ev.loss;
            }
        }
        maxes
    }

    /// Annual aggregate (sum of events) loss vector of length `n_years` (`0.0` in event-free years).
    pub fn annual_aggregate_losses(&self) -> Vec<f64> {
        let mut sums = vec![0.0_f64; self.n_years as usize];
        for ev in &self.events {
            sums[ev.year as usize] += ev.loss;
        }
        sums
    }

    /// Empirical Average Annual Loss `AAL = (1 / n_years) * sum(loss)`.
    pub fn aal(&self) -> f64 {
        let total: f64 = self.events.iter().map(|e| e.loss).sum();
        total / f64::from(self.n_years)
    }

    fn exceedance_prob(&self, annual_losses: &[f64], threshold: f64) -> Result<f64, PricingError> {
        if !threshold.is_finite() || !(threshold >= 0.0) {
            return Err(PricingError::InvalidParameter(
                "threshold must be finite and non-negative",
            ));
        }
        let exceed = annual_losses.iter().filter(|&&v| v > threshold).count();
        Ok((exceed as f64) / f64::from(self.n_years))
    }

    /// Empirical Occurrence Exceedance Probability `OEP(x) = P(max_k X_k > x)`.
    pub fn oep(&self, threshold: f64) -> Result<f64, PricingError> {
        self.exceedance_prob(&self.annual_occurrence_losses(), threshold)
    }

    /// Empirical Aggregate Exceedance Probability `AEP(x) = P(sum_k X_k > x)`.
    pub fn aep(&self, threshold: f64) -> Result<f64, PricingError> {
        self.exceedance_prob(&self.annual_aggregate_losses(), threshold)
    }

    /// Empirical Occurrence PML at `return_period > 1.0` years (e.g., `100.0` for 1-in-100)
    /// under the default [`EmpiricalPmlConvention::RankReturnPeriod`] convention.
    pub fn oep_pml(&self, return_period: f64) -> Result<f64, PricingError> {
        self.oep_pml_with(return_period, EmpiricalPmlConvention::default())
    }

    /// Empirical Aggregate PML at `return_period > 1.0` years (e.g., `100.0` for 1-in-100)
    /// under the default [`EmpiricalPmlConvention::RankReturnPeriod`] convention.
    pub fn aep_pml(&self, return_period: f64) -> Result<f64, PricingError> {
        self.aep_pml_with(return_period, EmpiricalPmlConvention::default())
    }

    /// Empirical Occurrence PML at `return_period` under an explicit [`EmpiricalPmlConvention`].
    pub fn oep_pml_with(
        &self,
        return_period: f64,
        convention: EmpiricalPmlConvention,
    ) -> Result<f64, PricingError> {
        empirical_pml(self.annual_occurrence_losses(), return_period, convention)
    }

    /// Empirical Aggregate PML at `return_period` under an explicit [`EmpiricalPmlConvention`].
    pub fn aep_pml_with(
        &self,
        return_period: f64,
        convention: EmpiricalPmlConvention,
    ) -> Result<f64, PricingError> {
        empirical_pml(self.annual_aggregate_losses(), return_period, convention)
    }

    /// Expected annual ceded loss for a combined per-occurrence + aggregate excess-of-loss
    /// catastrophe treaty (`per_occ_limit xs per_occ_attachment`, subject to Annual Aggregate
    /// Deductible `aggregate_deductible` and Annual Aggregate Limit `aggregate_limit`).
    ///
    /// Pass `per_occ_attachment = 0.0`, `per_occ_limit = f64::INFINITY` for a pure annual
    /// aggregate stop-loss treaty; pass `aggregate_deductible = 0.0`, `aggregate_limit = f64::INFINITY`
    /// for a pure per-occurrence XL treaty.
    pub fn aggregate_xl_expected_loss(
        &self,
        per_occ_attachment: f64,
        per_occ_limit: f64,
        aggregate_deductible: f64,
        aggregate_limit: f64,
    ) -> Result<f64, PricingError> {
        if !per_occ_attachment.is_finite()
            || !(per_occ_attachment >= 0.0)
            || per_occ_limit.is_nan()
            || !(per_occ_limit > 0.0)
            || !aggregate_deductible.is_finite()
            || !(aggregate_deductible >= 0.0)
            || aggregate_limit.is_nan()
            || !(aggregate_limit > 0.0)
        {
            return Err(PricingError::InvalidParameter(
                "attachments/deductibles must be finite >= 0 and limits must be > 0",
            ));
        }

        let mut annual_subject = vec![0.0_f64; self.n_years as usize];
        for ev in &self.events {
            if ev.loss > per_occ_attachment {
                let occ_ceded = (ev.loss - per_occ_attachment).min(per_occ_limit);
                annual_subject[ev.year as usize] += occ_ceded;
            }
        }

        let total_ceded: f64 = annual_subject
            .iter()
            .map(|&s| (s - aggregate_deductible).max(0.0).min(aggregate_limit))
            .sum();
        Ok(total_ceded / f64::from(self.n_years))
    }
}

/// Convention mapping a return period `T` to an order statistic of `N` simulated annual losses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EmpiricalPmlConvention {
    /// Standard catastrophe-model rank convention (default): the loss of rank `r`
    /// (`r = 1` is the largest of `N` years) has empirical return period `N / r`.
    /// `PML(T)` is the loss at rank `r = floor(N / T)`, i.e. the loss whose empirical return
    /// period is the smallest one `>= T` (exact when `N / T` is an integer; conservative
    /// otherwise, no interpolation). With `N = 100` years of losses `1..=100`,
    /// `PML(100) = 100` and `PML(50) = 99`. Returns [`PricingError::OutOfBounds`] when
    /// `T > N` (the return period is beyond the simulated horizon).
    #[default]
    RankReturnPeriod,
    /// Lower empirical quantile `inf { x : F_N(x) >= 1 - 1 / T }`, the order statistic
    /// `ceil(N (1 - 1 / T))` in ascending order. When `N / T = r` is an integer this is the
    /// loss of rank `r + 1` (e.g. `PML(100) = 99` for losses `1..=100`), one rank below
    /// [`Self::RankReturnPeriod`]. Defined for every `T > 1`.
    LowerQuantile,
}

/// Round-off allowance, in units of `f64::EPSILON` relative to `N / T`, when computing the
/// rank `floor(N / T)` so that exactly representable ratios are not floored one rank low.
const PML_RANK_ULPS: f64 = 4.0;

fn empirical_pml(
    mut annual_losses: Vec<f64>,
    return_period: f64,
    convention: EmpiricalPmlConvention,
) -> Result<f64, PricingError> {
    if !return_period.is_finite() || !(return_period > 1.0) {
        return Err(PricingError::InvalidParameter(
            "return_period must be finite and > 1.0",
        ));
    }
    let n = annual_losses.len();
    if n == 0 {
        return Err(PricingError::EmptyInput(
            "YLT must contain at least one year",
        ));
    }
    annual_losses.sort_by(f64::total_cmp);
    let idx = match convention {
        EmpiricalPmlConvention::RankReturnPeriod => {
            let ratio = (n as f64) / return_period;
            let rank = (ratio + ratio * PML_RANK_ULPS * f64::EPSILON).floor() as usize;
            if rank == 0 {
                return Err(PricingError::OutOfBounds(
                    "return_period exceeds the YLT simulation horizon n_years",
                ));
            }
            n - rank.min(n)
        }
        EmpiricalPmlConvention::LowerQuantile => lower_quantile_index(n, 1.0 - 1.0 / return_period),
    };
    Ok(annual_losses[idx])
}

/// Deterministic SplitMix64-seeded Xoshiro256** PRNG for reproducible YLT simulation.
struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    fn from_seed(mut seed: u64) -> Self {
        let mut next_sm = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_std_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Natural log of a `Gamma(alpha, 1)` draw (Marsaglia & Tsang 2000).
    ///
    /// For `alpha < 1` the boost `G(alpha) = G(alpha + 1) * U^(1 / alpha)` is applied in log
    /// space, `ln G = ln G(alpha + 1) + ln(U) / alpha`, so tiny shapes (`alpha < ~1e-3`, where
    /// `U^(1 / alpha)` underflows to `0`) remain exact instead of collapsing to zero.
    fn sample_ln_gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            return self.sample_ln_gamma(alpha + 1.0) + u.ln() / alpha;
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_std_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.next_f64().max(1e-300);
            if u < 1.0 - 0.0331 * x * x * x * x || u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
                return d.ln() + 3.0 * v.ln();
            }
        }
    }

    /// `Beta(alpha, beta)` draw `G1 / (G1 + G2) = 1 / (1 + exp(ln G2 - ln G1))`, evaluated from
    /// log-gamma draws so it never forms `0 / 0` (no ad-hoc fallback value).
    fn sample_beta(&mut self, alpha: f64, beta: f64) -> f64 {
        let ln_x = self.sample_ln_gamma(alpha);
        let ln_y = self.sample_ln_gamma(beta);
        let diff = ln_y - ln_x;
        if diff > 0.0 {
            let e = (-diff).exp();
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + diff.exp())
        }
    }

    /// Knuth multiplicative Poisson draw, exact for `0 < lambda <= POISSON_KNUTH_MAX_LAMBDA`.
    fn sample_poisson_knuth(&mut self, lambda: f64) -> u32 {
        let l = (-lambda).exp();
        let mut k = 0u32;
        let mut p = 1.0;
        loop {
            p *= self.next_f64();
            if p <= l {
                return k;
            }
            k = k.saturating_add(1);
        }
    }

    /// Exact Poisson draw for any `lambda >= 0`.
    ///
    /// `lambda` is split into `m = ceil(lambda / POISSON_KNUTH_MAX_LAMBDA)` equal chunks and
    /// the independent Knuth draws are summed; by Poisson additivity
    /// (`sum_i Poisson(lambda / m) ~ Poisson(lambda)`) the result is exact in distribution.
    /// Chosen over transformed-rejection samplers (e.g. Hörmann 1993 PTRS) for simplicity and
    /// auditability: cost is `O(lambda)` uniforms per draw, negligible at catastrophe annual
    /// event rates.
    fn sample_poisson(&mut self, lambda: f64) -> u32 {
        if !(lambda > 0.0) || !lambda.is_finite() {
            return 0;
        }
        if lambda > 10_000.0 {
            let z = self.next_std_normal();
            let raw = (lambda + lambda.sqrt() * z).round();
            if raw <= 0.0 {
                return 0;
            }
            if raw >= f64::from(u32::MAX) {
                return u32::MAX;
            }
            return raw as u32;
        }
        let chunks = ((lambda / POISSON_KNUTH_MAX_LAMBDA).ceil().max(1.0)) as u32;
        let chunk_lambda = lambda / f64::from(chunks);
        let mut total = 0u32;
        for _ in 0..chunks {
            total = total.saturating_add(self.sample_poisson_knuth(chunk_lambda));
        }
        total
    }
}

/// Largest Poisson mean drawn directly by Knuth's multiplicative method. Keeps
/// `exp(-lambda) >= exp(-30) ~ 9.4e-14`, far above `f64` underflow and well resolved by the
/// 53-bit uniform product, so each chunk draw is exact to `f64` precision.
const POISSON_KNUTH_MAX_LAMBDA: f64 = 30.0;

/// Deterministically simulate a [`YearLossTable`] of `n_years` simulation years from a
/// catastrophe Event Loss Table using a seeded `Xoshiro256**` PRNG (recommended default
/// seed: `42069`).
///
/// Each year draws a compound-Poisson event count (`Poisson(sum lambda_i)`), selects each
/// event proportional to `lambda_i`, and draws its severity from `max_loss * Beta(alpha, beta)`
/// (or point-mass `mean_loss` when `total_std_dev() == 0`).
pub fn simulate_ylt_from_elt(
    entries: &[EventLossEntry],
    n_years: u32,
    seed: u64,
) -> Result<YearLossTable, PricingError> {
    if n_years == 0 || n_years > MAX_YLT_YEARS {
        return Err(PricingError::InvalidParameter(
            "n_years must be in 1..=10_000_000",
        ));
    }
    let summary = elt_summary(entries)?;
    if !(summary.total_annual_rate > 0.0) {
        return Ok(YearLossTable {
            n_years,
            events: Vec::new(),
        });
    }
    let expected_events = summary.total_annual_rate * f64::from(n_years);
    if !expected_events.is_finite() || expected_events > MAX_YLT_EVENTS as f64 {
        return Err(PricingError::OutOfBounds(
            "expected simulated YLT event count exceeds safety cap (50_000_000)",
        ));
    }

    let mut prepared = Vec::with_capacity(entries.len());
    let mut cum_rates = Vec::with_capacity(entries.len());
    let mut running = 0.0;
    for entry in entries {
        if entry.annual_rate == 0.0 {
            continue;
        }
        let params = entry.beta_params()?;
        running += entry.annual_rate;
        prepared.push((entry, params));
        cum_rates.push(running / summary.total_annual_rate);
    }
    if let Some(last) = cum_rates.last_mut() {
        *last = 1.0;
    }

    let mut rng = Xoshiro256StarStar::from_seed(seed);
    let mut events = Vec::new();
    for year in 0..n_years {
        let count = rng.sample_poisson(summary.total_annual_rate);
        if events.len().saturating_add(count as usize) > MAX_YLT_EVENTS {
            return Err(PricingError::OutOfBounds(
                "simulated YLT event count exceeded safety cap (50_000_000)",
            ));
        }
        for _ in 0..count {
            let u = rng.next_f64();
            let idx = cum_rates
                .partition_point(|&c| c < u)
                .min(prepared.len() - 1);
            let (entry, params) = prepared[idx];
            let loss = match params {
                None => entry.mean_loss,
                Some((a, b)) => entry.max_loss * rng.sample_beta(a, b),
            };
            events.push(YltEvent {
                year,
                event_id: entry.event_id,
                loss,
            });
        }
    }

    Ok(YearLossTable { n_years, events })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Seeded Monte Carlo check that the chunked-Knuth sampler reproduces the exact
    /// Poisson(40) mean, variance, skewness `1/sqrt(40)`, and upper tail `P(N >= 55)`.
    /// The former rounded-normal approximation (skewness ~0) fails the skewness bound.
    #[test]
    fn poisson_sampler_matches_exact_moments_above_knuth_threshold() {
        const SEED: u64 = 42069;
        const N_DRAWS: usize = 200_000;
        let lambda = 40.0_f64;
        let mut rng = Xoshiro256StarStar::from_seed(SEED);
        let draws: Vec<f64> = (0..N_DRAWS)
            .map(|_| f64::from(rng.sample_poisson(lambda)))
            .collect();
        let n = N_DRAWS as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let m2 = draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        let m3 = draws.iter().map(|x| (x - mean).powi(3)).sum::<f64>() / n;
        let skew = m3 / m2.powf(1.5);

        // Standard errors: mean sqrt(40/n) ~ 0.014; var ~ 40 sqrt(2/n) ~ 0.13; skew ~ sqrt(6/n) ~ 0.0055.
        assert!((mean - lambda).abs() < 0.06, "mean={mean}");
        assert!((m2 - lambda).abs() < 0.6, "var={m2}");
        let exact_skew = 1.0 / lambda.sqrt();
        assert!(
            (skew - exact_skew).abs() < 0.025,
            "skew={skew}, exact={exact_skew}"
        );

        // Exact upper tail P(N >= 55) from the Poisson pmf recursion.
        let mut pmf = (-lambda).exp();
        let mut cdf_54 = pmf;
        for k in 1..55 {
            pmf *= lambda / f64::from(k);
            cdf_54 += pmf;
        }
        let exact_tail = 1.0 - cdf_54;
        let emp_tail = draws.iter().filter(|&&x| x >= 55.0).count() as f64 / n;
        let se = (exact_tail * (1.0 - exact_tail) / n).sqrt();
        assert!(
            (emp_tail - exact_tail).abs() < 5.0 * se,
            "tail emp={emp_tail}, exact={exact_tail}"
        );
    }

    #[test]
    fn poisson_sampler_is_deterministic_and_handles_degenerate_rates() {
        let mut a = Xoshiro256StarStar::from_seed(42069);
        let mut b = Xoshiro256StarStar::from_seed(42069);
        for &lambda in &[0.5, 29.9, 30.0, 75.0, 400.0] {
            assert_eq!(a.sample_poisson(lambda), b.sample_poisson(lambda));
        }
        assert_eq!(a.sample_poisson(0.0), 0);
        assert_eq!(a.sample_poisson(f64::NAN), 0);
    }
}
