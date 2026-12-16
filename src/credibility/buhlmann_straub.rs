//! Non-parametric Bühlmann–Straub (1970) empirical Bayes credibility for heterogeneous risk groups.

use super::hachemeister::{HachemeisterResult, hachemeister_credibility};
use crate::error::PricingError;
use serde::{Deserialize, Serialize};

/// Single risk group's longitudinal experience for credibility modeling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CredibilityGroup {
    /// Optional human-readable label (e.g., state, class code, or account name).
    pub label: Option<String>,
    /// Per-period loss rates, loss ratios, or pure premiums `X_{ij}`.
    pub losses: Vec<f64>,
    /// Per-period strictly positive exposures or weights `P_{ij}`.
    pub weights: Vec<f64>,
    /// Optional time coordinates `t_{ij}` for Hachemeister regression credibility
    /// (defaults to `1.0, 2.0, ..., n_i` if omitted).
    pub times: Option<Vec<f64>>,
}

/// Typed multi-group experience panel for Bühlmann–Straub and Hachemeister credibility.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CredibilityPanel {
    groups: Vec<CredibilityGroup>,
}

impl CredibilityPanel {
    /// Create an empty [`CredibilityPanel`].
    pub const fn new() -> Self {
        Self { groups: Vec::new() }
    }

    /// Append a validated risk group with matching `losses` and strictly positive `weights`.
    pub fn add_group(
        &mut self,
        label: impl Into<String>,
        losses: Vec<f64>,
        weights: Vec<f64>,
    ) -> Result<&mut Self, PricingError> {
        if losses.is_empty() || losses.len() != weights.len() {
            return Err(PricingError::DimensionMismatch(
                "group losses and weights must be non-empty and have matching lengths",
            ));
        }
        for (&x, &p) in losses.iter().zip(weights.iter()) {
            if !x.is_finite() || !p.is_finite() {
                return Err(PricingError::InvalidParameter(
                    "group losses and weights must be finite",
                ));
            }
            if !(p > 0.0) {
                return Err(PricingError::NonPositiveValue(
                    "group weights must be strictly positive",
                ));
            }
        }
        self.groups.push(CredibilityGroup {
            label: Some(label.into()),
            losses,
            weights,
            times: None,
        });
        Ok(self)
    }

    /// Append a validated risk group with explicit time coordinates for Hachemeister trend credibility.
    pub fn add_trend_group(
        &mut self,
        label: impl Into<String>,
        times: Vec<f64>,
        losses: Vec<f64>,
        weights: Vec<f64>,
    ) -> Result<&mut Self, PricingError> {
        if losses.is_empty() || losses.len() != weights.len() || losses.len() != times.len() {
            return Err(PricingError::DimensionMismatch(
                "group times, losses, and weights must be non-empty and have matching lengths",
            ));
        }
        for ((&t, &x), &p) in times.iter().zip(losses.iter()).zip(weights.iter()) {
            if !t.is_finite() || !x.is_finite() || !p.is_finite() {
                return Err(PricingError::InvalidParameter(
                    "group times, losses, and weights must be finite",
                ));
            }
            if !(p > 0.0) {
                return Err(PricingError::NonPositiveValue(
                    "group weights must be strictly positive",
                ));
            }
        }
        self.groups.push(CredibilityGroup {
            label: Some(label.into()),
            losses,
            weights,
            times: Some(times),
        });
        Ok(self)
    }

    /// Number of risk groups in the panel.
    #[inline]
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    /// Returns `true` if the panel has no groups.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// Slice of underlying [`CredibilityGroup`] records.
    #[inline]
    pub fn groups(&self) -> &[CredibilityGroup] {
        &self.groups
    }

    /// Fit non-parametric Bühlmann–Straub credibility across all groups in this panel.
    pub fn fit_buhlmann_straub(&self) -> Result<BuhlmannStraubResult, PricingError> {
        let loss_slices: Vec<&[f64]> = self.groups.iter().map(|g| g.losses.as_slice()).collect();
        let weight_slices: Vec<&[f64]> = self.groups.iter().map(|g| g.weights.as_slice()).collect();
        buhlmann_straub(&loss_slices, &weight_slices)
    }

    /// Fit Hachemeister (1975) regression trend credibility across all groups in this panel.
    ///
    /// Groups without explicit `times` use sequential periods `1.0, 2.0, ..., n_i`.
    pub fn fit_hachemeister(&self) -> Result<HachemeisterResult, PricingError> {
        let owned_times: Vec<Vec<f64>> = self
            .groups
            .iter()
            .map(|g| {
                g.times
                    .clone()
                    .unwrap_or_else(|| (1..=g.losses.len()).map(|t| t as f64).collect())
            })
            .collect();
        let time_slices: Vec<&[f64]> = owned_times.iter().map(Vec::as_slice).collect();
        let loss_slices: Vec<&[f64]> = self.groups.iter().map(|g| g.losses.as_slice()).collect();
        let weight_slices: Vec<&[f64]> = self.groups.iter().map(|g| g.weights.as_slice()).collect();
        hachemeister_credibility(&time_slices, &loss_slices, &weight_slices)
    }
}

/// Result of non-parametric Bühlmann-Straub credibility estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuhlmannStraubResult {
    /// Credibility parameter `K = s^2 / a = EPV / VHM` (`+inf` when `VHM = 0`, i.e. no
    /// credibility). Serialized as JSON `null` when infinite, since JSON has no infinity.
    #[serde(with = "pos_inf_as_null")]
    pub k: f64,
    /// Expected value of process variance (`s^2` or EPV).
    pub epv: f64,
    /// Variance of hypothetical means (`a` or VHM).
    pub vhm: f64,
    /// Collective overall grand mean (`mu`), credibility-weighted when `VHM > 0`.
    pub grand_mean: f64,
    /// Credibility weights `Z_i = P_i / (P_i + K)` for each group/risk.
    pub credibilities: Vec<f64>,
    /// Blended credibility estimates for each group: `Z_i * X_bar_i + (1 - Z_i) * mu`.
    pub blended_estimates: Vec<f64>,
}

// Each contribution to the between-group normalizer is w_i (1 - w_i/W).
// When one group dominates, compute its complement directly. There can
// be at most one such group, so the extra scan keeps the work linear.
pub(super) fn exposure_contrasts(
    weights: impl Iterator<Item = f64> + Clone,
    total: f64,
) -> impl Iterator<Item = f64> {
    weights.clone().enumerate().map(move |(i, w)| {
        let share = w / total;
        if share > 0.5 {
            let others: f64 = weights
                .clone()
                .enumerate()
                .filter_map(|(j, v)| (i != j).then_some(v))
                .sum();
            share * others
        } else {
            w * (1.0 - share)
        }
    })
}

/// Computes Bühlmann-Straub credibility for heterogeneous risk groups with non-uniform exposures.
///
/// Ref: Bühlmann & Straub (1970) / Klugman, Panjer & Willmot / CAS Exam 8 syllabus.
///
/// - `groups_losses`: Slice of per-period loss rates / loss ratios `X_{ij}` for each group `i`.
/// - `groups_weights`: Slice of strictly positive exposures / weights `P_{ij}` for each observation.
pub fn buhlmann_straub(
    groups_losses: &[&[f64]],
    groups_weights: &[&[f64]],
) -> Result<BuhlmannStraubResult, PricingError> {
    let n_groups = groups_losses.len();
    if n_groups < 2 {
        return Err(PricingError::InvalidParameter(
            "at least 2 groups required for Bühlmann-Straub",
        ));
    }
    if groups_weights.len() != n_groups {
        return Err(PricingError::DimensionMismatch(
            "weights slice length != groups length",
        ));
    }

    let groups = groups_losses
        .iter()
        .copied()
        .zip(groups_weights.iter().copied());
    let mut df = 0usize;
    let mut scale = 0.0_f64;
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for (losses, weights) in groups.clone() {
        if losses.len() != weights.len() || losses.is_empty() {
            return Err(PricingError::DimensionMismatch(
                "each group must have non-empty matching losses and weights",
            ));
        }
        df = df
            .checked_add(losses.len() - 1)
            .ok_or(PricingError::OutOfBounds(
                "Bühlmann-Straub degrees of freedom overflow",
            ))?;
        for (&x, &w) in losses.iter().zip(weights) {
            if !x.is_finite() || !w.is_finite() {
                return Err(PricingError::InvalidParameter(
                    "losses and weights must be finite",
                ));
            }
            if w <= 0.0 {
                return Err(PricingError::NonPositiveValue(
                    "weights must be strictly positive",
                ));
            }
            scale = scale.max(w);
            low = low.min(x);
            high = high.max(x);
        }
    }
    if df == 0 {
        return Err(PricingError::InvalidParameter(
            "total observations must exceed number of groups",
        ));
    }

    // Center nearby rates before averaging. A large common level can otherwise
    // round away half a spacing and double the measured process variance.
    let origin = if low > high * 0.5 || high < low * 0.5 {
        low.midpoint(high)
    } else {
        0.0
    };
    // Only change loss units when a squared residual or its sum risks going
    // out of range. Keep ordinary fits in their original units.
    let max_rate = low.abs().max(high.abs());
    let max_safe = (f64::MAX / (df as f64 + n_groups as f64)).sqrt() * 0.5;
    let unit = if max_rate > 0.0 && !(f64::MIN_POSITIVE.sqrt()..=max_safe).contains(&max_rate) {
        max_rate
    } else {
        1.0
    };
    let centered = |x: f64| (x - origin) / unit;

    // Scale all exposures together. EPV and K have exposure units, VHM and Z do not.
    let mut summaries = Vec::with_capacity(n_groups);
    let mut within = 0.0;
    for (losses, weights) in groups {
        let mut weight = 0.0;
        let mut weighted = 0.0;
        for (&x, &w) in losses.iter().zip(weights) {
            let p = w / scale;
            if p == 0.0 {
                return Err(PricingError::OutOfBounds("exposure ratio underflow"));
            }
            weight += p;
            weighted += p * centered(x);
        }
        let mean = weighted / weight;
        summaries.push((weight, mean));
        for (&x, &w) in losses.iter().zip(weights) {
            let residual = centered(x) - mean;
            within += (w / scale) * residual * residual;
        }
    }
    let process = within / df as f64;
    let epv = process * unit * scale * unit;
    let weights = summaries.iter().map(|&(w, _)| w);
    let total = weights.clone().sum::<f64>();
    let collective = summaries.iter().map(|&(w, x)| w * x).sum::<f64>() / total;
    let c: f64 = exposure_contrasts(weights, total).sum();
    let between = summaries
        .iter()
        .map(|&(w, x)| {
            let diff = x - collective;
            w * diff * diff
        })
        .sum::<f64>();
    let raw_vhm = (between - (n_groups - 1) as f64 * process) / c;
    let vhm = raw_vhm.max(0.0) * unit * unit;
    if c <= 0.0
        || !raw_vhm.is_finite()
        || !epv.is_finite()
        || !vhm.is_finite()
        || (raw_vhm > 0.0 && vhm == 0.0)
        || (process > 0.0 && epv == 0.0)
    {
        return Err(PricingError::OutOfBounds(
            "Bühlmann-Straub variance outside floating-point range",
        ));
    }
    let mut credibilities = vec![0.0; n_groups];
    let (k, mean) = if vhm == 0.0 {
        (f64::INFINITY, collective)
    } else {
        let scaled_k = process / raw_vhm;
        let k = scaled_k * scale;
        if !k.is_finite() || (process > 0.0 && k == 0.0) {
            return Err(PricingError::OutOfBounds(
                "Bühlmann-Straub K outside floating-point range",
            ));
        }
        let mut sum_z = 0.0;
        let mut sum_zx = 0.0;
        for (z, &(w, x)) in credibilities.iter_mut().zip(&summaries) {
            *z = w / (w + scaled_k);
            sum_z += *z;
            sum_zx += *z * x;
        }
        (k, sum_zx / sum_z)
    };
    let mu = origin + unit * mean;
    let blended_estimates: Vec<_> = summaries
        .iter()
        .zip(&credibilities)
        .map(|(&(_, x), &z)| origin + unit * (z * x + (1.0 - z) * mean))
        .collect();
    if !mu.is_finite() || blended_estimates.iter().any(|x| !x.is_finite()) {
        return Err(PricingError::OutOfBounds(
            "Bühlmann-Straub estimate outside floating-point range",
        ));
    }

    Ok(BuhlmannStraubResult {
        k,
        epv,
        vhm,
        grand_mean: mu,
        credibilities,
        blended_estimates,
    })
}

/// Serde adapter for a non-negative `f64` that may be `+inf`: written as `null` when
/// infinite (JSON cannot represent infinity) and read back from `null` as `+inf`.
mod pos_inf_as_null {
    use serde::{Deserialize, Deserializer, Serializer};

    #[allow(clippy::trivially_copy_pass_by_ref)] // signature required by `serde(with)`
    pub(super) fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if value.is_infinite() && value.is_sign_positive() {
            serializer.serialize_none()
        } else if value.is_finite() {
            serializer.serialize_some(value)
        } else {
            Err(serde::ser::Error::custom(
                "BuhlmannStraubResult.k must be finite or +inf",
            ))
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::INFINITY))
    }
}
