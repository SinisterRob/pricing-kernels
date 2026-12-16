//! Lee (1988) Table M aggregate insurance charge and savings engine.

use crate::error::PricingError;
use crate::underwriting_risk::AggregateLossDistribution;
use crate::validate::require_positive;
use serde::{Deserialize, Serialize};

/// Maximum relative deviation of the input mean entry ratio from `1.0` accepted by
/// [`TableMEngine::from_discrete_pdf`]; inside this band entry ratios are rescaled so that
/// `E[Y] = 1` holds to machine precision, outside it the input is rejected.
pub const MEAN_ENTRY_RATIO_BAND: f64 = 0.05;

/// Maximum absolute deviation of `sum p_k` from `1.0` accepted before renormalization.
pub const PROBABILITY_SUM_TOL: f64 = 1e-4;

/// Tolerance used when validating Lee's identities on externally supplied rows
/// (`phi(0) = 1`, `psi(r) = phi(r) + r - 1`) in [`TableMEngine::from_rows`] and
/// [`super::TableLEngine::from_rows`].
pub const TABLE_IDENTITY_TOL: f64 = 1e-9;

/// Entry ratios closer than this are merged into a single support point.
pub(crate) const ENTRY_RATIO_MERGE_TOL: f64 = 1e-15;

/// Shared input to the Table M and Table L recurrences. Keep the original
/// order until after normalization, including for repeated entry ratios.
pub(super) struct EntryDistribution {
    pairs: Vec<(f64, f64)>,
    pub mean: f64,
}

impl EntryDistribution {
    pub fn from_pdf(
        ratios: &[f64],
        probabilities: &[f64],
        mismatch: &'static str,
    ) -> Result<Self, PricingError> {
        if ratios.len() != probabilities.len() || ratios.is_empty() {
            return Err(PricingError::DimensionMismatch(mismatch));
        }
        Self::normalize(
            ratios
                .iter()
                .copied()
                .zip(probabilities.iter().copied())
                .collect(),
        )
    }

    fn normalize(mut pairs: Vec<(f64, f64)>) -> Result<Self, PricingError> {
        let mut mass = 0.0;
        let mut mean = 0.0;
        for &(r, p) in &pairs {
            if !r.is_finite() || !p.is_finite() {
                return Err(PricingError::InvalidParameter(
                    "entry ratios and probabilities must be finite",
                ));
            }
            if r < 0.0 || p < 0.0 {
                return Err(PricingError::InvalidParameter(
                    "entry ratios and probabilities must be non-negative",
                ));
            }
            mass += p;
            mean += r * p;
        }
        if (mass - 1.0).abs() > PROBABILITY_SUM_TOL {
            return Err(PricingError::InvalidParameter(
                "probabilities must sum to 1.0",
            ));
        }
        for (_, p) in &mut pairs {
            *p /= mass;
        }
        Ok(Self {
            pairs,
            mean: mean / mass,
        })
    }

    pub fn from_aggregate(
        agg: &AggregateLossDistribution,
        unlimited: Option<f64>,
    ) -> Result<Self, PricingError> {
        // The aggregate constructor already guarantees finite nonnegative bins.
        let mut pairs = Vec::new();
        let mut mass = 0.0;
        for (k, &p) in agg.pmf().iter().enumerate() {
            if p > 0.0 {
                pairs.push((k as f64 * agg.step(), p));
                mass += p;
            }
        }
        if pairs.is_empty() {
            return Err(PricingError::EmptyInput(if unlimited.is_some() {
                "limited aggregate distribution has no positive probability mass"
            } else {
                "aggregate distribution has no positive probability mass"
            }));
        }
        if (mass - 1.0).abs() > 1e-3 {
            return Err(PricingError::InvalidParameter(if unlimited.is_some() {
                "limited aggregate distribution tail truncation exceeds 1e-3; increase grid size"
            } else {
                "aggregate distribution tail truncation exceeds 1e-3; increase grid size"
            }));
        }
        for (_, p) in &mut pairs {
            *p /= mass;
        }
        let base = unlimited.unwrap_or_else(|| pairs.iter().map(|(x, p)| x * p).sum());
        require_positive(
            base,
            "normalized aggregate distribution mean must be positive",
        )?;
        for (x, _) in &mut pairs {
            *x /= base;
        }
        Self::normalize(pairs)
    }

    /// Compute excess from the right and shortfall from the left to avoid
    /// subtracting nearly equal values in the tails.
    pub fn rows(self, scale: f64) -> Vec<TableMRow> {
        let mut pairs = self.pairs;
        for (r, _) in &mut pairs {
            *r /= scale;
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        pairs.dedup_by(|next, prev| {
            if (prev.0 - next.0).abs() <= ENTRY_RATIO_MERGE_TOL {
                prev.1 += next.1;
                true
            } else {
                false
            }
        });
        let mut rows: Vec<_> = pairs
            .iter()
            .map(|&(entry_ratio, _)| TableMRow {
                entry_ratio,
                charge: 0.0,
                savings: 0.0,
            })
            .collect();
        let (mut tail, mut excess) = (0.0, 0.0);
        for (&[(lo, _), (hi, p)], row) in pairs.array_windows().zip(&mut rows).rev() {
            tail += p;
            excess += tail * (hi - lo);
            row.charge = excess;
        }
        let (mut cdf, mut shortfall) = (0.0, 0.0);
        for (&[(lo, p), (hi, _)], row) in pairs.array_windows().zip(rows.iter_mut().skip(1)) {
            cdf += p;
            shortfall += cdf * (hi - lo);
            row.savings = shortfall;
        }
        rows
    }
}

#[derive(Clone, Copy)]
pub(super) enum Payoff {
    Charge { floor: f64 },
    Savings,
}

/// Interpolate the requested payoff directly. Recovering a small shortfall
/// from charge + r - 1 (or a small excess from charge - LER) loses precision.
pub(super) fn interpolate<T>(
    rows: &[T],
    r: f64,
    payoff: Payoff,
    point: impl Fn(&T) -> (f64, f64),
) -> f64 {
    if !r.is_finite() {
        return f64::NAN;
    }
    let r = r.max(0.0);
    let (left, right) = rows.split_at(rows.partition_point(|row| point(row).0 < r));
    match (left.last().map(&point), right.first().map(point)) {
        (_, Some((x, value))) if x == r => value,
        (Some((x0, y0)), Some((x1, y1))) => {
            let width = x1 - x0;
            ((x1 - r) / width) * y0 + ((r - x0) / width) * y1
        }
        (None, Some((first, value))) => match payoff {
            Payoff::Charge { .. } => value + (first - r),
            Payoff::Savings => 0.0,
        },
        (Some((last, value)), None) => match payoff {
            Payoff::Charge { floor } => floor,
            Payoff::Savings => value + (r - last),
        },
        (None, None) => 0.0,
    }
}

/// Discrete Table M aggregate distribution row.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TableMRow {
    /// Entry ratio `r = Loss / ExpectedLoss`.
    pub entry_ratio: f64,
    /// Insurance charge `phi(r) = E[max(0, Y - r)]`.
    pub charge: f64,
    /// Insurance savings `psi(r) = phi(r) + r - 1 = E[max(0, r - Y)]`.
    pub savings: f64,
}

/// Table M aggregate loss charge engine based on Lee (1988) PCAS.
///
/// Rows are private so the sorted, non-empty grid invariant required by the binary-search
/// evaluator cannot be broken; use [`TableMEngine::rows`] for read access. Deserialization is
/// validated through [`TableMEngine::from_rows`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TableMEngineRaw")]
pub struct TableMEngine {
    rows: Vec<TableMRow>,
}

#[derive(Deserialize)]
struct TableMEngineRaw {
    rows: Vec<TableMRow>,
}

impl TryFrom<TableMEngineRaw> for TableMEngine {
    type Error = PricingError;
    fn try_from(raw: TableMEngineRaw) -> Result<Self, Self::Error> {
        Self::from_rows(raw.rows)
    }
}

impl TableMEngine {
    /// Sorted (strictly increasing entry ratio), non-empty grid of Table M rows.
    #[inline]
    pub fn rows(&self) -> &[TableMRow] {
        &self.rows
    }

    /// Build Table M from pre-computed rows, validating that the grid is non-empty, finite,
    /// strictly increasing in entry ratio, has non-negative non-increasing charges, and satisfies
    /// `phi(0) = 1` and `psi(r) = phi(r) + r - 1` within [`TABLE_IDENTITY_TOL`].
    pub fn from_rows(rows: Vec<TableMRow>) -> Result<Self, PricingError> {
        let Some(first) = rows.first() else {
            return Err(PricingError::EmptyInput("Table M rows must be non-empty"));
        };
        // phi(0) = phi(r_0) + r_0 because F(r) = 0 below the first support point.
        if (first.charge + first.entry_ratio - 1.0).abs() > TABLE_IDENTITY_TOL {
            return Err(PricingError::InvalidParameter(
                "Table M rows violate phi(0) = 1 (mean entry ratio must be 1)",
            ));
        }
        let mut prev: Option<&TableMRow> = None;
        for row in &rows {
            if !row.entry_ratio.is_finite()
                || !row.charge.is_finite()
                || !row.savings.is_finite()
                || !(row.entry_ratio >= 0.0)
                || !(row.charge >= 0.0)
                || !(row.savings >= 0.0)
            {
                return Err(PricingError::InvalidParameter(
                    "Table M rows must be finite and non-negative",
                ));
            }
            if (row.savings - (row.charge + row.entry_ratio - 1.0)).abs() > TABLE_IDENTITY_TOL {
                return Err(PricingError::InvalidParameter(
                    "Table M rows violate psi(r) = phi(r) + r - 1",
                ));
            }
            if let Some(p) = prev
                && (!(row.entry_ratio > p.entry_ratio) || row.charge > p.charge)
            {
                return Err(PricingError::InvalidParameter(
                    "Table M rows must be strictly increasing in entry ratio with non-increasing charge",
                ));
            }
            prev = Some(row);
        }
        Ok(Self { rows })
    }

    /// Build Table M directly from a discrete probability distribution of entry ratios `(y_k, p_k)`.
    ///
    /// Automatically sorts entry ratios in ascending order and merges duplicates.
    ///
    /// Normalization: probabilities must sum to `1` within [`PROBABILITY_SUM_TOL`] and are
    /// renormalized to sum exactly to `1`; the mean entry ratio must lie within
    /// [`MEAN_ENTRY_RATIO_BAND`] of `1`, and entry ratios are then **rescaled** to `y_k / E[Y]`
    /// so that `E[Y] = 1` exactly (to rounding). Inputs outside either band are rejected.
    ///
    /// Enforces Lee's fundamental relations: `phi(0) = 1`,
    /// `d(phi)/dr = -(1 - F(r)) <= 0` (monotonically non-increasing and convex) and
    /// `psi(r) = phi(r) + r - 1` (both `phi` and `psi` are computed directly by
    /// cancellation-free recurrences, so the identity holds to rounding).
    pub fn from_discrete_pdf(
        entry_ratios: &[f64],
        probabilities: &[f64],
    ) -> Result<Self, PricingError> {
        Self::from_distribution(EntryDistribution::from_pdf(
            entry_ratios,
            probabilities,
            "entry ratios and probabilities must have matching non-empty length",
        )?)
    }

    fn from_distribution(pdf: EntryDistribution) -> Result<Self, PricingError> {
        let mean = pdf.mean;
        if !mean.is_finite() || (mean - 1.0).abs() > MEAN_ENTRY_RATIO_BAND {
            return Err(PricingError::InvalidParameter(
                "mean entry ratio must be within MEAN_ENTRY_RATIO_BAND of 1.0",
            ));
        }
        Ok(Self {
            rows: pdf.rows(mean),
        })
    }

    /// Build Table M directly from a discrete [`AggregateLossDistribution`] produced by
    /// Panjer recursion, FFT convolution, or Cat ELT aggregation.
    ///
    /// Retains strictly positive probability masses, renormalizes them to sum to `1` (tail
    /// truncation up to `1e-3` is tolerated), and normalizes each grid point `x_k = k * agg.step()`
    /// into entry ratio `r_k = x_k / m`, where `m = sum_k x_k p_k / sum_k p_k` is the mean of the
    /// **renormalized retained pmf** (not `agg.mean()`, which is only checked to be finite and
    /// positive), so that `E[r] = 1` and `phi(0) = 1` hold exactly.
    pub fn from_aggregate(agg: &AggregateLossDistribution) -> Result<Self, PricingError> {
        require_positive(
            agg.mean(),
            "aggregate distribution mean must be finite and positive to normalize entry ratios",
        )?;
        Self::from_distribution(EntryDistribution::from_aggregate(agg, None)?)
    }

    /// Evaluates insurance charge `phi(r)` at any entry ratio `r >= 0` using exact piecewise-linear
    /// evaluation for discrete distributions (values `r <= 0` evaluate at `r = 0`).
    ///
    /// For `0 <= r < rows[0].entry_ratio`, `P(Y >= rows[0].entry_ratio) = 1`, so
    /// `phi'(r) = -1` and `phi(r) = rows[0].charge + (rows[0].entry_ratio - r)`.
    pub fn charge_at(&self, r: f64) -> f64 {
        interpolate(&self.rows, r, Payoff::Charge { floor: 0.0 }, |row| {
            (row.entry_ratio, row.charge)
        })
    }

    /// Evaluates insurance savings `psi(r) = E[(r - Y)+]` directly on the savings grid.
    pub fn savings_at(&self, r: f64) -> f64 {
        interpolate(&self.rows, r, Payoff::Savings, |row| {
            (row.entry_ratio, row.savings)
        })
    }
}
