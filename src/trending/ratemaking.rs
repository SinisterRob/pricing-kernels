//! Overall rate-level indication, underwriting profit & contingency loads
//! (Myers–Cohn 1987 and ROE-implied), extension-of-exposures premium trending,
//! and constrained rate-capping off-balance iteration (Werner & Modlin *Basic Ratemaking*).

use crate::error::PricingError;
use crate::numerics::compensated_sum;
use crate::validate::{
    require_finite, require_non_negative, require_positive, require_unit_interval,
};
use actuarial_core::optimize::brent_root;
use serde::{Deserialize, Serialize};

// ===========================================================================
// 2.1 Pure Premium & Loss Ratio Rate-Level Indications
// ===========================================================================

/// Output of [`pure_premium_indication`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PurePremiumIndicationResult {
    /// Permissible Loss Ratio `PLR = 1 - V - Q_T`.
    pub permissible_loss_ratio: f64,
    /// Indicated average rate per exposure `R_I = (L_bar + E_F) / (1 - V - Q_T)`.
    pub indicated_rate: f64,
    /// Indicated overall rate change `Δ_PP = R_I / P_C - 1`.
    pub indicated_change: f64,
}

/// Pure Premium Method overall rate-level indication (Werner & Modlin, Ch. 8).
///
/// * `projected_loss_per_exposure` — `L_bar >= 0`.
/// * `fixed_expense_per_exposure` — `E_F >= 0`.
/// * `variable_expense_ratio` — `V in [0, 1)`.
/// * `profit_and_contingencies` — `Q_T` with `1 - V - Q_T > 0`.
/// * `current_average_rate` — `P_C > 0`.
pub fn pure_premium_indication(
    projected_loss_per_exposure: f64,
    fixed_expense_per_exposure: f64,
    variable_expense_ratio: f64,
    profit_and_contingencies: f64,
    current_average_rate: f64,
) -> Result<PurePremiumIndicationResult, PricingError> {
    require_non_negative(
        projected_loss_per_exposure,
        "projected_loss_per_exposure must be finite >= 0",
    )?;
    require_non_negative(
        fixed_expense_per_exposure,
        "fixed_expense_per_exposure must be finite >= 0",
    )?;
    require_unit_interval(
        variable_expense_ratio,
        "variable_expense_ratio must be in [0, 1)",
    )?;
    if !(variable_expense_ratio < 1.0) {
        return Err(PricingError::InvalidParameter(
            "variable_expense_ratio must be < 1.0",
        ));
    }
    require_finite(
        profit_and_contingencies,
        "profit_and_contingencies must be finite",
    )?;
    require_positive(current_average_rate, "current_average_rate must be > 0")?;

    let plr = 1.0 - variable_expense_ratio - profit_and_contingencies;
    require_positive(plr, "permissible loss ratio (1 - V - Q_T) must be > 0")?;

    let indicated_rate = (projected_loss_per_exposure + fixed_expense_per_exposure) / plr;
    let indicated_change = indicated_rate / current_average_rate - 1.0;

    Ok(PurePremiumIndicationResult {
        permissible_loss_ratio: plr,
        indicated_rate,
        indicated_change,
    })
}

/// Output of [`loss_ratio_indication`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LossRatioIndicationResult {
    /// Permissible Loss Ratio `PLR = 1 - V - Q_T`.
    pub permissible_loss_ratio: f64,
    /// Indicated overall rate change `Δ_LR = (L_R + F) / (1 - V - Q_T) - 1`.
    pub indicated_change: f64,
}

/// Loss Ratio Method overall rate-level indication (Werner & Modlin, Ch. 8).
pub fn loss_ratio_indication(
    projected_loss_ratio: f64,
    fixed_expense_ratio: f64,
    variable_expense_ratio: f64,
    profit_and_contingencies: f64,
) -> Result<LossRatioIndicationResult, PricingError> {
    require_non_negative(
        projected_loss_ratio,
        "projected_loss_ratio must be finite >= 0",
    )?;
    require_non_negative(
        fixed_expense_ratio,
        "fixed_expense_ratio must be finite >= 0",
    )?;
    require_unit_interval(
        variable_expense_ratio,
        "variable_expense_ratio must be in [0, 1)",
    )?;
    if !(variable_expense_ratio < 1.0) {
        return Err(PricingError::InvalidParameter(
            "variable_expense_ratio must be < 1.0",
        ));
    }
    require_finite(
        profit_and_contingencies,
        "profit_and_contingencies must be finite",
    )?;

    let plr = 1.0 - variable_expense_ratio - profit_and_contingencies;
    require_positive(plr, "permissible loss ratio (1 - V - Q_T) must be > 0")?;

    let indicated_change = (projected_loss_ratio + fixed_expense_ratio) / plr - 1.0;
    Ok(LossRatioIndicationResult {
        permissible_loss_ratio: plr,
        indicated_change,
    })
}

// ===========================================================================
// 2.2 Underwriting Profit & Contingency Provision (Myers–Cohn & ROE-Implied)
// ===========================================================================

/// Specification for the Myers–Cohn (1987) discounted cash-flow underwriting
/// profit model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MyersCohnSpec {
    /// Total expected nominal losses `L > 0`.
    pub expected_losses: f64,
    /// Loss payout fractions `w_t >= 0` for periods `t = 1..=T` (must sum to `1.0`).
    pub loss_payout_pattern: Vec<f64>,
    /// Nominal underwriting expenses `E >= 0` paid at `t = 0` (or discounted via `pv_expenses`).
    pub expected_expenses: f64,
    /// Optional present value of expenses `PV(E)` (defaults to `expected_expenses` paid at `t = 0`).
    pub pv_expenses: Option<f64>,
    /// Surplus balance `S_{t-1} >= 0` held at the start of each period `t = 1..=T`.
    pub surplus_schedule: Vec<f64>,
    /// Risk-free interest rate `r_f > -1.0`.
    pub risk_free_rate: f64,
    /// Risk-adjusted loss discount rate `r_L = r_f + β_L (r_m - r_f) > -1.0`.
    pub loss_discount_rate: f64,
    /// Corporate federal income tax rate `τ ∈ [0, 1)`.
    pub tax_rate: f64,
    /// Timing `t_tax >= 0` (in periods) when underwriting profit tax `τ(P - L - E)` is paid
    /// (default `1.0`). The premium and expense components of this tax are discounted at
    /// `r_f`; the loss component (tax shield `τ L`) at `r_L` (Myers & Cohn 1987).
    pub uw_tax_time: f64,
}

/// Output of [`myers_cohn_profit_load`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MyersCohnResult {
    /// Present value of losses `PV(L)` discounted at `r_L`.
    pub pv_losses: f64,
    /// Present value of underwriting expenses `PV(E)`.
    pub pv_expenses: f64,
    /// Present value of investment-income tax on surplus `PV(IBT)`.
    pub pv_investment_balance_tax: f64,
    /// Present value of underwriting profit tax
    /// `PV(UWPT) = τ [P / (1 + r_f)^{t_tax} - L / (1 + r_L)^{t_tax} - E / (1 + r_f)^{t_tax}]`.
    pub pv_underwriting_profit_tax: f64,
    /// Fair Myers–Cohn premium `P`.
    pub fair_premium: f64,
    /// Implied underwriting profit provision `Q_T = 1 - (L + E) / P`.
    pub profit_provision: f64,
}

/// Solve the Myers–Cohn (1987) discounted cash-flow model for fair premium `P`
/// and implied underwriting profit provision `Q_T = 1 - (L + E) / P`.
///
/// Uses the closed-form linear balance equation
/// `P = PV(L) + PV(E) + PV(IBT) + PV(UWPT)` with
/// `PV(UWPT) = τ [P / (1 + r_f)^{t_tax} - L / (1 + r_L)^{t_tax} - E / (1 + r_f)^{t_tax}]`,
/// i.e. `P = [PV(L) + PV(E) + PV(IBT) - τ L d_L - τ E d_f] / (1 - τ d_f)` with
/// `d_f = (1 + r_f)^{-t_tax}`, `d_L = (1 + r_L)^{-t_tax}`.
///
/// Convention (Myers & Cohn 1987; Robbin, *The Underwriting Profit Provision*, CAS Exam 9
/// study note, Myers–Cohn section): each cash flow is discounted at a rate reflecting its risk.
/// Premium and expense flows (and their tax effects) are treated as riskless and discounted at
/// `r_f`; losses **and the loss-related tax shield** `τ L` carry the systematic risk of losses
/// and are discounted at the risk-adjusted rate `r_L`. Investment-income tax on surplus is
/// discounted at `r_f`. With `r_L = r_f` this reduces to discounting the whole underwriting
/// tax `τ (P - L - E)` at `r_f`.
pub fn myers_cohn_profit_load(spec: &MyersCohnSpec) -> Result<MyersCohnResult, PricingError> {
    let t_len = spec.loss_payout_pattern.len();
    if t_len == 0 {
        return Err(PricingError::EmptyInput(
            "loss_payout_pattern must not be empty",
        ));
    }
    if spec.surplus_schedule.len() != t_len {
        return Err(PricingError::DimensionMismatch(
            "surplus_schedule length must match loss_payout_pattern",
        ));
    }
    require_positive(spec.expected_losses, "expected_losses must be > 0")?;
    require_non_negative(spec.expected_expenses, "expected_expenses must be >= 0")?;
    require_non_negative(spec.uw_tax_time, "uw_tax_time must be >= 0")?;
    require_unit_interval(spec.tax_rate, "tax_rate must be in [0, 1)")?;
    if !(spec.tax_rate < 1.0) {
        return Err(PricingError::InvalidParameter("tax_rate must be < 1.0"));
    }
    if !spec.risk_free_rate.is_finite() || !(spec.risk_free_rate > -1.0) {
        return Err(PricingError::InvalidParameter(
            "risk_free_rate must be finite and > -1.0",
        ));
    }
    if !spec.loss_discount_rate.is_finite() || !(spec.loss_discount_rate > -1.0) {
        return Err(PricingError::InvalidParameter(
            "loss_discount_rate must be finite and > -1.0",
        ));
    }

    let mut w_sum = 0.0;
    let mut pv_losses = 0.0;
    let mut pv_ibt = 0.0;
    for (idx, (&w, &s)) in spec
        .loss_payout_pattern
        .iter()
        .zip(spec.surplus_schedule.iter())
        .enumerate()
    {
        require_non_negative(w, "payout weight must be >= 0")?;
        require_non_negative(s, "surplus balance must be >= 0")?;
        let t = (idx + 1) as i32;
        w_sum += w;
        pv_losses += spec.expected_losses * w / (1.0 + spec.loss_discount_rate).powi(t);
        pv_ibt += spec.tax_rate * spec.risk_free_rate * s / (1.0 + spec.risk_free_rate).powi(t);
    }
    if (w_sum - 1.0).abs() > 1e-6 {
        return Err(PricingError::InvalidParameter(
            "loss_payout_pattern weights must sum to 1.0",
        ));
    }

    let pv_expenses = match spec.pv_expenses {
        Some(v) => {
            require_non_negative(v, "pv_expenses must be >= 0")?;
            v
        }
        None => spec.expected_expenses,
    };

    // Premium/expense tax flows at r_f; loss tax shield at the risk-adjusted r_L.
    let tax_disc = spec.tax_rate / (1.0 + spec.risk_free_rate).powf(spec.uw_tax_time);
    let loss_tax_disc = spec.tax_rate / (1.0 + spec.loss_discount_rate).powf(spec.uw_tax_time);
    let denom = 1.0 - tax_disc;
    require_positive(denom, "1 - tax_rate / (1 + r_f)^t_tax must be > 0")?;

    let tax_shield = loss_tax_disc * spec.expected_losses + tax_disc * spec.expected_expenses;
    let nom_outflow = spec.expected_losses + spec.expected_expenses;
    let fair_premium = (pv_losses + pv_expenses + pv_ibt - tax_shield) / denom;
    require_positive(fair_premium, "fair_premium must be > 0")?;

    let pv_uwpt = tax_disc * fair_premium - tax_shield;
    let profit_provision = 1.0 - nom_outflow / fair_premium;

    Ok(MyersCohnResult {
        pv_losses,
        pv_expenses,
        pv_investment_balance_tax: pv_ibt,
        pv_underwriting_profit_tax: pv_uwpt,
        fair_premium,
        profit_provision,
    })
}

/// Output of [`roe_implied_profit_load`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoeProfitLoadResult {
    /// After-tax investment yield `y_AT = y_pre * (1 - τ)`.
    pub after_tax_yield: f64,
    /// Implied underwriting profit & contingency provision `Q_T`.
    pub profit_provision: f64,
}

/// ROE / IRR-implied underwriting profit & contingency provision:
/// `Q_T = (k_S * (ROE* - y_AT) - k_R * y_AT) / (1 - τ)`.
pub fn roe_implied_profit_load(
    target_roe: f64,
    pretax_investment_yield: f64,
    tax_rate: f64,
    surplus_to_premium: f64,
    reserves_to_premium: f64,
) -> Result<RoeProfitLoadResult, PricingError> {
    require_finite(target_roe, "target_roe must be finite")?;
    require_finite(
        pretax_investment_yield,
        "pretax_investment_yield must be finite",
    )?;
    require_unit_interval(tax_rate, "tax_rate must be in [0, 1)")?;
    if !(tax_rate < 1.0) {
        return Err(PricingError::InvalidParameter("tax_rate must be < 1.0"));
    }
    require_positive(surplus_to_premium, "surplus_to_premium must be > 0")?;
    require_non_negative(reserves_to_premium, "reserves_to_premium must be >= 0")?;

    let y_at = pretax_investment_yield * (1.0 - tax_rate);
    let q_t =
        (surplus_to_premium * (target_roe - y_at) - reserves_to_premium * y_at) / (1.0 - tax_rate);

    Ok(RoeProfitLoadResult {
        after_tax_yield: y_at,
        profit_provision: q_t,
    })
}

// ===========================================================================
// 2.3 Extension of Exposures & Two-Step Premium Trend (AWP Drift)
// ===========================================================================

/// Exact on-level earned premium via Extension of Exposures:
/// `OLEP = Σ_i exposures[i] * current_manual_rates[i]`.
pub fn extension_of_exposures_olep(
    exposures: &[f64],
    current_manual_rates: &[f64],
) -> Result<f64, PricingError> {
    if exposures.is_empty() {
        return Err(PricingError::EmptyInput("exposures must not be empty"));
    }
    if exposures.len() != current_manual_rates.len() {
        return Err(PricingError::DimensionMismatch(
            "exposures and current_manual_rates must have equal length",
        ));
    }
    let mut olep = 0.0;
    for (&e, &r) in exposures.iter().zip(current_manual_rates.iter()) {
        require_non_negative(e, "exposure must be >= 0")?;
        require_non_negative(r, "current_manual_rate must be >= 0")?;
        olep += e * r;
    }
    Ok(olep)
}

/// Output of [`two_step_premium_trend`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PremiumTrendResult {
    /// Fitted annual exponential drift rate `exp(b) - 1` from log-linear AWP regression.
    pub fitted_annual_drift: f64,
    /// Historical trend factor `(1 + g_past)^Δt_1`.
    pub past_trend_factor: f64,
    /// Prospective trend factor `(1 + g_fut)^Δt_2`.
    pub future_trend_factor: f64,
    /// Combined two-step premium trend factor.
    pub combined_trend_factor: f64,
}

/// Fit log-linear average-written-premium (AWP) drift `ln(AWP_t) = a + b * t`
/// and compute the two-step premium trend factor
/// `(1 + g_past)^dt_past * (1 + g_fut)^dt_future`.
///
/// If `prospective_drift_override` is `None`, the fitted annual drift is used
/// for both steps.
pub fn two_step_premium_trend(
    times: &[f64],
    on_level_awp: &[f64],
    dt_past: f64,
    dt_future: f64,
    prospective_drift_override: Option<f64>,
) -> Result<PremiumTrendResult, PricingError> {
    let n = times.len();
    if n < 2 {
        return Err(PricingError::InvalidParameter(
            "at least 2 AWP observations are required to fit premium drift",
        ));
    }
    if on_level_awp.len() != n {
        return Err(PricingError::DimensionMismatch(
            "times and on_level_awp must have equal length",
        ));
    }
    require_finite(dt_past, "dt_past must be finite")?;
    require_finite(dt_future, "dt_future must be finite")?;

    let mut mean_t = 0.0;
    let mut mean_y = 0.0;
    let mut ys = Vec::with_capacity(n);
    for (&t, &awp) in times.iter().zip(on_level_awp.iter()) {
        require_finite(t, "time value must be finite")?;
        require_positive(awp, "on_level_awp must be > 0")?;
        let y = awp.ln();
        ys.push(y);
        mean_t += t;
        mean_y += y;
    }
    mean_t /= n as f64;
    mean_y /= n as f64;

    let mut s_tt = 0.0;
    let mut s_ty = 0.0;
    for (&t, &y) in times.iter().zip(ys.iter()) {
        let dt = t - mean_t;
        s_tt += dt * dt;
        s_ty += dt * (y - mean_y);
    }
    require_positive(s_tt, "times must have non-zero variance")?;

    let slope = s_ty / s_tt;
    let fitted_annual_drift = slope.exp_m1();
    let g_fut = match prospective_drift_override {
        Some(g) => {
            if !g.is_finite() || !(g > -1.0) {
                return Err(PricingError::InvalidParameter(
                    "prospective_drift_override must be finite and > -1.0",
                ));
            }
            g
        }
        None => fitted_annual_drift,
    };

    let past_trend_factor = (1.0 + fitted_annual_drift).powf(dt_past);
    let future_trend_factor = (1.0 + g_fut).powf(dt_future);
    let combined_trend_factor = past_trend_factor * future_trend_factor;
    if !fitted_annual_drift.is_finite()
        || !past_trend_factor.is_finite()
        || !future_trend_factor.is_finite()
        || !combined_trend_factor.is_finite()
    {
        return Err(PricingError::OutOfBounds(
            "premium trend factor overflowed floating-point range",
        ));
    }

    Ok(PremiumTrendResult {
        fitted_annual_drift,
        past_trend_factor,
        future_trend_factor,
        combined_trend_factor,
    })
}

// ===========================================================================
// 2.4 Constrained Rate-Capping & Disruption Off-Balance Iteration
// ===========================================================================

/// Output of [`solve_capped_rate_off_balance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RateCappingResult {
    /// Off-balance multiplier `γ > 0` satisfying `Σ clamp(γ P_i^ind, lo_i, hi_i) = P_target`.
    pub off_balance_factor: f64,
    /// Final capped premium per policy.
    pub capped_premiums: Vec<f64>,
    /// Final capped rate change `(capped_i / curr_i) - 1` per policy.
    pub capped_changes: Vec<f64>,
    /// Total target premium `(1 + Δ_target) * Σ P_i^curr`.
    pub target_total_premium: f64,
    /// Achieved total capped premium.
    pub achieved_total_premium: f64,
    /// Number of policies hitting the lower cap `min_change`.
    pub n_at_lower_cap: usize,
    /// Number of policies hitting the upper cap `max_change`.
    pub n_at_upper_cap: usize,
    /// Root-finder iterations executed.
    pub iterations: usize,
}

/// Solve for the off-balance multiplier `γ > 0` so that per-policy capped
/// premiums `clamp(γ * P_i^ind, (1 + min_change) * P_i^curr, (1 + max_change) * P_i^curr)`
/// achieve the exact target total premium `(1 + target_change) * Σ P_i^curr`.
///
/// Solves on the log multiplier with Brent's method, then checks that the
/// achieved premium matches the target to a relative tolerance of `1e-10`.
pub fn solve_capped_rate_off_balance(
    current_premiums: &[f64],
    indicated_premiums: &[f64],
    target_change: f64,
    min_change: f64,
    max_change: f64,
) -> Result<RateCappingResult, PricingError> {
    let n = current_premiums.len();
    if n == 0 {
        return Err(PricingError::EmptyInput(
            "current_premiums must not be empty",
        ));
    }
    if indicated_premiums.len() != n {
        return Err(PricingError::DimensionMismatch(
            "current_premiums and indicated_premiums must have equal length",
        ));
    }
    require_finite(target_change, "target_change must be finite")?;
    require_finite(min_change, "min_change must be finite")?;
    require_finite(max_change, "max_change must be finite")?;
    if !(min_change > -1.0) || !(max_change >= min_change) {
        return Err(PricingError::InvalidParameter(
            "capping bounds must satisfy -1.0 < min_change <= max_change",
        ));
    }

    if !(min_change..=max_change).contains(&target_change) {
        return Err(PricingError::OutOfBounds(
            "target_change is infeasible given [min_change, max_change] capping bounds",
        ));
    }

    let mut policies = Vec::with_capacity(n);
    for (&current, &indicated) in current_premiums.iter().zip(indicated_premiums) {
        require_positive(current, "current_premium must be > 0")?;
        require_positive(indicated, "indicated_premium must be > 0")?;
        let lo = (1.0 + min_change) * current;
        let hi = (1.0 + max_change) * current;
        if lo == 0.0 || !hi.is_finite() {
            return Err(PricingError::OutOfBounds(
                "rate cap outside positive floating-point range",
            ));
        }
        policies.push((indicated, lo, hi));
    }

    let total_curr = compensated_sum(current_premiums.iter().copied());
    let target_total = (1.0 + target_change) * total_curr;
    let sum_lo = compensated_sum(policies.iter().map(|&(_, lo, _)| lo));
    let sum_hi = compensated_sum(policies.iter().map(|&(_, _, hi)| hi));
    if !(target_total > 0.0 && target_total.is_finite() && sum_lo.is_finite() && sum_hi.is_finite())
    {
        return Err(PricingError::OutOfBounds(
            "rate capping totals outside positive floating-point range",
        ));
    }

    // At a cap, multiplying the total can differ by a rounding unit from
    // summing the individually capped amounts. Feasibility was checked above.
    let target = target_total.max(sum_lo).min(sum_hi);
    // exp(ln(MAX)) rounds below MAX, which can exclude a valid endpoint.
    let log_max = f64::MAX.ln();
    let multiplier = |x: f64| if x >= log_max { f64::MAX } else { x.exp() };
    let residual = |log_gamma: f64| {
        let gamma = multiplier(log_gamma);
        compensated_sum(
            policies
                .iter()
                .map(|&(indicated, lo, hi)| (gamma * indicated).clamp(lo, hi)),
        ) - target
    };
    // Start near one. Expanding only the missing side avoids many rounds
    // of doubling or halving when the premium scales are far apart.
    let mut a = -std::f64::consts::LN_2;
    let mut b = std::f64::consts::LN_2;
    let expand_low = residual(a) > 0.0;
    let expand_high = residual(b) < 0.0;
    if expand_low {
        a = f64::from_bits(1).ln();
    }
    if expand_high {
        b = log_max;
    }
    if (expand_low && residual(a) > 0.0) || (expand_high && residual(b) < 0.0) {
        return Err(PricingError::OutOfBounds(
            "failed to bracket off-balance factor gamma within finite f64 range",
        ));
    }
    let root = brent_root(residual, a, b, 1e-14, 200)?;
    if !root.converged {
        return Err(PricingError::NonConvergence(
            "off-balance factor did not converge",
        ));
    }
    let gamma = multiplier(root.x);
    let iterations = root.iterations;
    let mut capped_premiums = Vec::with_capacity(n);
    let mut capped_changes = Vec::with_capacity(n);
    let mut n_at_lower = 0usize;
    let mut n_at_upper = 0usize;

    for (&current, &(indicated, lo, hi)) in current_premiums.iter().zip(&policies) {
        let capped = (gamma * indicated).clamp(lo, hi);
        if capped == lo {
            n_at_lower += 1;
        } else if capped == hi {
            n_at_upper += 1;
        }
        capped_premiums.push(capped);
        let change = capped / current - 1.0;
        if !change.is_finite() {
            return Err(PricingError::OutOfBounds("capped rate change overflowed"));
        }
        capped_changes.push(change);
    }
    let achieved_total = compensated_sum(capped_premiums.iter().copied());
    if !achieved_total.is_finite() || (achieved_total - target_total).abs() > 1e-10 * target_total {
        return Err(PricingError::NonConvergence(
            "capped premiums do not achieve the target total",
        ));
    }

    Ok(RateCappingResult {
        off_balance_factor: gamma,
        capped_premiums,
        capped_changes,
        target_total_premium: target_total,
        achieved_total_premium: achieved_total,
        n_at_lower_cap: n_at_lower,
        n_at_upper_cap: n_at_upper,
        iterations,
    })
}
