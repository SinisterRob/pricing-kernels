# Changelog

All notable changes to `pricing-kernels` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.3] - 2026-12-16

### Changed
- Stream NCCI claims from per-thread buffers without raw pointer reads or a temporary claims vector. Keep the existing browser ABI and guard C entry points on native builds that support unwinding.
- Use published `actuarial-core` 0.2.3 for compound Panjer and FFT, empirical RVaR, Euler and Myers–Read allocation, and shared severity integrals. Pricing retains its population SD convention and re-exports the core result types at their existing paths.
- Expose common workflow types at the crate root and move the existing prelude to its own module. Pin the development toolchain and track the dependency lockfile for repeatable checks and WASM builds.

### Fixed
- Scale the NCCI ratio when adding ballast overflows, so a finite modification does not become zero.
- Solve capped rate changes with actuarial-core's Brent solver on the log multiplier. Validate feasibility and the achieved premium independently of currency units.
- Preserve small surplus-share retentions per risk and reject overflowing portfolio totals.
- Validate GLM reporting dimensions and matrix capacity. Share compensated summation across scenario totals, rate capping and surplus-share calculations.
- Initialize both zero-inflated Poisson components with consistent weights and remove the artificial count exposure assigned to structural zeros. Exclude zero-weight rows from the EM stopping test.
- Keep finite Tweedie log densities at extreme scales and report errors for unrepresentable log probabilities or likelihood totals.
- Center Bühlmann–Straub loss rates before fitting and rescale extreme exposures and rates to protect variance estimates.
- Interpolate Table M and L savings and Table L aggregate excess directly to preserve small payoffs.
- Build severity probabilities from adjacent layer costs and retain the final layer directly, including rare tails on two-bin grids.
- Hand invalid finite-difference probes to the derivative-free EVT optimizer and withhold standard errors when observed information is incomplete. Use actuarial-core triangular solves for delta-method errors.
- Reduce repeated work and temporary storage in Bailey balance fits while retaining the checks for extreme loss scales.
- Standardize random-intercept GLMM predictors during Newton solves and skip zero-weight factorial contributions. Keep intercept-only fits and unobserved group slots intact.
- Scale predictors before VIF centering. Share minimum-bias iteration across both criteria, protect small positive loss costs and reject non-finite chi-squared diagnostics.
- Check predictor changes before accepting small IRLS coefficients. Keep Gamma and inverse Gaussian diagnostics finite when severity units are large.
- Account for logit offsets at initialization, scale columns before computing their variance and preserve zero-truncated Poisson information at large rates.
- Keep padded portfolio FFT bins beyond the combined loss support at zero and limit accumulated phase error in long transforms.
- Validate optimizer vector lengths for every EVT family and splice mode. Preserve exact Hachemeister fits when group levels differ greatly and reject non-finite estimates.
- Make Gini summation deterministic across tied rows and reject double-lift means that underflow to zero. Keep B-spline weights finite on wide spans and evaluate the natural cubic right tail as a line.
- Preserve thin layers and small tail probabilities in spliced Gamma–Pareto, fitted EVT and loss-adjustment expense calculations. Use analytic Gamma layer costs when the terms are well separated.
- Recover underflowing Poisson and negative binomial Panjer seeds within a bounded self-convolution budget. Keep pricing’s no-tilt default and grid checks.
- Compensate signed scenario totals and RMK prices, protect adjacent empirical probability bands, and reject unreliable signed Myers–Read means.
- Retain small groups in Bühlmann–Straub, Hachemeister and Jewell variance estimates. Preserve representable classical credibility factors when the exposure ratio underflows.
- Preserve small layer losses, rare-event distortion weights, and scale-independent allocation shares. Reject incompatible small grid steps and non-finite allocation results.
- Guard GLMM workspace sizes, prediction overflow, double-lift outputs, and invalid severity and credibility parameters. Remove unit-dependent Gini tie and VIF thresholds.
- Stabilize ISO credibility and opposing two-step trends. Reject overflowing schedule totals and unrepresentable trend results.

### Tests
- Add dense SciPy comparisons for the Poisson random-intercept GLMM, analytic layer checks, and Criterion tower and aggregate benchmarks.
- Check all seven IRLS families against statsmodels, regularized and zero-modified counts against scalar likelihood equations, and credibility models against exact or analytic cases. Add signed allocation and compound count benchmarks.
- Add pricing counterexamples, exhaustive three-scenario allocation checks, and aggregate comparisons with core. Expand the compiled WASM smoke test to cover every pricing export and scratch-buffer boundaries.

## [0.4.2] - 2026-12-04

### Changed
- Depend on published [`actuarial-core`](https://crates.io/crates/actuarial-core) `0.2.1` from crates.io (standalone CI and packaging ready).

### Fixed (adversarial hardening pass)
- **Catastrophe & aggregate DoS/OOM caps (`underwriting_risk`)**: fixed infinite loop in `Xoshiro256StarStar::sample_poisson` for large `annual_rate`; capped `n_years` (`10_000_000`), simulated YLT events (`50_000_000`), and `n_bins`/`n_steps`/`fft_size` (`4_194_304`); added `NaN`-safe `check_grid_adequacy` and moment overflow checks in `AggregateLossDistribution::from_pmf`.
- **MBBEFD, ILF & EVT overflow/serde (`layers`)**: guarded `b * g` overflow in `MbbefdCurve::{exposure_curve, survival, mean_loss_ratio}` (preventing silent `0.0`); added finiteness checks in `SeverityDistribution::{limited_expected_value, excess_ratio, ilf_from_lev}`; enforced constructor invariants on deserialization for `LayerTower` and `RatingTable` (`#[serde(try_from)]`) plus `CommercialLayer::payout` and `FittedEvtDistribution::validate`; scale-normalized Gamma MLE initializer.
- **Classification, trending, capital & experience**: checked `usize` overflow in `bspline_basis`; scale-normalized `variance_inflation_factors`, `euler_sd_allocation`, and `kreps_marginal_risk_load`; added `NaN`-safe feasibility/bracketing in `solve_capped_rate_off_balance`; added finiteness guards across `indication`, `parallelogram`, `trend`, `myers_read_allocation`, `ncci_erp`, `iso_erp`, `weighted_gini_index`, and `MultiplicativeRater::try_score`.
- **WASM exports**: switched non-`wasm32` scratch buffers to `thread_local!` (eliminating multi-threaded data race under `--features wasm`) and sanitized C-ABI returns with `finite_or_nan`.

## [0.4.1] - 2026-12-04

### Changed
- Delegated `linalg` (including L2 ridge-QR), `special`, and `layers::quadrature` (globally adaptive G7–K15) to [`actuarial-core`](https://crates.io/crates/actuarial-core) (`0.2`), eliminating ~1,441 LOC of duplicated math while keeping full API compatibility.
- Inherited `< 1e-15` `digamma` precision (recurrence shift `x < 12` + `1/132` Bernoulli term) from `actuarial-core`.

### Added
- **`underwriting_risk::sample_var_index`**: exposes the zero-based sorted-sample order-statistic index used by `sample_var` for callers that already hold sorted draws.

### Fixed (full actuarial review, 2026-11-27)
- **Linear algebra (`linalg`)**: QR column norms and Householder reflectors are computed with infinity-norm scaling, so covariates of magnitude `1e160` or `1e-170` no longer fail with a false `SingularMatrix`. A NaN or negative `ridge_lambda` is rejected instead of being silently treated as `0`. `cholesky_invert` forms `L⁻ᵀL⁻¹` directly, about 3× fewer flops, and the result is exactly symmetric. A non-finite Cholesky diagonal reports `InvalidParameter` rather than "diagonal non-positive".
- **Aggregate / cat (`underwriting_risk`)**: Panjer and FFT now detect grid truncation and circular wrap-around, and multi-component convolution rejects an `fft_size` below the combined support (exact, no aliasing; component mass deficits are checked since round 2) (`AGGREGATE_GRID_TOLERANCE` = 1e-6 lost mass / mean error) instead of returning silently biased distributions; `var`/`tvar` error beyond retained mass and TVaR ≥ VaR is guaranteed; ELT AEP rejects losses beyond the grid and uses mean-preserving Beta discretization (AEP mean = AAL to 1e-9); YLT Poisson sampler is exact for λ > 30 (normal approximation removed); floating-point quantile-rank errors fixed in `sample_var` and empirical PML.
- **Credibility**: Hachemeister VHM is now an unbiased exposure-weighted moment estimator for unequal designs (was ~2× biased); collective trend is credibility-weighted $b = (\sum Z_i)^{-1}\sum Z_i\beta_i$. Classical standards validate inputs (tolerance 0 no longer yields NaN).
- **Experience rating**: Table M rescales mean entry ratio to exactly 1 and renormalizes probabilities (φ(0)=1, ψ=φ+r−1 to 1e-12); Table L renormalizes probabilities; retro `expense_ratio` correctly documented as excluding premium taxes but including LCF-provided LAE.
- **GLMs (`classification`)**: Hurdle count part is a true zero-truncated Poisson MLE (previously double-corrected, +58% bias); Tweedie power selection uses the exact Dunn & Smyth (2005) series density with profiled φ (saddlepoint removed); AIC/BIC use the full log-likelihood at ML dispersion; regularized GLMs no longer clamp η to ±20 (overflow bound 700, surfaced as `NonConvergence`/`OutOfBounds`); Hurdle/ZIP/GLMM validate lengths (no panic) and report `converged`; outer loop honours `options.tolerance`; B-spline endpoint/domain handling fixed; deviance-monitored IRLS step-halving (Marschner 2011).
- **Severity / EVT (`layers`)**: Burr XII reparametrized in (ln α, ln γ, ln θ), scale-equivariant; GPD ξ > −1 (Smith 1985); boundary or NaN-SE fits report `converged = false`; `SolverOptions::tol` honoured everywhere; SEs cover every estimated field in declared order; weighted BIC/KS/AD with delayed-entry product-limit KS under left truncation.
- **ALAE ILFs**: ALAE-Included under bivariate Lognormal uses an exact 1-D conditional-LEV reduction with adaptive Gauss–Kronrod (fixed 32×32 Gauss–Legendre had errors up to 3.8%). Power-Law documented as deterministic ALAE.
- **Reinsurance**: pro-rata-as-to-amount-and-time reinstatements are exact under compound Poisson with uniform arrivals (Sundt 1991; Mata 2000); the flat 0.5 time factor (first reinstatement −16% at λ=1) is removed.
- **Tilted FFT round-off (`fft_aggregate_loss`)**: untilting no longer amplifies inverse-FFT round-off by $e^{\theta k}$ into false aliasing errors at standard tilts ($\theta N \approx 20$); bins below `FFT_ROUNDOFF_SAFETY_FACTOR`·noise·$e^{\theta k}$ are zeroed (also clips negatives) and the guard allows the root-sum-square round-off floor. Excess tilt now errors with "reduce tilt" (the old message advised increasing it). Tilted FFT matches Panjer to 1e-10 per bin for θN ∈ {5, 10, 20, 30}.
- **Severity input mass**: Panjer/FFT accept a severity PMF only within `AGGREGATE_GRID_TOLERANCE` of unit mass (was 1e-4, then misreported as grid truncation) and renormalize it; the error names the input deficit.
- **Convolution**: `convolve_independent_aggregates` rejects components whose total mass differs from 1 by more than `AGGREGATE_GRID_TOLERANCE` (0.8 × 0.8 → 0.64 was silent).
- **TVaR tail coverage**: `AggregateLossDistribution::tvar` errors when lost mass exceeds `TVAR_MAX_LOST_TAIL_FRACTION` (1e-3) of the tail mass 1 − α (at α = 0.99999 a 9e-7 loss left only 91% of the tail); doc now states the result is a lower bound over retained tail mass.
- **Cat XL layer loss**: Beta events use the exact LEV difference instead of a 128-point midpoint integral (wrong for concentrated Betas).
- **YLT Beta sampler**: Gamma draws in log space (Marsaglia–Tsang boost `ln G = ln G(α+1) + ln U / α`); shapes < 1e-3 no longer underflow to the 0.5·M fallback (74% of mass), which is removed.
- **`special::regularized_incomplete_beta`**: prefactor via Stirling-remainder differences and `rlog1` (DiDonato & Morris 1992 `brcomp`) instead of cancelling `ln Γ` terms; binomial-tail parity ≤ 1e-12 relative at a + b up to 1e6 (old prefactor error ~1e-9).
- **MBBEFD**: continuous across b=1 and bg=1 via `expm1`/`ln_1p` (removed 1e-12 tolerance branches with 5e-5 cancellation error).
- **Hachemeister time-origin invariance**: estimation, PSD projection of `A` and credibility matrices now run in centred time `t − t̄` (exposure-weighted collective barycentre, Bühlmann & Gisler 2005 §8.4) and are mapped back; predictions are invariant to time-origin shifts (previously `t = 2021..2025` collapsed `A` to 0 and changed predictions by up to 0.44).
- **NCCI ERP**: mods are rounded half-up to 2 decimals (`NCCI_MOD_DECIMALS`), as published by NCCI (*ABCs of Experience Rating* worksheet golden: 243,120.72 / 242,971 → 1.00); previously 3 decimals.
- **Myers–Cohn**: the loss-related underwriting tax shield `τL` is discounted at the risk-adjusted `r_L` (Myers & Cohn 1987; Robbin), not `r_f`; 1-period golden `P` 95.7543 → 1233/13 = 94.8462.
- **Table L**: `from_limited_discrete_pdf` with `1 < E[Y*] ≤ 1 + 1e-4` rescales entry ratios (k = 0, φ*(0) = 1) and re-validates via `from_rows`, so every constructed engine serde round-trips.
- **Classical credibility**: `credibility(+∞)` = 1 (was NaN); NaN/negative volume is an error.
- Docs: `TableMEngine::from_aggregate` normalizes by the renormalized retained-pmf mean, not `agg.mean`.
- **Quadrature (`layers`)**: Gauss–Kronrod is globally adaptive with scale-aware initial subdivision (geometric grading to both endpoints and around natural scale points); a first panel with both rules ≈ 0 is no longer accepted. **Breaking:** `gauss_kronrod_integrate*` return `Result` (no silent NaN/0) and `gauss_kronrod_integrate_semi_infinite` takes a `scale` argument.
- **EVT LEVs**: `FittedEvtDistribution::limited_expected_value` uses closed forms for Weibull (incomplete gamma), Burr XII with αγ > 1 (incomplete beta), Inverse Gaussian (normal CDF), shifted GPD and spliced body + GPD (integrating only to the support end u + β/|ξ| when ξ < 0). Previously Weibull/Burr/IG LEV(1e7–1e9) returned ≈ 0 and GPD ξ < 0 was 25% low.
- **Power-law ALAE**: Pro-Rata, In-Addition and Included (cv = 0) use closed-form truncated power moments per family (was a unit-scale semi-infinite map: In-Addition −20.8% at Lognormal(15, 1), E[A] = 0 for SPP(1.5, 1e5)); In-Addition errors when E[X^γ] is infinite (Lomax/SPP γ ≥ α, GPD ξγ ≥ 1); exact densities replace finite differences in the fallback quadrature.
- **Hurdle Poisson exposure**: zero part is now a complementary log-log GLM with the `ln E` offset, $P(Y>0)=1-e^{-E e^{x^T\gamma}}$ (previously logit without offset: $P(Y>0)$ exposure-independent, fitted means 4.1× off at low exposure).
- **GLMM**: `fit_random_intercept_glmm` solves the joint conditional mode $(\hat\beta, \hat u)$ by penalized Newton (Schur complement; `glmer(nAGQ = 0)`) instead of alternating fixed/random updates that stopped ~0.15 nats from the optimum (τ²=9: b̂₀ = 2.51 vs ≈ −1.5); Σû = 0 holds exactly; scale-free Newton-decrement / relative-step stops; `ln τ²` search expands up to τ² = 1e4 instead of silently capping at e² ≈ 7.39.
- **IRLS convergence** (`fit_glm_irls*`): R `glm.fit` relative-deviance stop $|D-D_{old}|/(|D|+0.1)<$ `tol` (|Δβ| ≤ `tol` kept as secondary); zero-claim levels and separated Binomial fits now return `Ok` (were `NonConvergence` even at 2000 iterations).
- **`select_tweedie_power`**: a failing candidate no longer aborts the grid; failures are skipped and recorded, error only if none succeed.
- **`double_lift_chart`**: never drops empty buckets silently; each bucket receives ≥ 1 observation.
- **Hachemeister collective (rank-deficient `A`)**: the collective is the GLS estimator $b = (\sum_i \Omega_i^{-1})^{-1}\sum_i \Omega_i^{-1}\beta_i$, $\Omega_i = A + s^2 V_i$ (equal to $(\sum Z_i)^{-1}\sum Z_i\beta_i$ for full-rank $A$). Previously a rank-1 PSD-projected $A$ (raw VHM indefinite, common in small panels) made $\sum Z_i$ singular and fell back to the $A = 0$ pooled GLS estimate — discontinuous, not the "A → 0 limit" (probe intercept 92.89 vs 117.75).
- **`separation_suspected`**: the drift test is on the per-iteration change of the linear predictor $\max_i |\Delta\eta_i|$ instead of raw $|\Delta\beta_j|$, so it no longer depends on covariate units (a well-posed fit with a covariate scaled by 1e-7 was flagged).
- **QR rank test (`linalg`)**: each $|R_{kk}|$ is compared with its own original column norm (LINPACK `dqrdc2` style) instead of $\min/\max$ of $\mathrm{diag}(R)$, so rescaling a column by 1e12 or 1e-13 no longer raises `SingularMatrix`; collinear designs still error.
- **GLMM constant columns**: `fit_random_intercept_glmm` (and `DesignMatrix::fit_random_intercept_glmm`) drops constant columns such as the explicit intercept column carried by `DesignMatrix`, exactly as `fit_regularized_glm` does (fixed effect reported as `0.0`); previously this raised `SingularMatrix`.
- **Severity MLE (`layers::fitting`)**: Lognormal/Lomax/Gamma are optimized in scale-normalized log coordinates — Lognormal `(μ − ln m, ln σ)`, Lomax `(ln α, ln(θ/α) − ln m)`, Gamma `(ln k, ln(kθ) − ln m)` with `m` the sample mean — instead of fixed boxes (Gamma k ≤ e⁸, Lomax α ≤ e¹⁰, θ ≤ e²⁵) whose flat exterior "converged" on the bound: Gamma k = 5000 returned 2980.96 (ll −22050.27 vs MLE −21927.04); Exponential mean 1e10 fitted as Lomax returned α = 8 with a worse ll than the Exponential, mis-ranking `fit_best_severity`. Fits are scale-equivariant (data × 1e6 → θ × 1e6), match `fit_evt_mle` to 1e-9 relative ll, and Nelder–Mead uses a relative objective-spread stop.
- **Grid exceedance**: `AggregateLossDistribution::exceedance_probability` (and `layer_expected_loss`) compare grid indices with `x / step` snapped within `GRID_SNAP_REL_TOL` (8ε) instead of `k·step > x` (step 0.1: P(S > 0.3) was 0.25, now 0).
- **Distortion pricing**: `distortion_price_discrete` requires Σp = 1 within `AGGREGATE_GRID_TOLERANCE` (was 1e-4) and renormalizes; `distortion_price_aggregate` applies the `tvar` coverage rules (TVaR distortion returned 998.5 where `tvar` errors).
- **Reinstatement slice bounds**: tolerance is relative, `1e-9·max(1, bound)` (`SLICE_BOUND_REL_TOL`); a limit-1e8 slice EL of L(1 + 2ε) was rejected.
- **`special` incomplete gamma**: prefactor `x^a e^{−x}/Γ(a)` via `−a·rlog1((x − a)/a) + ½ ln(a/2π) − δ(a)` for a ≥ 10 (Temme; DiDonato & Morris `rcomp`) instead of cancelling `−x + a ln x − ln Γ(a)` (rel. err 1e-11 at a = 1e4, 2e-9 at 1e6); Poisson-tail parity ≤ 1e-12 relative for a ∈ {10, 1e3, 1e4, 1e6}, x = a ± k√a.
- **Small-shape incomplete gamma / degenerate Gamma fits**: `Q(a, x)` and `ln Q` for a < 1, x ≤ 1.5 use the DiDonato & Morris (1986) small-a form `−expm1(L) + e^L·J`, `L = a ln x − ln Γ(1+a)`, instead of `1 − P` (which cancelled to garbage as a → 0); `ln Γ(z)` for z < 1 uses `ln Γ(1+z) − ln z` with the ζ-series near 0 (Lanczos was 5e-9 off at z = 1e-8). Parity ≤ 1e-12 vs independent quadrature for a ∈ [1e-8, 0.5]. On Pareto-tailed truncated data `fit_evt_mle(Gamma)` returned ll = +262 570 (`Ok`); it now reports the genuine shape → 0 limit with `converged = false`. Both severity engines run a boundary-ray probe (axis/diagonal rays to the parameter box face) and flag a likelihood supremum at a degenerate limit as `at_bound` / `converged = false`, so `fit_best_severity` does not select it.

### Changed (breaking)
- `SeverityFitResult` adds `converged` and `at_bound`. An optimum on the overflow guard `|p| ≤ LOG_PARAM_BOUND` (30, normalized log coordinates; new pub consts `LOG_PARAM_BOUND`, `LOG_PARAM_BOUND_MARGIN`) returns `Ok` with `at_bound = true`, `converged = false` (e.g. Lomax on a CV < 1 sample); interior non-convergence is still `NonConvergence`. `fit_best_severity` excludes non-converged fits from the ranking (may return fewer entries than families) and errors with `NonConvergence` if none converge. Lognormal/Lomax/Gamma estimates and `iterations` change.
- `distortion_price_discrete` rejects |Σp − 1| > 1e-6 (was 1e-4); `distortion_price_aggregate` returns `OutOfBounds` when `|1 − total_mass| > AGGREGATE_GRID_TOLERANCE` or `g(lost mass) > TVAR_MAX_LOST_TAIL_FRACTION`. New pub const `GRID_SNAP_REL_TOL`.
- **API consolidation**: fallible constructors are named `try_new` (`CommercialLayer`, `MbbefdCurve`, `TrendModel`, `TwoStepTrendModel`); `NcciErpSpecification` is renamed `NcciErpSpec` (alias removed); `fit_glm_irls_with_options` is folded into `fit_glm_irls(.., &GlmOptions)`; `bailey_simon_*`, `solve_balanced_retro_plan(_table_l)` and `fit_random_intercept_glmm` take `&SolverOptions` instead of positional `max_iter`/`tol` (GLMM: `max_iter` caps Newton iterations per joint-mode solve, `tol` is its relative parameter-step tolerance). Crate-level `pricing_kernels::Result<T>` alias; library code denies `unwrap`/`expect`.
- YLT `oep_pml`/`aep_pml` default to the rank convention $T = N/r$ and error when $T > N$; `EmpiricalPmlConvention::LowerQuantile` restores the old behaviour.
- `var`/`tvar`, Panjer, FFT, convolution and ELT-AEP return errors where they previously returned silently biased values.
- Panjer/FFT reject severity PMFs with |Σf − 1| > 1e-6 (`InvalidParameter`; previously 1e-4) and renormalize accepted ones; `tvar` errors on under-represented tails; convolution rejects non-unit-mass components; FFT out-of-bounds messages changed (tilt advice corrected). YLT Beta draws change at the ulp level for all shapes (log-space sampler) and materially for shapes < 1e-3; cat XL Beta layer losses change (exact LEV).
- `price_reinstatements` rejects `ReinstatementBasis::ProRataAmountAndTime`; use `price_reinstatements_compound_poisson` (exact) or `price_reinstatements_time_weighted` (explicit time factor). The 0.4.0 note "pro-rata by amount and by time" referred to the flat-0.5 approximation.
- `AlaeDependenceModel::BivariateLognormal` rejects a severity that differs from its owned marginal (`indemnity_marginal()`).
- Spliced EVT SE vectors have length 5 (body_weight included); new field `EvtFitResult.iterations`.
- `TrendModel::try_new` (was `new`) and `ClassicalCredibility::from_confidence_and_tolerance` return `Result`; `TableMEngine.rows` / `TableLEngine.rows` are private (`rows()`, validated `from_rows`, validated serde).
- `HachemeisterResult` adds `vhm_matrix_raw`; Hachemeister numbers change.
- `HachemeisterResult` adds `time_centre`; results change whenever the raw-origin PSD projection was active (coefficients/matrices still reported in the caller's time coordinates).
- `NcciErpResult.mod_factor` is 2-decimal (e.g. 0.858 → 0.86); `datasets::ncci_erp_worksheet().expected_mod_rounded` = 0.86. New pub const `NCCI_MOD_DECIMALS`.
- `myers_cohn_profit_load` fair premium / `pv_underwriting_profit_tax` change whenever `loss_discount_rate ≠ risk_free_rate`.
- `ClassicalCredibility::credibility` and `blend` return `Result<f64, PricingError>` (FFI `pk_classical_credibility` still returns NaN on error).
- `AggregateLossDistribution` fields are private; use `step()`, `pmf()`, `mean()`, `variance()`, `std_dev()`. Deserialization re-validates via `from_pmf` and recomputes moments.
- New fields: `TweediePowerSelection.best_dispersion`, `InformationCriteria.{log_likelihood, ml_dispersion}`, `converged` on `ZeroModifiedPoissonResult` and `RandomInterceptGlmmResult`; new variant `RegularizedGlmFamily::ZeroTruncatedPoisson`.
- `glm_information_criteria` rejects `QuasiPoisson` (no likelihood); AIC/BIC values change.
- New fields `GlmResult.separation_suspected`, `TweediePowerSelection.failed_powers`, `RandomInterceptGlmmResult.{tau_squared_at_lower_bound, tau_squared_at_upper_bound}`; new variant `RegularizedGlmFamily::BinomialCloglog`. `ZeroModifiedPoissonResult.zero_part` from `fit_hurdle_poisson` is a cloglog fit (predict with `BinomialCloglog` and `ln E` offsets); Hurdle fitted values change whenever offsets are supplied.
- `fit_random_intercept_glmm`: `max_iter` now bounds Newton iterations per joint-mode solve; `iterations` counts profiled-likelihood (τ²) evaluations; `laplace_log_likelihood` includes $-\ln y!$; GLMM estimates change; rank-deficient `[1, x]` returns `SingularMatrix`.
- `GlmOptions::tol` also drives the relative-deviance stop, so IRLS may stop earlier (results agree to within the tolerance).
- `double_lift_chart` errors when `n_buckets > n` (previously returned fewer buckets).
- `bspline_basis` errors outside $[t_d, t_{M-d}]$ and requires `knots.len() >= 2·degree + 2`; `batch_score_into` rejects NaN/negative inputs and min > max.

### Added
- `EmpiricalPmlConvention`, `oep_pml_with` / `aep_pml_with`, `AggregateLossDistribution::total_mass`, `AGGREGATE_GRID_TOLERANCE`, `FFT_ROUNDOFF_SAFETY_FACTOR`, `TVAR_MAX_LOST_TAIL_FRACTION`.
- NCCI Rule 2-B per-claim and multiple-claim (default 2×) accident limitations: `NcciAccidentLimitation`, `calculate_ncci_experience_mod_by_accident`.
- Classical credibility pure-premium $n_0(1+CV^2)$ and severity $n_0 CV^2$ standards.
- `tweedie_log_density` (Dunn & Smyth series), `MultiplicativeRater::{try_new, validate, try_score}`.
- `AlaeDependenceModel::PowerLawLognormal { c, gamma, cv }`, `price_reinstatements_compound_poisson`, `price_reinstatements_time_weighted`, `compound_poisson_reinstatement_slices`, `ReinstatementSliceExpectations`.
- Seeded (42069) regression suites: `tests/{underwriting_risk,classification,credibility_experience,layers}_regressions.rs` — brute-force convolution parity, Monte Carlo unbiasedness (Bühlmann–Straub, Hachemeister, Jewell), parameter recovery (Burr, GPD, Tweedie p, ZTP), hand-computed OEP/AEP/AggXL/Kreps/NCCI, and special-function reference values.
- **Phase 1 & Phase 2 API ergonomics**:
  - Validated domain containers and fluent builders: `DesignMatrix`, `GlmFit`, `RatingTable`, `EventLossTable`, `LayerTower`, `CredibilityPanel` / `CredibilityGroup`, `ScenarioMatrix`, `TreatyExperience`, `SolverOptions`, `NcciErpSpec`, and declarative `tower!` / `rate_changes!` macros.
  - Householder QR IRLS solver in `linalg` for improved numerical conditioning.
  - Spec entry points (`NcciErpSpec::calculate`, `IsoErpSpec::calculate`, `LargeDeductibleSpec::price`, `SeverityDistribution::layer_expected_loss`), cross-module bridges (`TableMEngine::from_aggregate`, `TableLEngine::from_limited_aggregate`), and GLM rate-filing helpers (`GlmResult::relativities`, `GlmResult::to_rater`).
- **End-to-end Rate Indication & Commercial Pricing loop**:
  - `trending::indication`: Overall rate level indication (`RateIndicationSpec`, `ExpenseProvisions`, `calculate_rate_indication`) supporting both Loss Ratio and Pure Premium methods (Werner & Modlin Ch. 8) with credibility weighting and formatted `Display` output.
  - `layers::fitting`: Left-truncated (deductible) and right-censored (policy-limit) Maximum Likelihood Estimation (`SeverityObservation`, `SeverityFamily`, `fit_severity_mle`, `fit_best_severity`) for Exponential, Single-Parameter Pareto, Lognormal, Lomax, and Gamma with AIC/BIC ranking (Klugman–Panjer–Willmot Ch. 13).
  - `layers::reinsurance`: Credibility-weighted XL exposure + experience blending (`blend_exposure_and_experience`, `BlendCredibilityRule`, `ExposureExperienceBlendResult`, Clark 2014).
- **Examples & Benchmark CI parity**:
  - Runnable end-to-end examples: `examples/rate_indication.rs` and `examples/commercial_xl_pricing.rs` (smoke-tested in CI).
  - Self-hosted `theliomira` benchmark regression workflow (`.github/workflows/benchmarks.yml`), `scripts/bench-report.py`, and checked-in `benches/baseline-i9-14900k.json`.

## [0.4.0] - 2026-11-26

### Added
- **Expanded GLM families & penalized IRLS** (`classification::irls_glm`): Added `GlmFamily::{Tweedie, NegativeBinomial, Binomial, InverseGaussian}`, L2 (Ridge) penalized IRLS via `GlmOptions` / `fit_glm_irls_with_options`, `predict_glm`, and Dunn & Smyth (2005) saddlepoint profile log-likelihood `select_tweedie_power`.
- **Actuarial lift & model diagnostics** (`classification::diagnostics`): Exposure-weighted Lorenz curve and tie-symmetric Gini index (Frees, Meyers & Cummings 2011), double-lift charts (`double_lift_chart`), deviance-based `glm_information_criteria` (AIC/BIC/Pearson $\chi^2$), and `variance_inflation_factors`.
- **Hachemeister (1975) regression credibility** (`credibility::hachemeister`): Credibility-weighted linear trend estimation across heterogeneous risk groups with PSD-projected $2\times 2$ VHM covariance matrix.
- **Arbitrary-term parallelogram & two-step trending** (`trending`): `parallelogram_on_level_factor_with_term` (exact trapezoid geometry for 6-month, annual, or multi-year policy terms) and `TwoStepTrendModel` (Werner & Modlin Ch. 6).

## [0.3.0] - 2026-11-26

### Added
- **Prospective compound aggregate risk** (`underwriting_risk::aggregate`): Panjer (1981) `(a, b, 0)` recursion, Robertson (1992) exponentially tilted radix-2 FFT, Klugman–Panjer–Willmot mean-preserving LEV discretization, and independent multi-component convolution (`convolve_independent_aggregates`) for attritional + large + cat underwriting risk.
- **Catastrophe Event Loss Table (ELT) engine** (`underwriting_risk::catastrophe`): Exact Poisson OEP, bisection PML inversion, Beta event severity via regularized incomplete beta, occurrence cat XL layer pricing, and compound-Poisson AEP via FFT.
- **Pricing risk loads & distortion transforms** (`underwriting_risk::risk_load`): Wang (1996, 2000) Proportional Hazards and Normal transforms, Dual Power, TVaR distortion, Kreps (1990) marginal surplus risk load, and Ruhm–Mango–Kreps (2005) tie-symmetric scenario pricing.
- **Underwriting capital allocation** (`underwriting_risk::capital`): Coherent sample `VaR`, `TVaR`, `RVaR`, Tasche (2008) Euler TVaR/RVaR/SD allocations, and Myers & Read (2001) marginal default-put surplus allocation.

## [0.2.0] - 2026-11-26

### Added
- **MBBEFD / Swiss Re exposure rating** (`layers::mbbefd`): Bernegger (1997) exact $(b, g)$ and Swiss Re $c$-curve exposure curves $G(d)$, excess-of-loss layer factors, implied severity survival, and Table 2 benchmark parity.
- **Treaty reinsurance pricing** (`layers::reinsurance`): Clark (2014) experience-rated burning cost for excess-of-loss treaties, Sundt (1991) reinstatement pricing (pro-rata by amount and by time), sliding-scale commission, profit commission, and loss corridor evaluation.
- **Table L & per-occurrence loss-limited retro plans** (`experience::table_l`): Skurnick (1974) $\phi^*(r, k)$ and $\psi^*(r, k)$ insurance charge/savings engine with exact balance identity $\phi^*(r, k) - \psi^*(r, k) = 1 - k - r$, integrated with `solve_balanced_retro_plan_table_l`.
- **Commercial large deductible pricing** (`experience::deductible`): Deductible credit with ALAE treatment (inside limit, pro-rata, outside limit), Excess Loss Factor (ELF), and aggregate deductible cap charge.
- **ISO Commercial Experience Rating & Schedule Rating** (`experience::iso_erp`): Basic-limits expected losses, Maximum Single Limit (MSL) capping, credibility $Z = E / (E + K)$, and bounded IRPM schedule rating.
- **Zero-I/O CAS benchmark fixtures** (`datasets`): Published Exam 5/8 benchmark tables and worksheets for reproducible tests and doctests.
- **WebAssembly C-ABI exports** (`wasm_exports`, behind `--features wasm`): Single-threaded `wasm32` exports for ILFs, MBBEFD exposure curves, classical credibility, parallelogram on-leveling, and NCCI ERP.

### Changed
- Moved `serde_json` from `[dependencies]` to `[dev-dependencies]` so `serde` is the sole runtime dependency.
- Marked `PricingError` as `#[non_exhaustive]` and derived `Copy` and `serde::Serialize`.
- Scoped `linalg` to `pub(crate)` to keep internal dense Cholesky routines out of the public SemVer surface.
- Added `[package.metadata.docs.rs]`, `homepage`, `documentation`, and `exclude` metadata in `Cargo.toml`.
- Expanded Criterion benchmarks to cover GLM IRLS, Bühlmann–Straub, ILFs, MBBEFD exposure curves, and Table L.

## [0.1.0] - 2026-11-26

### Added
- Initial implementation of pure-Rust P&C commercial pricing kernels: classification minimum bias (Bailey 1963, Bailey & Simon 1960), IRLS GLMs (Poisson, Quasi-Poisson, Gamma), multiplicative scorer, classical & Bühlmann–Straub credibility, NCCI ERP, Lee (1988) Table M, balanced retrospective plan solver, 6 parametric severity families with LEV/ILF/LER/excess layers, and parallelogram/exponential trending.
