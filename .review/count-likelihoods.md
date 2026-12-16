# Count models and Tweedie likelihood · December 16, 2026

The [previous review](moments.md) identified eight indexing assertions per build across these three routines. Four of the five initial [public regression tests](../tests/count_likelihoods.rs) failed on the combined workspace before these edits. The weighted hurdle fit passed. The final suite includes one additional ZIP regression and three internal tests of the weighted likelihood.

## Zero-inflated Poisson

The [EM fit](../src/classification/regularized_glm.rs) assigned half of each zero to the structural component at initialization, but gave the Poisson component the full weight of every row. This allowed a false convergence report. Take a sample with half the weight on zeros and mean ln(3). The old starting values π = 1/4 and λ = ln(3) give a posterior probability of exactly 1/2 at zero. The EM loop saw no change and stopped after updating the Poisson rate to 4 ln(3)/3. That update changes the posterior.

Both components now start from the same allocation. Only positive-weight rows enter the convergence test. In the regression above, a one-iteration budget reports nonconvergence. With sufficient iterations, the fitted mixture reproduces both the observed zero frequency and the mean.

A second failure involved one zero over exposure 10¹⁰ and counts 90 and 110 over unit exposures. The Poisson probability of that zero is negligible. The old minimum posterior count weight of 10⁻⁹ added ten units of effective exposure and reduced the rate from 100 to 16.67. The E-step now computes each posterior share from its own numerator, reusing the count-weight buffer. With fitted structural probability π and rate λ, the Poisson numerator is (1 − π) exp(−λ). The denominator adds π, which is positive under the existing logit predictor bound.

## Hurdle Poisson

The [hurdle fit](../src/classification/regularized_glm.rs) walks complete design rows and consumes a weight and offset before selecting positive counts. The count component retains every positive row in input order, including zero-weight rows needed for predictions. The regression checks the complementary log-log and truncated Poisson intercept scores separately, then recomputes the unconditional mean for each row.

## Tweedie likelihood

The [series evaluator](../src/classification/tweedie.rs) computes μ^(2−p)/(2−p) before dividing by dispersion. At p = 1.5 and μ = φ equal to the smallest positive double, the previous denominator φ/2 rounded to zero. The correct log mass is −2/√φ, approximately −8.998 × 10¹⁶¹. An unrepresentable log mass now returns a convergence error.

For a positive observation, the evaluator falls back to log space when the unscaled exponential term overflows. At y = 10³⁰⁰, μ = 10⁻¹⁰⁰, φ = 10¹⁵⁰ and p = 1.5 the series mode is two. The finite log density is approximately −2 × 10²⁰⁰. The existing series length limit still applies.

The weighted likelihood used by information criteria and power selection checks all lengths before pairing rows. It skips zero weights, rejects invalid weights and detects overflow of the sum even when each individual log density is finite.

## Verification

The source graph dated 03:29:54 UTC predates the edits. The review checked the live implementation and callers. The audit used a temporary Git index that included the existing credibility, severity and performance changes alongside this sprint. The comparison baseline is the [combined inventory](moments-mir.tsv).

All 270 native tests passed with all features and ignored cases enabled. All 12 doctests passed. Formatting, Clippy, rustdoc, both examples, Rust 1.97 compatibility, the release WASM smoke test and package verification passed. The package includes the new regression suite. The 1,193 public paths, kinds and signatures matched the locked optimization baseline in both directions.

A separate local check fitted each model to 336 intercept-only samples with counts (0, 1, 10). The zero fraction z ranged from 0.3 to 0.9 by 0.1, the positive mean m from 2 to 9.5 by 0.5 and common exposure E took values 10⁻⁵, 1 and 10⁵. The three weights were z, (1−z)(10−m)/9 and (1−z)(m−1)/9. Bisection solved r/(1−exp(−r)) = m independently. The expected rate per unit exposure is r/E and the ZIP structural probability is 1−(1−z)m/r.

All 672 fits converged. Maximum relative rate errors were 1.34 × 10⁻¹⁵ or less for hurdle and 6.36 × 10⁻⁶ or less for ZIP. Maximum absolute ZIP probability error was below 1.04 × 10⁻⁶. The longest ZIP fit took 47 iterations. The ZIP tolerance of 10⁻⁶ applies to successive posterior changes, so fitted parameter errors can exceed it.

## Compiler findings

Stage 0 passed. The default-feature property task passed 268 tests with one skipped. Allocation, scaling, Windows cross-compilation on Linux, WASM and Node smoke tasks passed. The semantic build included all 71 scoped Rust files in both native and Windows test configurations.

| Index assertions per build | Previous | Current |
| --- | ---: | ---: |
| Tweedie weighted likelihood | 3 | 0 |
| Hurdle Poisson including closures | 4 | 0 |
| Zero-inflated Poisson | 1 | 0 |
| Other callers | 13 | 13 |
| Total | 21 | 13 |

After normalizing source locations, only the three targeted routines and the hurdle closures changed in the [compiler inventory](count-likelihoods-mir.tsv). The reduction was 38.1% in each configuration, or 94.8% from the [original 250](mir-triage.tsv).

**Stage 1 remains open.** The MIR screen returned a failure for 52 index assertions across four builds and 12 WASM exports without direct panic catches. These findings need reachability and error-contract review. No manual sign-offs were added.

The next suggested sprint covers [capital allocation](../src/underwriting_risk/capital.rs) and [surplus share](../src/layers/reinsurance.rs). The portfolio totals, line validation and signed liability checks account for four assertions per build. Surplus share adds three. Check unequal line lengths, signed cancellation, risk-level limits and reconciliation of ceded and retained amounts.

| Evidence | Identifier |
| --- | --- |
| Audit database | `target/rk-audit/count-likelihoods/audit.sqlite` |
| Snapshot | `55375e3b50e59aee91adfe943afb7c5fcce66a0cc5c40696d19a3849f1372e89` |
| Stage 0 attestation | `99378b5eb976fa86fffd660ed6020ebc8b92d5b8f44667e598e25d94d201ae80` |
| Runner SHA-256 | `587913cfe313c92248881426c36bfccc67ce295163063bd718c9f60f4374ad89` |
| Release WASM SHA-256 | `0e6feb1b74d7432bc93e2fa257408c001677d5e6e78593f934de4b99e816776c` |
