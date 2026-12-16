# Pricing numerical review · 2026-12-15

This follow-up to the [first source review](pricing-audit.md) covers compound loss, signed capital and independent statistical checks. The dependency is the crates.io release of `actuarial-core` 0.2.3. The public pricing entry points and serialized frequency variants are unchanged.

## Reproduced failures

The first comparison ran the signed and statistical suites against a saved copy of pricing before the capital and credibility changes, pinned to core 0.2.2. Seven of twelve tests failed. The Panjer case ran separately against pricing's original recursion. Two additional credibility tests failed before their respective fixes. The test cases below separate problems in pricing from changes in the shared library.

| Case | Earlier behavior | Current behavior |
| --- | --- | --- |
| Poisson(1000), unit severity, 2048 bins | Lost the zero-count seed and reported grid truncation | Recovers mass, variance and the adjacent probability ratio using core scaling and squaring |
| Signed lines with totals 10¹⁶ + 1 − 10¹⁶ | Returned zero in some line orders | Preserves 1 in all six permutations and selects the correct tail |
| Signed sample [10¹⁶, 1, −10¹⁶] | Lost the small term when averaging quantiles | Full-band mean and risk both equal 1/3 within tolerance |
| Intermediate sum 10³⁰⁸ + 10³⁰⁸ − 10³⁰⁸ | Returned infinity | Retries with power-of-two scaling and recovers 10³⁰⁸ |
| Adjacent floats at empirical CDF boundaries | A narrow interval gave −5 instead of −4.5 | Preserves the relative mass on either side of the boundary |
| Myers–Read liability on [10¹⁶, 1, −10¹⁶, 1] | Published 0.25 instead of 0.5 | Rejects the unreliable calculation with `OutOfBounds` |
| Bühlmann–Straub with exposure ratio 10¹⁸ to 1 | Between-group variance fell to zero | Recovers 24.25 in either group order |
| Hachemeister with one dominant group | Rejected the panel as degenerate | Recovers the covariance of the two fitted regression lines |
| Jewell with dominant risks or sectors | Lost the contribution of the smaller group | Preserves within-sector and between-sector estimates, including the zero within-sector variance case |
| Classical partial credibility with volume ratio 2⁻¹²⁰⁰ | Returned zero | Returns the representable square root 2⁻⁶⁰⁰ |

## Boundaries and evidence

**Compound losses.** [Pricing](../src/underwriting_risk/aggregate.rs) delegates Panjer recursion and compound FFT to core. Pricing retains severity normalization, one-bin Panjer support, grid and tail checks, and the FFT used for independent convolution. An omitted pricing tilt still means zero. Core defaults to 14/N when its argument is omitted. Core returns the real PMF, so pricing estimates noise from the reconstructed tilted peak and transform depth. The former imaginary-residual diagnostic is unavailable. The [regression suite](../tests/underwriting_risk_regressions.rs) checks brute-force convolution, alias rejection, excessive tilt and ordinary tilts. The [new tests](../tests/aggregate_parity.rs) also use Poisson thinning and analytic count-law ratios.

For Poisson and negative binomial seeds below the normal floating-point range, each additional squaring has quadratic cost in the grid length N. Pricing allows at most min(32, floor(8192²/N²)) squarings. This limits extra work to the equivalent of one 8192-bin self-convolution. Actual runtime depends on the distribution and grid. The ordinary grid cap remains 2²². Use FFT when the scaling limit is exceeded. Binomial seeds cannot use the same subdivision.

**Signed capital.** The [integer oracle](../tests/signed_capital.rs) splits six scenarios into twelve probability ticks and uses a common denominator of 60 for tied groups. It covers 78 intervals and checks standalone risk, line contributions, capital and portfolio totals. A separate sweep checks 1,488 bands below, across and above all interior empirical boundaries for sizes 2 through 32. Pricing follows the rounded empirical CDF k/N. It replaces one-cell intervals with interior points and widens very narrow two-cell intervals by a power of two around their common boundary. Both preserve the quantile weights in exact arithmetic.

Core 0.2.3 compensates across lines. Its Myers–Read implementation still adds observations within each line in ordinary precision. For signed inputs pricing checks the returned portfolio, line and conditional means against compensated means. A relative discrepancy above 10⁻¹⁰ triggers an error. This guard adds a second pass for signed data. Core can eventually remove the need for this guard by using compensated means throughout. RMK computes portfolio price from the signed scenario totals. Rounded line prices can still lose information when added by callers.

**Statistical checks.** [Offline tests](../tests/independent_models.rs) compare all seven IRLS families against [saved outputs](../tests/fixtures/pricing_oracles.json) from statsmodels 0.14.6 with NumPy 2.5.5. Analytic weights match pricing's residual degrees of freedom. Each fit includes two covariates, an intercept and offsets. The comparisons cover coefficients, fitted means, standard errors, dispersion, residual degrees of freedom and deviance. Tolerances scale with max(1, absolute reference value), using 10⁻⁷ for estimates and 10⁻¹¹ for deviance. Separate scalar equations check Poisson ridge, lasso, elastic net, hurdle and zero inflation, including an unfinished EM fit.

The [generator](../scripts/pricing-oracles.py) uses exact rational pairwise differences for Bühlmann–Straub. Hachemeister uses orthogonal contrasts below, at and above the slope variance boundary. Jewell uses two-risk and two-sector identities. All three share a stable normalizer. When a single group holds more than half the weight, the complement comes from summing the other groups directly. This requires at most one additional linear scan.

## Reproduce

Run from the pricing checkout with the pinned toolchain. Fixture regeneration is optional. The Rust tests read the checked-in JSON without Python.

```bash
OPENBLAS_NUM_THREADS=1 python3 scripts/pricing-oracles.py
cargo nextest run --locked --test aggregate_parity --test signed_capital --test independent_models
cargo nextest run --locked --all-features --run-ignored all
cargo test --locked --all-features --doc
```

The [first review](pricing-audit.md) also gives the runner commands. Use a new state directory for each candidate. The runner uses Git's inventory, so include new files in the reviewed snapshot.

## Verification record

| Check | Result |
| --- | --- |
| All features, including ignored tests | 198 passed across 13 binaries |
| Documentation | 12 doctests passed, rustdoc passed with warnings denied |
| Formatting and lint | Rustfmt and all-target, all-feature Clippy passed with warnings denied |
| Toolchains and examples | Rust 1.100.1 and 1.97.0 checked, both executable examples passed |
| WASM | Release build and Node smoke passed, 55,127 bytes raw |
| Package | Locked offline verification passed. The archive contains all three new test binaries' sources and the JSON fixture |
| Reference regeneration | The local rerun produced byte-identical JSON |
| rk-audit | Stage 0 stable and MSRV, stage 2 properties and stage 10 WASM passed |

The local runner used a temporary Git index over base `c0a5a7f` and working changes. The snapshot covered 77 of 98 inventoried paths. This report was written after the run. Evidence lives under `target/rk-audit/numerical/`. The [manual review ledger](ledger.tsv) has zero sign-offs. Reserving-specific probes and the full certification remain open.

| Artifact | SHA-256 |
| --- | --- |
| Runner snapshot | `b7832c4a6705af2a54db8a68f847d600dedc7dc4db791e391b2f6d84beac4703` |
| Runner executable | `aa480ad4c31dca1a9c245e860110e3cf0fbb9b2e453a9a65d65065c0afa52d85` |
| Cargo.lock | `12584de163007a51aba0335195bc82721c8918e5595a1dba9bf8138029c6eba3` |
| Model fixture | `5bef4dafae799f9a4915ebb858a051870a086d0eba876c0a677f954b1ebadaa2` |
| WASM module | `8f0805e6c66899f67f3fcd12440fe02f2c77d9eb52f7d3f80a85f51626ee3ec4` |

Graph verification used the pricing generation from 03:29:54 UTC on December 16. Changed files and the new fixtures were checked directly. Core and the runner lacked local indexes, so comparisons used the registry sources and the local runner. The model tests use selected designs. Separate work remains for random-intercept GLMM comparisons, performance on large aggregate grids, and the layer and splice checks in the first review.
