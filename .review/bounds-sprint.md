# Pricing kernel bounds review · December 16, 2026

## Scope and counterexamples

The [earlier screen](layers-glmm.md) prioritized the three largest groups of index assertions. This pass also covered the EVT Jacobian, weighted Gini and both spline bases. The counts below are per compiler configuration. A compiler bounds assertion is a possible failure site. Reachability depends on the input checks and the caller.

| Code | Earlier checks | Change and evidence |
| --- | ---: | --- |
| [EVT parameter unpacking](../src/layers/evt_fitting.rs) | 21 | A short optimizer vector panicked in a private unit test. The public fitter constructs its own starting vector. Slice patterns now check the family, including four fitted coordinates for a C0 splice and three for C1. Tests vary length from zero to five and inject a non-finite value in each slot. |
| EVT Jacobian | 4 | Validate the vector first, check each perturbation and write the derivative by column. An analytic Burr XII derivative checks that the scale depends on the shape parameter. |
| [Double lift](../src/classification/diagnostics.rs) | 19 | Stable sorting preserves the order of tied ratios. The split between buckets reserves a row for each remaining bucket. Exposure and prediction of 10⁻²⁰⁰ used to produce a zero model mean. The implementation returns an explicit range error if underflow erases a positive mean. |
| Weighted Gini and comparator | 13 | Reordering exposures of 2, 2 and 2⁵⁴ within a tie changed a Lorenz point. Secondary ordering and a shared summation order now make the result reproducible. |
| [Hachemeister](../src/credibility/hachemeister.rs) | 17 | Validate both panel dimensions before pairing observations. Store each fit with its exposure and inverse matrix, and reuse the precision matrix for the prior and credibility. For exact fits at 1 and 2⁶⁰ the smaller intercept was reported as zero. Exact fits now keep their coefficients. Opposite levels of magnitude 2⁶⁰⁰ now return a range error when the covariance overflows. |
| [B-spline](../src/classification/regularized_glm.rs) | 15 | A linear basis spanning both finite floating-point extremes produced NaNs at its endpoints and zero total weight at the midpoint. The recurrence now skips inactive terms and scales an overflowing span before division. |
| Natural cubic spline | 8 | At 10¹²⁰ with knots 0, 1 and 2, subtraction of overflowing cubes produced NaN. The new evaluation uses the linear continuation 3(x − 1) for this case and a factored expression inside the final interval. |

The [integration tests](../tests/numerical_boundaries.rs) exercise public entry points. The two private EVT tests live alongside the implementation. These changes preserve the published signatures. Some extreme inputs that used to produce an invalid numeric result now return an error. Sorting complete diagnostic rows uses more temporary bytes per policy than sorting indices. The tower allocation probe does not measure that cost.

## Verification

- A local cross-check compared 7,954 basis entries against exact rational arithmetic. Python's Fraction evaluated the recursive B-spline definition and the original truncated-power natural cubic formula at 97 points from −2 to 4 spaced by 1/16. The six knots were −1.75, −1, 0, 0.25, 2 and 2.5. B-splines added clamped endpoints and repeated 2.5 for positive degrees. Maximum absolute differences were 3.34 × 10⁻¹⁶ or less for degrees 0 through 6 and 3.56 × 10⁻¹⁵ or less for the natural basis. The temporary harness is in `target/rk-audit/spline-check`. The packaged tests retain the Bernstein and truncated-power controls.
- Rust 1.100.1 passed formatting, all-target all-feature Clippy with warnings denied, 218 native tests including ignored cases, 12 doctests, documentation with warnings denied, both examples and package verification. The package contains the new tests. Rust 1.97 passed the all-target all-feature check.
- The local pricing runner passed stage 0. Both directions of a set comparison on path, kind and signature matched all 1,193 rustdoc entries in the [prior baseline](layers-glmm.md). The allocation and scaling probes, Windows cross-check, release WASM build, Node smoke test and stage 2 property task passed. The latter ran 216 default-feature tests and skipped one ignored case.
- The compiler inventory covered 68 scoped Rust files in both the native and Windows test builds. The Windows checks used cross-compilation on Linux. The pricing knowledge graph dated 03:29:54 UTC predated the changes, so the review used live source for the affected paths.

## Stage 1 remains open

The [new compiler screen](bounds-mir.tsv) contains 153 index assertions per configuration across 49 caller labels. The [baseline](mir-triage.tsv) contained 250 across 57. Comparing the two tables after removing source positions from compiler-generated names shows only the eight removed rows above, counting the Gini comparator separately. No new caller gained a flag. The reduction is 38.8% in each build. The default, all-feature, WASM and Windows reports repeat the same sites.

The MIR screen failed with 612 bounds candidates across the four builds plus 12 WASM exports without a direct catch. The ledger has no manual sign-offs. These counts do not establish how many panics an API caller can trigger. Next, review the IRLS fit and its closures (20 per build), radix-2 FFT (12) and regularized GLM fit (11). Track the WASM contracts separately.

## Evidence identifiers

The audit used a temporary Git index, the [local runner extension](rk-audit-pricing.patch) and a separate database at `target/rk-audit/bounds-final/audit.sqlite`. The previous database remains at `target/rk-audit/pricing-baseline/audit.sqlite`.

| Item | SHA-256 or identifier |
| --- | --- |
| Snapshot | `2156cc42bdb31309df3e14643a3ac0f436eb19de9c8db345e8ab57ef2f934217` |
| Stage 0 attestation | `99c95bb7babfcfe507d6298eba367a32c6a1451754c84a503cb94ee72afa5f6a` |
| Runner | `587913cfe313c92248881426c36bfccc67ce295163063bd718c9f60f4374ad89` |
| Release WASM | `e39680f6a58a6346cad70279ab6b4863b12aad8044b38847728a5bd3282e466f` |
