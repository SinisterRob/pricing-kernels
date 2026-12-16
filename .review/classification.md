# Classification solver review · December 16, 2026

## What changed

The [public regression suite](../tests/classification_bounds.rs) covers random-intercept Poisson fits, both two-dimensional minimum-bias criteria and variance inflation factors. The fixes preserve the published function signatures.

| Issue | Correction |
| --- | --- |
| A 2 × 2 table with costs of 10²⁰⁰ and 3 × 10²⁰⁰ returned an infinite diagnostic. Squaring tiny costs could also erase a positive risk level. | [Minimum bias](../src/classification/minimum_bias.rs) scales costs by the largest exposed value. The balance method computes the observed margins once. The chi-square method accumulates a norm with hypot. The reported statistic uses the original units and returns a range error for unrepresentable results. |
| Multiplying exposure by loss to validate positive support can underflow to zero. | The rating-table validator checks whether exposure and loss are both positive in any cell. Empty levels keep zero relativities. The reference level remains the first positive level on each axis. |
| A valid binary predictor scaled to the largest finite number was reported as constant. | [VIF](../src/classification/diagnostics.rs) scales columns before summing or centering. Means and centered norms stay in scaled units. A pair with squared correlation 1/3 gives VIF 1.5 even at the largest finite and smallest positive subnormal units. |
| Multiplying a GLMM predictor by 10²⁰⁰ caused the Newton matrix to overflow. | [GLMM](../src/classification/regularized_glm.rs) fits in centered, standardized coordinates and transforms the intercept and slopes back. The intercept is part of every design row, including fits with no retained slopes. The solver keeps the existing 10⁻¹² standard deviation cutoff in original units. |
| A zero-weight count of f64::MAX made the starting likelihood fail. | Skip inactive factorial and likelihood terms. Group blocks carry their gradient, diagonal, cross terms and Newton step together. Group IDs are validated before fitting. Empty groups retain their output slots with zero credibility. |

The [dense SciPy reference](../tests/layer_glmm.rs) checks the joint fit, likelihood, variance profile and group credibilities. The new tests also check a group rate ratio of two, a missing group, intercept-only fits, reference levels, ragged grids and out-of-range diagnostics.

## Independent numerical checks

A local harness in `target/rk-audit/classification-check` evaluated all 25 rectangular sizes from 2 × 2 through 6 × 6. For zero-based flat index i, it used exposures 1 + ((13i + rows) mod 11) and costs 1 + ((17i + columns) mod 19). Each table was fitted at cost scales 10⁻¹⁸⁰, 1 and 10¹⁸⁰ for both criteria, with tolerance 10⁻¹². The maximum absolute relative residual over all row and column equations in 150 fits was below 3.4 × 10⁻¹³. The equations compare the fitted weighted margin with the observed weighted margin for balance, and with the sum of weighted squared observed costs divided by fitted costs for the chi-square criterion.

For three orthogonal centered sign columns u, v and w, the design (su, (bu + v)/s, w) has VIFs (1 + b², 1 + b², 1). Across five scales from 10⁻³⁰⁰ through 10³⁰⁰ and five values of b from −3 to 3, the maximum absolute error was below 7.2 × 10⁻¹⁵.

## Compilation and runtime

An index assertion in Rust's mid-level intermediate representation (MIR) describes a possible check during execution. Optimized machine code can omit a check if the optimizer proves the index valid. The count cannot predict compilation time. Changes in iteration, inlining and code generation can affect the optimizer's workload in either direction.

For the [build comparison](classification-build.json), two isolated copies used Rust 1.100.1, matching lockfiles, cached dependencies, separate target directories, two build jobs, no compiler wrapper and incremental compilation disabled. A warm-up build preceded each series. Touching the copy of `src/lib.rs` forced a fresh library build each time. Six pairs alternated which version ran first. Timing covers the default-feature release library rebuild, including Cargo and linking. It excludes tests, dependency builds and the audit.

| Rebuild of the release library | Median | Range |
| --- | ---: | ---: |
| Previous sprint | 6.867 s | 6.150–7.523 s |
| Final source | 6.190 s | 5.849–6.936 s |

The new version was faster in five of the six pairs. Its median was 9.9% lower. The comparison cannot isolate the effect of bounds checks from the other edits and changes in system load. An earlier series with the same starting source and an intermediate implementation gave medians of 5.297 s and 5.175 s. The variation in the starting source alone exceeded the measured difference between versions.

The first implementation scaled each cell on every balance sweep. A quick 10 × 10 Bailey benchmark rose from 0.656 µs on the previous snapshot to 1.086 µs. The final implementation reuses observed margins while rebuilding the fitted denominators each iteration.

**Runtime regression** on this small table remains measurable. The final Criterion point estimate was 0.813 µs, about 24% slower than the previous sprint. The quick run alone has limited statistical power. A separate release executable ran the same balance fit in 15 batches of 250,000 per version, alternating which executable ran first in each pair of five-batch runs. Median time per fit rose from 0.670 to 0.846 µs. These measurements cover one small grid and do not establish the effect on larger tables. Retain the numerical safeguards and profile the extra passes and temporary allocations before further tuning.

## Verification

All 237 native tests passed with all features and ignored tests included. All 12 doctests passed. Formatting, Clippy across all targets and features with warnings denied, rustdoc with warnings denied, both examples, the Rust 1.97 compatibility check, the Node WASM smoke harness and package verification passed. The package includes the seven new tests.

Stage 0 passed. All 1,193 API entries matched the [previous sprint](glm-fft.md) in both directions by path, kind and signature. The default-feature property run passed 235 tests and skipped one. Windows cross-compilation on Linux, release WASM, the smoke harness and the allocation and scaling checks passed. Windows execution was outside this run.

## Compiler screen

**Stage 1 remains open.** The semantic build covered all 70 scoped Rust files for native tests and Windows tests. The [MIR screen](classification-mir.tsv) found 51 index assertions across 25 caller labels per configuration, down from [84 across 33](glm-fft-mir.tsv). The default, all-feature, Windows and WASM builds each dropped 39.3% this sprint and 79.6% since the [initial 250](mir-triage.tsv). Comparing counts by caller with source positions removed showed eight labels removed and no additions.

| Scope | Assertions removed per build |
| --- | ---: |
| Random-intercept GLMM prediction, joint mode, likelihood and fit | 16 |
| Two minimum-bias solvers and chi-square diagnostic | 12 |
| Variance inflation factors | 5 |
| **Total** | **33** |

The runner exited with an unresolved screen for 204 repeated candidates across four builds and 12 WASM exports without a direct panic catch. These counts alone do not show whether an input can trigger a panic. No manual sign-offs were added. The project graph dated 03:29:54 UTC predates the edits. Review used live source and the installed core dependency, and the compiler results refer to the snapshot below.

## Next priorities

Review Nelder–Mead, central gradients and delta-method standard errors together. They account for 12 assertions per configuration. Review the 12 WASM exports separately against their error contracts. Track the balance fit regression with the same 10 × 10 input alongside larger grids.

## Evidence identifiers

A temporary Git index included the regression tests. The [pricing runner](rk-audit-pricing.patch) wrote `target/rk-audit/classification-final/audit.sqlite` separately from the previous and intermediate runs.

| Item | SHA-256 or identifier |
| --- | --- |
| Snapshot | `ba9b77ed17b072fb6600012ed62f69178dbf326c5152d2f4db0e38aebe11cd0c` |
| Stage 0 attestation | `24db4c30dbf715c46013067c64276fb3285926ce110d06f4308cec26e0b4c807` |
| Runner | `587913cfe313c92248881426c36bfccc67ce295163063bd718c9f60f4374ad89` |
| Release WASM | `e39680f6a58a6346cad70279ab6b4863b12aad8044b38847728a5bd3282e466f` |
