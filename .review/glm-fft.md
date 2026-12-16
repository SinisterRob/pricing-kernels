# GLM and portfolio FFT review · December 16, 2026

## Reproduced numerical failures

The [public regression tests](../tests/glm_fft.rs) exercise both regression solvers, likelihood diagnostics and independent portfolio convolution. Tests within the source modules check QR workspace dimensions and the complex FFT directly.

| Case | Failure | Change |
| --- | --- | --- |
| Poisson response 1, 1, 1, 97 with a single constant column of 10¹² | IRLS stopped at a log mean of 3.733115 instead of log(25) ≈ 3.218876. | The secondary convergence test now requires small coefficient changes and small changes to the active linear predictors. Relative deviance remains the primary test. |
| Gamma severities 10²⁰⁰ and 3 × 10²⁰⁰ | Dispersion was NaN. Correct dispersion and intercept standard error are both 0.5. | Fit and diagnostic code standardize the residual before squaring. |
| Inverse Gaussian severity units multiplied by 10¹⁸⁰ | The log likelihood failed because a product containing the cubed severity overflowed. | Sum the logarithms in the density. Check the likelihood shift against the change of units. |
| One success in four trials with a constant logit offset of ±48 | Initialization drove a subsequent predictor out of range. | Subtract the weighted mean offset from the starting log odds. |
| Two groups with predictor values ±10²⁰⁰ and Poisson means 1 and 4 | Overflow in the raw variance discarded the slope. The fitted intercept was log(2.5) instead of log(2). | Compute weighted moments in units of the largest active magnitude. The existing 10⁻¹² standard deviation cutoff still applies in original units. |
| Zero-truncated Poisson rate 10¹⁸ | The variance collapsed when adding 1 had no effect at floating-point precision. | Use the identity m − λ = m exp(−λ) outside the small-rate series. |
| Convolution of three finite distributions | Padded bins held positive mass beyond the largest possible loss, which can distort variance. | Clear only the known padding and periodically recompute the rotation in long FFT stages to limit drift. |

[IRLS](../src/classification/irls_glm.rs) checks the augmented matrix layout before allocating the Householder QR workspace from actuarial-core 0.2.3. This checks representable sizes, without guaranteeing physical memory availability. [Regularized fitting](../src/classification/regularized_glm.rs) reuses the predictor and working buffers across iterations, borrows supplied weights and offsets, and scores fitted rows through the same calculation as prediction. [Information criteria](../src/classification/diagnostics.rs) share the Pearson calculation. The [portfolio transform](../src/underwriting_risk/aggregate.rs) uses equal half-blocks for each butterfly. Compound FFT pricing continues to delegate to actuarial-core. The core radix-2 primitive is private in the pinned dependency.

## Independent checks

- Both solvers matched weighted group rates of 8/4 and 21/7 with different offsets and an inactive row. The existing offline tests against statsmodels and the elastic-net score equations passed.
- A local sweep compared the two unpenalized Poisson fits for group means 2 and 2r with weights (1, 2) and (2, 1). For four ratios r in {0.1, 0.5, 2, 10} and 23 predictor scales from 10⁻¹⁰ to 10¹², the largest absolute error in the log relativity was 1.60 × 10⁻¹⁰ or less. The largest absolute error in the rescaled QR slope standard error against √((1 + 1/r)/6) was below 6.7 × 10⁻¹⁶.
- Two identical uniform PMFs of lengths 2, 7, 31, 128, 257 and 1,024 were convolved on the smallest sufficient radix-2 grid and on 65,536 bins. Across 396,628 bins the maximum absolute error against the triangular PMF was 2.23 × 10⁻¹⁶ or less. Every bin past the support was exactly zero. The extra sweeps used the temporary harness in `target/rk-audit/glm-fft-check`.

## Verification

Rust 1.100.1 passed formatting, Clippy with warnings denied, all 230 native tests including ignored cases, 12 doctests, documentation with warnings denied, both examples and package verification. The package included the new tests. Rust 1.97 passed the all-target all-feature check.

The pricing runner passed stage 0. All 1,193 recorded API paths, kinds and signatures matched the [previous sprint](bounds-sprint.md) in both directions. The default-feature property task ran 228 tests and skipped one ignored test. Windows cross-compilation on Linux, release WASM, the Node smoke harness, tower allocation and scaling checks passed. Quick Criterion runs detected no statistically significant change for the three GLM benchmarks. They do not isolate the local portfolio FFT.

## Compiler screen

**Stage 1 remains open.** The [latest results](glm-fft-mir.tsv) contain 84 index assertions across 33 caller labels in each of the default, all-feature, WASM and Windows configurations. The [previous inventory](bounds-mir.tsv) had 153 across 49. Comparing caller counts after stripping source positions showed the 16 removed labels and no new ones. This reduces the count by 45.1% this sprint and 66.4% from the [original screen](mir-triage.tsv).

The runner covered all 69 scoped Rust files in the native and Windows test builds. Its MIR screen failed with 336 repeated bounds candidates across configurations plus 12 WASM exports lacking a direct catch. These are candidates for review. The counts alone cannot establish whether a public caller can trigger a panic. The ledger still has zero manual sign-offs.

| Scope | Earlier index assertions per configuration |
| --- | ---: |
| IRLS and its closures | 20 |
| Local radix-2 transform | 12 |
| Regularized fit | 11 |
| Penalized deviance and ordinary GLM prediction | 7 |
| Weighted moments, likelihood, dispersion score and regularized prediction | 12 |
| Information criteria and severity density | 6 |
| Independent convolution caller | 1 |
| **Total** | **69** |

The static pricing graph dated 03:29:54 UTC predates the changes. Review used live source for changed paths and the installed core dependency. In particular, the graph's older link from compound pricing to the local FFT no longer applies. The compiler inventory uses the measured snapshot.

## Next priorities

The random-intercept GLMM accounts for 16 checks per build across the predictor, joint mode, penalized likelihood and fit entry point. The two Bailey–Simon routines and the chi-square helper account for 12 more. Review those alongside the five VIF checks. The 12 WASM exports need separate review against their error contracts.

## Evidence identifiers

A temporary Git index included the new tests. The [runner extension](rk-audit-pricing.patch) wrote a fresh database to `target/rk-audit/glm-fft/audit.sqlite`, leaving `target/rk-audit/bounds-final/audit.sqlite` intact.

| Item | SHA-256 or identifier |
| --- | --- |
| Snapshot | `789e80f501a9bae4920add792a598f8e921c22b7c12a67347486c9240b4241d8` |
| Stage 0 attestation | `d4e567e948da01f549b23379b01ddc3b5a462d183b202547c51c4caa8a18ad23` |
| Runner | `587913cfe313c92248881426c36bfccc67ce295163063bd718c9f60f4374ad89` |
| Release WASM | `e39680f6a58a6346cad70279ab6b4863b12aad8044b38847728a5bd3282e466f` |
