# Pricing verification record · 2026-12-15

See the [source review](pricing-audit.md) for the reproducing cases, design decisions and remaining work. This record was written after the run. It is outside the measured snapshot.

## Candidate

| Evidence | Value |
| --- | --- |
| Base commit | `c0a5a7fafdb15073abb1b3f718a61b4b77841900` plus working changes |
| rk-audit snapshot | `76f6ca16657016b1abb3617ab73addea725dc6ce3a510c7c43be05e4eeb540bf` |
| Runner SHA-256 | `aa480ad4c31dca1a9c245e860110e3cf0fbb9b2e453a9a65d65065c0afa52d85` |
| Cargo.lock SHA-256 | `94c4082cf1f56be6ccbdf0b90832d0abc7ece95f2f58067d63dd7917d80ac8e6` |
| Pricing audit tests SHA-256 | `133d081099c4ad9c8698089c0911f6cd266a5be48c6233a3bb65befcdf357c7d` |
| WASM SHA-256 | `4340b30b706b6c51d0933164d5139ebcc09f8fde2b77d258731fa448e69a778d` |

A temporary Git index included new source and test files without staging changes in the developer's index. The runner saw 92 paths, 72 in scope, including 46 under `src/`. The manual verification count remains zero. The full local run data is in `target/rk-audit/candidate/audit.sqlite`. The report directory is keyed by the snapshot.

## Linux results

| Check | Outcome |
| --- | --- |
| rk-audit stage 0 stable, MSRV | Both passed locked all-target checks on 1.100.1 and 1.97.0 |
| rk-audit stage 2 properties | Default features passed 179 tests, with the long simulation skipped |
| rk-audit stage 10 WASM | Release build passed |
| All features including ignored tests | 181 passed, including 23 in the new audit suite |
| Rustdoc and examples | 12 doctests passed, warnings denied during documentation build, both executable examples passed |
| Clippy and formatting | All targets passed with default and all features, warnings denied. Rustfmt passed |
| Rust 1.97.0 with all features | All targets checked successfully |
| WASM runtime | Node loaded the release module and exercised all pricing exports, including invalid inputs and recovery. The binary was 54,885 bytes |
| Packaging | Locked offline package verification passed with local changes allowed |

The three frequency families agreed with core on the selected 128-bin grids to within 1e-13 absolute probability per bin. The enumeration checked 15,309 portfolio and interval pairs. These checks do not establish general equivalence across all possible inputs.

## Coverage and limitations

The instrumented run passed 180 tests before the final aggregate parity case was added. The production Rust code was the same. The default cargo-llvm-cov summary missed objects under Cargo's `debug/build/pricing-kernels/*/out` layout. Re-reading the merged profile with the toolchain's llvm-cov and all 13 executable objects in that directory gave 8,858 of 10,830 instrumented source lines (81.79%). Tests, examples and dependencies were excluded as source files. The native profile omits the separate Node execution. Files with no emitted regions are absent. These counts measure execution, not mathematical accuracy.

| Instrumented source | Lines hit | Lines measured | Line coverage |
| --- | ---: | ---: | ---: |
| [`classification/diagnostics.rs`](../src/classification/diagnostics.rs) | 337 | 412 | 81.80% |
| [`classification/irls_glm.rs`](../src/classification/irls_glm.rs) | 640 | 820 | 78.05% |
| [`classification/minimum_bias.rs`](../src/classification/minimum_bias.rs) | 235 | 278 | 84.53% |
| [`classification/regularized_glm.rs`](../src/classification/regularized_glm.rs) | 939 | 1084 | 86.62% |
| [`classification/scoring.rs`](../src/classification/scoring.rs) | 98 | 101 | 97.03% |
| [`classification/tweedie.rs`](../src/classification/tweedie.rs) | 115 | 143 | 80.42% |
| [`credibility/buhlmann_straub.rs`](../src/credibility/buhlmann_straub.rs) | 151 | 217 | 69.59% |
| [`credibility/classical.rs`](../src/credibility/classical.rs) | 95 | 95 | 100.00% |
| [`credibility/hachemeister.rs`](../src/credibility/hachemeister.rs) | 204 | 238 | 85.71% |
| [`credibility/hierarchical.rs`](../src/credibility/hierarchical.rs) | 158 | 208 | 75.96% |
| [`datasets.rs`](../src/datasets.rs) | 57 | 65 | 87.69% |
| [`error.rs`](../src/error.rs) | 31 | 42 | 73.81% |
| [`experience/deductible.rs`](../src/experience/deductible.rs) | 55 | 70 | 78.57% |
| [`experience/iso_erp.rs`](../src/experience/iso_erp.rs) | 83 | 98 | 84.69% |
| [`experience/ncci_erp.rs`](../src/experience/ncci_erp.rs) | 146 | 180 | 81.11% |
| [`experience/retrospective.rs`](../src/experience/retrospective.rs) | 88 | 110 | 80.00% |
| [`experience/table_l.rs`](../src/experience/table_l.rs) | 153 | 200 | 76.50% |
| [`experience/table_m.rs`](../src/experience/table_m.rs) | 167 | 198 | 84.34% |
| [`layers/alae_ilf.rs`](../src/layers/alae_ilf.rs) | 227 | 284 | 79.93% |
| [`layers/evt_fitting.rs`](../src/layers/evt_fitting.rs) | 980 | 1099 | 89.17% |
| [`layers/fitting.rs`](../src/layers/fitting.rs) | 409 | 465 | 87.96% |
| [`layers/ilf.rs`](../src/layers/ilf.rs) | 393 | 491 | 80.04% |
| [`layers/mbbefd.rs`](../src/layers/mbbefd.rs) | 159 | 203 | 78.33% |
| [`layers/moments.rs`](../src/layers/moments.rs) | 82 | 112 | 73.21% |
| [`layers/quadrature.rs`](../src/layers/quadrature.rs) | 19 | 26 | 73.08% |
| [`layers/reinsurance.rs`](../src/layers/reinsurance.rs) | 587 | 757 | 77.54% |
| [`lib.rs`](../src/lib.rs) | 9 | 9 | 100.00% |
| [`linalg.rs`](../src/linalg.rs) | 50 | 50 | 100.00% |
| [`trending/indication.rs`](../src/trending/indication.rs) | 173 | 214 | 80.84% |
| [`trending/parallelogram.rs`](../src/trending/parallelogram.rs) | 113 | 133 | 84.96% |
| [`trending/ratemaking.rs`](../src/trending/ratemaking.rs) | 282 | 418 | 67.46% |
| [`trending/trend.rs`](../src/trending/trend.rs) | 94 | 123 | 76.42% |
| [`underwriting_risk/aggregate.rs`](../src/underwriting_risk/aggregate.rs) | 496 | 566 | 87.63% |
| [`underwriting_risk/capital.rs`](../src/underwriting_risk/capital.rs) | 226 | 301 | 75.08% |
| [`underwriting_risk/catastrophe.rs`](../src/underwriting_risk/catastrophe.rs) | 533 | 630 | 84.60% |
| [`underwriting_risk/risk_load.rs`](../src/underwriting_risk/risk_load.rs) | 230 | 268 | 85.82% |
| [`validate.rs`](../src/validate.rs) | 41 | 41 | 100.00% |
| [`wasm_exports.rs`](../src/wasm_exports.rs) | 3 | 81 | 3.70% |

The code graph represented the pricing baseline. New and changed files were inspected from the filesystem. Reserving metadata had drifted, and the sibling audit and core projects were unindexed. Comparisons used direct source, including the published core 0.2.2 registry files because local core work was in progress.

No cross-platform runtime matrix, external R or Python model comparison, mutation campaign, Miri run, allocation budget or performance comparison was completed. The historical benchmark figures in the README predate this change.
