# Remaining compiler bounds review · December 16, 2026

The [previous sprint](count-likelihoods.md) left 13 index assertions per build across four areas. The review traced those statements to the live source and checked the input contracts before changing the loops. Six of the first ten [public regressions](../tests/remaining_bounds.rs) failed on the starting workspace. Three more tests cover block boundaries, fractional treaty capacity and the largest representable multiplier.

## Rate capping

The [off-balance solver](../src/trending/ratemaking.rs) now pairs each indicated premium with both of its caps. A single set of policy bounds drives the solver and final report. The former absolute premium tolerance accepted a multiplier of 2 for a three-policy example whose solution was 1 when premium units were scaled by 10⁻¹⁰⁰. Fixed step sizes and expansion limits also excluded representable multipliers.

Pricing now uses `actuarial_core::optimize::brent_root` from the locked 0.2.3 dependency. Solving on the log scale keeps the multiplier positive. The initial bracket runs from 0.5 to 2, with expansion to the smallest or largest positive finite multiplier as needed. An explicit endpoint handles rounding of exp(ln(MAX)). The function checks feasibility in rate space, counts caps using the applied premium bounds and verifies the achieved total within 10⁻¹⁰ of the target on a relative basis. A failed bracket or convergence check returns an error.

A separate local check covered 960 fits on 64 portfolios with 17 through 80 policies. For seed s from 0 through 63 and zero-based policy i, current premium was 4 × (100 + ((51i + 31s) mod 1100)). Indicated premium equaled current premium for policy zero and 1 + ((89i + 137s) mod 7000) for the others. Clipping these integer amounts at 75% and 125% of current gave exact reference payments and a target change. Both premium vectors were scaled by 10⁻⁹⁰, 1 or 10⁹⁰. Indications were then multiplied by 10⁻²¹⁰, 10⁻³⁰, 1, 10³⁰ or 10²¹⁰. Maximum relative error was below 9.73 × 10⁻¹⁴ per policy and 4.40 × 10⁻¹⁴ for the portfolio. The longest Brent solve took 26 iterations.

## Surplus share

The [treaty](../src/layers/reinsurance.rs) validates equal input lengths before walking insured values, premiums and losses together. Each risk has separate ceded and retained shares. The retention is the greater of the retained line and the amount above treaty capacity, limited to the insured value. This preserves a small retained amount when the ceded share rounds to one. An insured value and premium of 10²⁰ with one unit retained, plus a second risk with four units of fully retained premium, previously returned zero retained premium. It now returns five.

The calculation uses [compensated sums](../src/numerics.rs) for gross, ceded and retained amounts and rejects nonfinite aggregates. The fractional-line test covers a capacity smaller than the smallest positive double. In a separate integer check, premiums and losses equaled insured values 1 through 257. For every retention 1 through 16 and treaty size 1 through 12 lines, the ceded premium and retained loss matched exact integer totals across all 192 portfolios.

## Capital and GLM reporting

[Scenario matrices and allocation functions](../src/underwriting_risk/capital.rs) share rectangularity and finiteness checks. Portfolio totals follow the block traversal used by actuarial-core 0.2.3. One or two lines use direct reductions. Larger portfolios use compensated sums over 128 scenarios at a time. When partial sums overflow, the scaled retry replaces only nonfinite results. A 259-scenario test protects the smallest positive double adjacent to an overflowing partial sum. The signed Myers–Read check pairs every line with both estimates and admits only losses strictly above assets to the default tail.

[Ordinary GLM reporting](../src/classification/irls_glm.rs) rejects unequal coefficient and standard-error lengths. Previously the shorter vector silently truncated the table. Both GLM variants consume validated labels in order. Ordinary GLM labels include the intercept, while [regularized GLM labels](../src/classification/regularized_glm.rs) cover slopes only. Row-based design construction now checks the element count and reserves storage fallibly.

## Verification

The codebase graph at 03:29:54 UTC predated the workspace edits. Verification used live source for stale and missing definitions, including the private capital helpers, and read the installed actuarial-core 0.2.3 implementation. A temporary Git index included the combined workspace from the previous sprint and this sprint's source and tests. The real index and manual review ledger were left unchanged.

All 283 all-feature native tests passed with ignored tests enabled, along with 12 doctests. Formatting, Clippy, rustdoc, both examples, Rust 1.97 checks, the release WASM smoke test and package verification passed. The package includes the new test suite and numerics module. All 1,193 public paths, kinds and signatures matched the previous snapshot in both directions.

Stage 0 passed. The default-feature property task passed 281 tests and skipped one. Allocation and scaling checks, Windows cross-compilation on Linux, WASM compilation and the Node smoke check passed.

## Compiler results

The semantic pass covered all 73 scoped Rust files in both native and Windows test builds. The [previous inventory](count-likelihoods-mir.tsv) and [current inventory](remaining-bounds-mir.tsv) show the same reductions in default, all-feature, Windows and WASM builds.

| Index assertions per configuration | Before | After |
| --- | ---: | ---: |
| Portfolio totals, validation and signed liabilities | 4 | 0 |
| Surplus share | 3 | 0 |
| Rate capping | 3 | 0 |
| Design rows and both relativity tables | 3 | 0 |
| Total | 13 | 0 |

The MIR screen found zero panic candidates across the four configurations, down from [250 per configuration at the start](mir-triage.tsv). This measures the specific checks implemented in the pricing runner. Other panic paths or input errors may still exist.

**Stage 1 remains open.** The screening command exited with status 1 because the same 12 WASM exports still lack a direct panic catch. The next review should check those exports' failure behavior, including the claim buffer interface, against the browser caller contract.

| Evidence | Identifier |
| --- | --- |
| Database | `target/rk-audit/remaining-bounds/audit.sqlite` |
| Snapshot | `60ff63ff2c3d77e2b07fa460955839f66229fdf99db0ddf081020a74db8e853e` |
| Stage 0 attestation | `df14fc49f7ca5770b2e1aeb4bc4e83b3da22b52aea9ac47419ec5869e76783af` |
| Runner SHA-256 | `587913cfe313c92248881426c36bfccc67ce295163063bd718c9f60f4374ad89` |
| Release WASM SHA-256 | `0e6feb1b74d7432bc93e2fa257408c001677d5e6e78593f934de4b99e816776c` |
