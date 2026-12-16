# Severity and EVT optimizer review · December 16, 2026

## Findings

Two regression tests in [EVT fitting](../src/layers/evt_fitting.rs) failed against the [classification snapshot](classification.md).

* At the origin, the objective (x − 1)² on x ≥ 0 has a descent direction. A central difference samples an infeasible negative point. Substituting zero for the missing derivative made L-BFGS report convergence at the origin. The solver now returns the best feasible point with the convergence flag clear, allowing the existing Nelder–Mead fallback to continue. The test checks that the fallback reaches the minimum.
* For x² + y² restricted to x ≥ −0.00009, the negative outer probe around zero falls outside support. A fabricated gradient on that side produced finite standard errors. The fit now returns NaN for each unavailable error and cannot claim convergence when its observed information is incomplete.

The delta method now factors the symmetrized observed information H = LLᵀ with the published actuarial-core implementation. For each row j of the parameter Jacobian, it solves Lz = jᵀ and reports the Euclidean norm of z. This avoids explicitly inverting H and accumulating a quadratic form. Failure to factor the matrix still leaves the errors undefined.

A quadratic with correlated coordinates checks the off-diagonal terms and the log-scale transformation. An [end-to-end lognormal test](../tests/unit/evt_fitting.rs) checks standard errors against the exact values σ/√n and σ/√(2n) at frequency weights 1, 4 and 25.

The [two-dimensional solver](../src/layers/fitting.rs) pairs each shrinking vertex with its objective slot. A constant objective forces a shrink so the test can verify both evaluated points. Boundary tests cover the first intersection of a diagonal with the parameter box, plus all 18 axial and diagonal directions in three dimensions. EVT now reuses a scratch point instead of allocating a vector per direction.

## Bailey balance fits

[Minimum bias](../src/classification/minimum_bias.rs) reuses the normalized row buffer for the previous iterate. Normalization, convergence and finiteness checks share a pass. The observed margins use a precomputed reciprocal when it is a normal floating-point value. [Tests](../tests/classification_bounds.rs) cover the division fallback with the smallest positive subnormal cost and the largest finite cost.

The independent classification harness from the previous review passed 150 fits with maximum relative margin residual below 3.4 × 10⁻¹³. The 25 analytic VIF cases passed with maximum absolute error below 7.2 × 10⁻¹⁵.

| Release build | 10 × 10 median | 64 × 32 median |
| --- | ---: | ---: |
| Before the classification changes | 0.640 µs | 12.745 µs |
| Classification sprint | 0.758 µs | 12.302 µs |
| This sprint | 0.688 µs | 11.634 µs |

The [batch measurements](optimization-runtime.tsv) use the same grid formulas and solver settings as the [benchmark](../benches/pricing_bench.rs). Each version ran three times in varied order. Each run discarded a warm-up batch and measured four batches per grid, with 180,000 fits per small batch and 9,000 per large batch. The median fell by 9.2% and 5.4% respectively from the classification sprint. The small grid remains 7.4% slower than the earlier implementation. The large grid is 8.7% faster than that version.

The audit's quick Criterion pass gave much higher values of 3.325 and 61.775 µs. Running the same binary with a two-second warm-up, four seconds of measurement and 35 samples per grid gave 0.695 and 11.597 µs. The comparison above uses the same batch protocol for all three versions. These are local measurements on two synthetic grids.

## Verification and remaining work

All 245 native tests passed with all features and ignored tests enabled. All 12 doctests passed. Formatting, Clippy, documentation with warnings denied, both examples, Rust 1.97 compatibility, the WASM smoke test and package verification passed. Stage 0 passed. All 1,193 API entries matched the classification snapshot in both directions by path, kind and signature. The default-feature property run passed 243 tests with one skipped. Windows cross-compilation on Linux, WASM, tower allocations and scaling checks passed.

**Stage 1 remains open.** The [compiler screen](optimization-mir.tsv) reports 33 index assertions across 18 caller labels per build, down from [51 across 25](classification-mir.tsv). Across default, all-feature, Windows and WASM configurations, the same seven caller labels disappeared and none were added after normalizing source locations. The decrease per build was 35.3% this sprint and 86.8% from the [original 250](mir-triage.tsv).

| Scope | Assertions removed per build |
| --- | ---: |
| Two-dimensional simplex shrink | 5 |
| Central gradient | 3 |
| Delta-method standard errors | 4 |
| Severity and EVT boundary probes | 6 |
| Total | 18 |

The semantic build covered all 70 scoped Rust files in both native and Windows test builds. The MIR screen exited unsuccessfully with 132 repeated bounds candidates and 12 WASM exports without a direct panic catch. The screen alone cannot determine which findings are reachable from public inputs. The ledger still has zero manual sign-offs.

The next three largest groups are Bühlmann–Straub, excess and shortfall, and construction of a mean-preserving probability mass function from limited expected values. Each accounts for four candidates per configuration. The WASM error contracts need separate review.

## Evidence

The static graph dated 03:29:54 UTC predates these edits. Review used live source and the installed actuarial-core 0.2.3 implementation. The [pricing runner](rk-audit-pricing.patch) wrote to `target/rk-audit/optimization/audit.sqlite`. An edit to the review index interrupted the first semantic pass. Restoring the original staged tree reproduced the snapshot hash and the runner resumed successfully. This report, its tables and the review index link were added after the measured snapshot.

| Item | SHA-256 or Git identifier |
| --- | --- |
| Staged tree | `fc0429cf7fe980a2bb84014774b8629019a2f88e` |
| Snapshot | `fac8fd3859e72f49384280e6520895190ced6c6a03619185abbf0e00420c0a8c` |
| Stage 0 attestation | `411e58f44faeb6fd452f203b780de2f8d65835d3163a51415db3bc963843c76a` |
| Runner | `587913cfe313c92248881426c36bfccc67ce295163063bd718c9f60f4374ad89` |
| Release WASM | `e39680f6a58a6346cad70279ab6b4863b12aad8044b38847728a5bd3282e466f` |
