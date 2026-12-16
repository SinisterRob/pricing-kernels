# Pricing kernel source review · 2026-12-15

The [WASM boundary review](wasm-boundary.md) covers all 12 C exports and the compiled browser tests. The MIR screen passed with zero panic candidates and zero FFI findings in all four builds. Earlier reviews cover [the remaining bounds findings](remaining-bounds.md), [count models](count-likelihoods.md), [credibility and severity grids](moments.md), [optimizers](optimization.md), [classification](classification.md), [GLMs and FFT](glm-fft.md), [bounds checks](bounds-sprint.md) and [layers and GLMM](layers-glmm.md).

**Follow-up** — The [numerical review](numerical-review.md) records the move to published core 0.2.3, aggregate consolidation, signed scenarios and independent statistical comparisons. The findings and [verification record](verification.md) below describe the first pass.

**Baseline** — pricing-kernels 0.4.2 at `c0a5a7f`. The all-feature Linux baseline passed 157 tests and skipped the long Hachemeister simulation. The first 16 new tests then produced 15 failures on that same implementation. A second pass reproduced four more failures in GLMM sizing, GLM prediction, VIF and severity construction. The [23 review tests](../tests/pricing_audit.rs) include controls as well as counterexamples.

**Scope** — inventory of all 45 original Rust source files, focused source and caller review in all six pricing domains, and execution of the existing regression, property and benchmark-example tests. The initial `rk-audit` inventory included 68 of 85 tracked paths under the configured scope. Its syntax scanner flagged 956 indexing operations, 521 divisions and 119 possible cancellations under `src/`. These counts guide inspection. They do not measure defect counts or manual review completion. The [manual ledger](ledger.tsv) has no sign-offs.

## What changed and why

| ID | Reproducer or contract | Resolution |
| --- | --- | --- |
| PK01 | [GLMM](../src/classification/regularized_glm.rs) accepted three rows with `n_groups = usize::MAX` and panicked allocating the random effects. | Check the fixed-effect rank bound and the byte layout of both Schur workspaces before allocation. This catches unrepresentable layouts. Feasible layouts may still exhaust available memory. |
| PK02 | [GLM prediction](../src/classification/irls_glm.rs) with products of opposite infinite signs could report a plausible fitted value after the inverse-link floor. | Reject a non-finite linear predictor before applying the link. |
| PK03 | [Diagnostics](../src/classification/diagnostics.rs) treated distinct scores below an absolute tolerance as ties. Scaling an orthogonal predictor to 1e-30 also made VIF report a constant column. | Group equal scores, make the VIF tolerance relative to the column, and reject impossible centered ranks before allocating the correlation matrix. Reject non-finite double-lift ratios and bucket summaries. |
| PK04 | [Classical credibility](../src/credibility/classical.rs) returned zero or infinite standards. Squaring CV first could overflow even for a representable final result. | Apply the CV adjustment before squaring and validate the resulting standard. |
| PK05 | [ISO experience rating](../src/experience/iso_erp.rs) returned zero credibility for E = K = 1e308. A schedule cap could mask an infinite raw adjustment. | Scale E and K together, compute the modification from (A + K) / (E + K), and validate the raw total before applying the cap. |
| PK06 | [Layer costs](../src/layers/ilf.rs) vanished when both limited expected values rounded to the same number. For an exponential rate of 2, a half-unit layer above 20 still costs exp(−40) × (1 − exp(−1)) / 2 before participation. | Use direct survival integrals for common families and the Pareto tail of the splice. Keep the exponential rate in pricing and borrow mixture components. Check parameter ranges in the mean-based constructors. |
| PK07 | [Trend](../src/trending/trend.rs) could return a fitted rate of −1, produce zero from underflow, or reject perfectly offsetting factors. | Add the two log factors before exponentiation. Check fitted rates, factors and the final trended amount. |
| PK08 | [Aggregate convolution](../src/underwriting_risk/aggregate.rs) treated 1e-15 and 2e-15 as the same grid spacing. | Compare grid spacing with symmetric relative tolerance. A change in monetary units cannot excuse a factor-of-two difference. |
| PK09 | [Risk loads](../src/underwriting_risk/risk_load.rs) assigned zero weight to an event with probability 1e-20 under dual power 2. Ratios and shares depended on monetary units. | Use `ln_1p` and `exp_m1`, check totals and ratios, and reserve the zero-denominator convention for zero. |
| PK10 | [Capital allocation](../src/underwriting_risk/capital.rs) duplicated common algorithms. Small portfolios lost allocation shares, and overflowing means could appear inside successful results. | Delegate Euler and Myers–Read to published actuarial-core 0.2.2. Preserve pricing input restrictions and validate returned fields. The two result types now come from core through the existing public paths. |

## How to navigate the crate

The [crate root](../src/lib.rs) exposes the validated workflow types. The [prelude](../src/prelude.rs) collects the common operations. Each domain's `mod.rs` remains the entry point to specialized functions. Existing names and module paths remain available. Downstream code that inspects fully qualified type names will now see core's allocation result types.

| Boundary | Pricing owns | Shared implementation and evidence |
| --- | --- | --- |
| Classification and credibility | Design, likelihood, selection, weighting and validation | [QR and SPD wrappers](../src/linalg.rs), [special functions](../src/special.rs), [classification regressions](../tests/classification_regressions.rs) |
| Experience and trending | Plan terms, rounding, on-leveling, projections and indications | [Source benchmarks](../tests/source_benchmarks.rs) and [credibility and experience regressions](../tests/credibility_experience_regressions.rs) |
| Severity and layers | Parameter naming, splicing, participation, ALAE and treaties | Core severity and [quadrature](../src/layers/quadrature.rs). Compare direct integrals with ordinary LEV differences away from cancellation, then use analytic tails at high attachment. |
| Scenario capital | Named lines, probability domain, population SD and error categories | Core uses sample SD. With n equally likely outcomes the adapter multiplies kappa by sqrt((n − 1) / n). A one-scenario portfolio has zero spread. |
| Compound losses | Grid adequacy, round-off allowance, small-tail rules and the 2²² lattice cap | The review compares pricing Panjer and FFT with core recursion on 128 bins for Poisson, binomial and negative binomial. [Brute-force convolution tests](../tests/underwriting_risk_regressions.rs) provide an independent check. |

The allocation oracle enumerates 729 pairs of three-scenario lines with losses in {0, 1, 2}. It checks all 21 intervals with endpoints in sixths, including partial ties. It counts smaller and equal totals directly and divides the integer overlap among tied scenarios. The expected values are independent of both core's selection code and pricing's sample sort.

## Repeat the checks

From the pricing repository with the pinned Rust toolchain, cargo-nextest and Node installed, run

```sh
cargo nextest run --locked --test pricing_audit
cargo nextest run --locked --all-features --run-ignored all
cargo test --locked --doc --all-features
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo +1.97.0 check --locked --all-targets --all-features
cargo build --locked --release --target wasm32-unknown-unknown --features wasm
node scripts/wasm-smoke.mjs
```

For the standalone audit runner, build the sibling rk-audit workspace as described in its README. From a tracked pricing checkout, use a dedicated state directory for this checkout and runner version. The runner hashes files from the Git index using their working-tree contents. New untracked files are invisible to the inventory.

```sh
audit_pricing() {
    ../rk-audit/target/debug/rk-audit --root "$PWD" --state "$PWD/target/rk-audit/pricing" "$@"
}
audit_pricing status
audit_pricing run 0 stable
audit_pricing run 0 msrv
audit_pricing run 2 properties
audit_pricing run 10 wasm
audit_pricing report
```

The state above is disposable build output. Archive any evidence needed for a release before cleaning it. Keep pricing state separate from reserving. The generic inventory and selected jobs work independently of the stage gates. At rk-audit revision `d30970c` the API reader expects `reserving_kernels.json`, the benchmark task targets `kernels`, the allocation probe requires the frozen reserving checkout, and the LDF and XLL checks target reserving. No gate, audit certification or line-by-line verification is claimed.

## Priorities recorded after the first pass

1. **Signed scenarios and narrow probability bands.** Core 0.2.2 still sums scenario totals and some means in ordinary floating point. The small nonnegative enumeration does not address cancellation such as [1e16, 1, −1e16]. Compare signed permutations, adjacent probability floats, standalone measures and contribution sums with a high-precision reference before extending the parity claim.
2. **Layer performance and splice boundaries.** The Gamma layer path uses core quadrature. Benchmark it on real towers. Layers starting below the Gamma–Pareto splice still use LEV differences. Check very thin layers crossing the splice and the separate EVT and ALAE paths with independent survival integrals.
3. **Aggregate consolidation.** Pricing starts Panjer recursion at the probability of zero and can lose that seed for large frequencies. Core's scaling and squaring can recover it at quadratic cost per squaring. Compare tail loss, input normalization, clipping, alias rejection and large-grid cost before replacing pricing's loops. Retain existing truncation errors and allocation limits.
4. **Model review.** Extend the reference cases for regularized and zero-modified fits, Hachemeister rank transitions, custom period weights and capped-rate feasibility. Include failure and convergence classifications alongside coefficients. The current checks exercise examples and invariants without independently refitting every model.
5. **Runner integration.** Parameterize the audit crate name, rustdoc output, benchmark and probe before attempting a full baseline gate. Keep the WASM smoke test as a separate execution check. A native feature build cannot verify the browser scratch buffers.
