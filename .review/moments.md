# Credibility, insurance charges and severity grids · December 16, 2026

The [new regression suite](../tests/credibility_discretization.rs) exercises the public pricing API. Seven of the initial eight tests failed on `bd19ab1`. The ordinary discrete-payoff control passed. Additional tests check extreme changes of units, seven further severity families and a catastrophe event with an analytic distribution.

## Credibility

[Bühlmann–Straub](../src/credibility/buhlmann_straub.rs) now validates each loss and exposure slice before iterating in pairs. Each group keeps its weight and mean together. The estimator centers nearby rates, scales exposures by a common factor and changes loss units when squaring them would threaten the range of a double. It restores the units of EPV, VHM, K and fitted rates at the end.

* At a common level of 2⁵³, two groups with rates offset by (0, 2) and (8, 10) have means between representable doubles. The original estimator returned EPV 4. Centering recovers EPV 2 and VHM 31.
* With groups (0.5, 1.5) and (2.5, 3.5), common period weight w gives EPV w/2, VHM 7/4, K 2w/7 and credibility 7/8. The tests vary w from 10⁻³¹⁰ to 8 × 10³⁰⁷. Independent tests vary the rate scale and the exposure scale in opposite directions.
* A panel constant at the largest finite rate now returns that rate for every group. If VHM is zero the existing infinite K and zero credibility convention still applies. The fit returns a range error when an exposure ratio underflows or an estimate cannot be represented.

An additional local check compared 256 panels to the [exact pairwise reference](../scripts/pricing-oracles.py). For group counts 2 through 9 and seeds s from 0 through 31, zero-based group i had 1 + ((13i + s) mod 6) periods. Period j used rate ((17s + 23i + 7j) mod 41) − 18 and weight 1 + ((19s + 7i + 3j) mod 29). The largest absolute error divided by max(1, |reference|) was below 3.8 × 10⁻¹⁴ across EPV, VHM, grand means, credibility factors and blended rates.

## Insurance charges

[Table M](../src/experience/table_m.rs) and [Table L](../src/experience/table_l.rs) accumulate excess from the right and shortfall from the left over adjacent support points. Both tables now interpolate the requested quantity directly, including aggregate-only excess for Table L.

A probability of 10⁻²⁰ at zero yields savings of 1.25 × 10⁻²¹ at ratio 0.125 when the remaining mass lies above the ratio. Recovering this from total charge plus the ratio minus one previously returned zero. Subtracting a 0.5 loss elimination ratio from a rounded total charge likewise erased an aggregate excess of 5 × 10⁻²¹. The tests check exact support points, interior values, unsorted duplicate points and values outside the support.

## Mean-preserving grids

The [severity discretizer](../src/underwriting_risk/aggregate.rs) uses the direct layer approach in actuarial-core 0.2.3. For grid width h, let Lⱼ be the expected loss in the layer from jh to (j+1)h. The tail probability above point j is Lⱼ/h. Adjacent differences give the bin probabilities and the final layer supplies the last bin directly. This avoids doubling large limited expected values and subtracting an almost complete probability sum from one.

Pricing retains two-bin grids, the rate form of the exponential and the Gamma–Pareto splice. The [catastrophe path](../src/underwriting_risk/catastrophe.rs) feeds the same calculation with differences of successive bounded Beta limited means. Both paths stream the layer values. A layer increase or negative layer greater than the grid tolerance in probability units returns an error. Smaller violations are clipped to maintain a nonincreasing tail.

The tests compare exponential tail bins with their analytic probabilities, including a two-bin grid with last mass 10⁻²⁰. They check capped means at multiple grid points across seven other families, and a uniform event on [0, 4] with unit-width probabilities (1, 2, 2, 2, 1)/8.

## Verification of the isolated sprint

The baseline is [the previous sprint](optimization.md) at `bd19ab1`. A detached checkout separated this work from a concurrent performance refactor. The audit runner was built from the same local sources in a sibling directory so its pricing probe targeted that checkout. No manual ledger sign-offs were added. The graph generation at 03:29:54 UTC predated the edits. The review used live source, including the installed actuarial-core 0.2.3 implementation.

All 256 native tests passed with all features and ignored tests included. All 12 doctests passed. Formatting, Clippy, rustdoc, examples, package verification, Rust 1.97 compatibility and the Node WASM smoke test passed. The package includes the regression suite.

Stage 0 passed. The 1,193 API paths, kinds and signatures matched the prior locked snapshot in both directions. The default-feature property task passed 254 tests and skipped one. Windows cross-compilation on Linux, WASM, scaling and allocation checks passed. The compiler covered 71 Rust files in each of the native and Windows test builds.

| Assertions per build | Previous | Isolated sprint |
| --- | ---: | ---: |
| Bühlmann–Straub | 4 | 0 |
| Excess and shortfall | 4 | 0 |
| Mean-preserving PMF | 4 | 0 |
| Other callers | 21 | 21 |
| Total | 33 | 21 |

The [new inventory](moments-mir.tsv) and [previous inventory](optimization-mir.tsv) differ by those three callers after normalizing source locations. All four builds dropped 36.4% this sprint and 91.6% from the [original 250](mir-triage.tsv). **Stage 1 remains open.** The MIR screen returned a failure for 84 repeated index assertions and 12 WASM exports without direct panic catches. The screen alone cannot establish reachability.

The next group to review is Tweedie likelihood, hurdle Poisson including its two closures, and zero-inflated Poisson. Together these account for eight assertions per build in the isolated inventory.

| Evidence | Identifier |
| --- | --- |
| Audit database | `target/rk-audit/moments-final/audit.sqlite` |
| Snapshot | `0e10bce875517f7be24af590a838df4d10c15534c9391c3849756835dc20ac9c` |
| Stage 0 attestation | `c5d54c9737adb83d103491334ea88c4c46a51e8a711bb3f731252aff9c1f2bee` |
| Runner SHA-256 | `190b951d155929f3b51f81032316fc78cdda37d63fe278d6bd02d827c90e760d` |
| Release WASM SHA-256 | `e39680f6a58a6346cad70279ab6b4863b12aad8044b38847728a5bd3282e466f` |

## Combined workspace

The concurrent refactor consolidated the discrete distribution constructors. In the combined workspace the excess and shortfall recurrences fill the shared row buffer in `EntryDistribution::rows`. Table M and Table L use the shared `interpolate` helper. The pricing formulas and regression tests are the same as in the isolated sprint.

A second compiler scan used a temporary index for the combined source and test files. It covered all 70 Rust files in the native and Windows test builds. After removing source positions, its entire caller inventory matched the isolated scan. The linked TSV uses the combined file positions. The combined snapshot is `09cd2b63a01c7f1f6359ce765051ab6b6eb8a26df3ec928f5a0069efc7d031c8` in `target/rk-audit/moments-integrated/audit.sqlite`. The Stage 0 attestation above applies to the isolated changes.

The combined workspace passed 261 native tests with all features and ignored tests included, 12 doctests, formatting, Clippy, Rust 1.97 compatibility and the release WASM smoke test.
