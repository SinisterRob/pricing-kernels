# Layer, GLMM and audit review · December 15, 2026

Pricing cleared the five checks for the stage 0 baseline in `rk-audit`. The [preceding review](numerical-review.md) covers capital, aggregate losses and other statistical models.

## Four reproducible loss errors

All four tests below returned zero on the earlier implementation. The [regression suite](../tests/layer_glmm.rs) checks relative error so tiny nonzero reference values cannot pass as zero.

| Example | Reference | Change |
| --- | ---: | --- |
| Gamma–Pareto splice at 2 with unit exponential body, attachment 1 and width 10⁻¹⁷ | 3.6787944 × 10⁻¹⁸ | Split at the splice and integrate in units of distance above attachment when subtraction is ill-conditioned. |
| Gamma–Pareto splice at 50 with unit exponential body and tail index 2 | Survival 4.8218746 × 10⁻²¹ | Compute tail weight directly from the continuity formula. Reuse it in severity, expense density and partial moments. |
| Weibull with unit shape and scale, attachment 40 and width 10⁻¹⁶ | 4.2483543 × 10⁻³⁴ | Integrate survival over the layer. Reuse severity methods for shared families and rebase GPD excesses at the attachment. |
| Exponential indemnity with rate 1 and included proportional expense of 25%, attachment 1 and width 10⁻¹⁸ | 4.4932896 × 10⁻¹⁹ | Rescale both attachment and limit for proportional expense. For nonlinear models, integrate the slope of the capped cost when subtraction would lose precision. |

The tests also cover a layer crossing the splice by one floating-point step, bounded GPD support and equivalent conditional and joint lognormal expense models. For in-addition expense the constant expense cancels at positive attachment. Ground-up treatment keeps the full expense.

For Gamma layers the fast path uses limited means below the distribution mean and upper incomplete moments above it. The result must be positive, bounded by the layer width and larger than 1% of the positive terms used in subtraction. Small residuals fall back to quadrature. The Erlang shape-two checks exercise 96 combinations of scale, attachment and width using the elementary survival integral.

## Independent random-intercept fit

The [SciPy generator](../scripts/glmm-oracle.py) uses a dense fixed and random design, MINPACK root solving, a full matrix log determinant and bounded scalar optimization in log variance. The Rust implementation uses a Schur complement and a grid followed by golden-section refinement. Both target the documented profiled Laplace approximation. This compares two implementations of the same objective. It does not assess the accuracy of the Laplace approximation against the exact marginal likelihood.

The [fixture](../tests/fixtures/glmm.json) includes unequal group sizes, frequency weights, offsets, a covariate, a redundant constant and a second panel with identical groups. Tests compare convergence, both variance-bound flags, intercept, fixed and random effects, group credibility, variance and log-likelihood. The first fitted variance was 1.0062775. The second reached the 10⁻⁸ lower bound. The upper-bound flag was false in both cases. Neither panel exercises an upper-bound optimum. Local fixture regeneration with SciPy 1.17.1 produced identical bytes.

## Local performance

The [Criterion suite](../benches/pricing_bench.rs) measures two 16-layer towers, each with contiguous 25,000 limits and 80% participation. The Gamma has shape 2 and scale 50,000. The spliced version switches to Pareto at 137,500 with tail index 2.2. The unchanged aggregate controls use Poisson(1000) with unit severity. Each release build used core 0.2.3, 30 samples, one second of warm-up and three seconds of measurement. The reference used the earlier four layer files with the current benchmark harness.

| Workload | Earlier point estimate | Reviewed point estimate | Reviewed Criterion interval |
| --- | ---: | ---: | ---: |
| Gamma tower | 302.79 µs | 1.887 µs | 1.884–1.890 µs |
| Spliced tower | 2.166 µs | 2.476 µs | 2.211–3.058 µs |
| Panjer, 2048 bins | 1.032 ms | 1.025 ms | 1.023–1.028 ms |
| FFT, 16384 bins | 1.550 ms | 1.695 ms | 1.574–1.882 ms |

The Gamma result is about 160 times faster on this tower. The spliced tower was about 14% slower by point estimate and its intervals overlap. FFT had seven outliers and no FFT code changed in this pass. Repeat on a dedicated machine before using these estimates as release budgets. The hardware-specific repository baseline was left unchanged.

## Audit runner

The sibling checkout is ignored by its parent Git repository. The [runner patch](rk-audit-pricing.patch) preserves the edits, including the private probe and lockfile. It was applied to a separate copy of the original files and compared byte for byte. The local sibling already has these changes. To reproduce on an unchanged copy of that runner, apply the patch from the runner directory with `git apply --no-index -p2 /absolute/path/to/rk-audit-pricing.patch`. Follow the pricing instructions added to the runner README. Use a separate state directory for pricing.

The pricing profile selects its own rustdoc crate, benchmark target, semver tag, Windows library, WASM runtime and allocation probe. The probe verifies its dependency resolves to the audited pricing checkout. The six prebuilt mixed-exponential towers have 10, 20, 40, 80, 160 and 200 layers. Pricing each tower allocated zero blocks. The fitted log-log timing slope was 1.004 against a provisional limit of 1.35. This measures evaluation only. It excludes construction, result vectors and quadrature for other distributions.

| Verification | Outcome |
| --- | --- |
| Stage 0 | Stable and MSRV checks, API inventory of 1,193 entries, full quick Criterion suite and allocation baseline passed. The checkpoint and attestation were saved. |
| Separate stage jobs | Stage 2 properties passed with 204 tests and one skipped. Stage 10 Windows cross-check, WASM build and Node smoke passed. Stage 11 allocation and scaling jobs passed. |
| Pricing | 206 tests passed with all features and ignored tests included. 12 doctests, Clippy, rustfmt, documentation, both examples, Rust 1.97 and offline packaging passed. |
| Runner | 15 workspace tests and warnings-denied Clippy passed. The pricing probe also passed Clippy. |

The runner used a temporary Git index over `2ebc715` with 102 inventoried paths and 80 in scope. This report, the grouped screen results and the patch were saved after the inventory. The runner database is under `target/rk-audit/pricing-baseline/` and comparison logs are under `target/layer-review/`.

| Evidence | Identifier |
| --- | --- |
| Snapshot | `d2cbc75b3f89bfc704b593283de2e69797f64913fbdadae0758c455f590782bd` |
| Stage 0 attestation | `17587d406575f2fa71e056fe9ce461208d58bc1583c0f23ec18d8a6b5c296098` |
| Stage 0 runner SHA-256 | `d83578d94fdc440a099ccb32a4de6e47a70fc218c533064621a7cb3bfa224c02` |
| GLMM fixture SHA-256 | `0122cc5e28717e17d12e2bfc49c72e86147d4ec3fedcd3c99be5b94ba243ea27` |
| WASM SHA-256 | `ab08ad626951ccdde8240215c34b809eb43eef2b6e8f35b4252cb2e7b8551df9` |
| Final runner SHA-256 | `587913cfe313c92248881426c36bfccc67ce295163063bd718c9f60f4374ad89` |
| Runner patch SHA-256 | `dc2e1abed913e3e3e38aa906c3e08dfd77b3dc0b3ab2d7347c975a971a33f713` |

## Stage 1 remains open

The compiler inventory reached all 67 scoped Rust files in both the native and Windows all-target checks. Each of the default, all-feature, Windows and WASM configurations produced symbol references and compiler intermediate representation (MIR). Windows was cross-checked on Linux. The all-target build of Criterion's C dependency needed clang-cl, llvm-lib and the installed LLVM-MinGW headers. Set `CC_x86_64_pc_windows_msvc=clang-cl`, `AR_x86_64_pc_windows_msvc=llvm-lib` and `CFLAGS_x86_64_pc_windows_msvc="/imsvc$headers /clang:-fgnuc-version=4.2.1"` with `headers` pointing at the Windows include directory on this machine.

The MIR screen **failed**. The [grouped results](mir-triage.tsv) show 250 index bounds assertions in each of four builds, spanning 57 caller labels. These are review candidates. The same code appears in multiple builds. No panic was reproduced by the test runs. Start with `unpack_params` (21 per build), `double_lift_chart` (19) and `hachemeister_credibility` (17). Check the length invariants at each access before assigning a disposition.

The first screen saw eight explicit WASM wrappers. Checking the compiler output against the Node smoke harness exposed four additional macro-generated ILF wrappers. The final runner includes those functions and flags all 12 exports for missing direct panic containment. Review their individual error contracts, including the pointer-returning accessors. A passing smoke test cannot establish that every input is safe. The baseline runner and final screen runner have separate digests above.

The pricing knowledge graph was generated at 03:29:54 UTC on December 16. The changed pricing files were checked against live source. The external runner was outside the available indexes and was reviewed directly. The ledger still has zero manual sign-offs. Later stage gates, pricing-specific independent oracle adapters for every domain, and full certification remain open.
