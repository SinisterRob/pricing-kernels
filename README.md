<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SinisterRob/pricing-kernels/main/assets/banner.png" />
  <img src="https://raw.githubusercontent.com/SinisterRob/pricing-kernels/main/assets/banner-light.png" alt="" width="100%" />
</picture>

# pricing-kernels — Actuarial Ratemaking in Rust

## Purpose

`pricing-kernels` is a pure-Rust numerical library for prospective property and casualty ratemaking and underwriting-risk capital modeling. It covers classification ratemaking (minimum bias and IRLS/regularized GLMs), credibility, experience and retrospective rating, large deductibles, severity fitting and ILFs, exposure curves, trending, and aggregate catastrophe/underwriting risk.

The [source guide](https://github.com/SinisterRob/pricing-kernels/blob/main/docs/SOURCES.md) links selected methods to actuarial literature. The [benchmark tests](https://github.com/SinisterRob/pricing-kernels/blob/main/tests/source_benchmarks.rs) combine worked examples, published results, and mathematical identities. The [pricing audit](https://github.com/SinisterRob/pricing-kernels/blob/main/.review/pricing-audit.md) records counterexamples, test scope, and remaining gaps.

The crate depends only on [`actuarial-core`](https://crates.io/crates/actuarial-core) and `serde`, forbids `unsafe` code in default builds, carries no external BLAS or LAPACK dependencies, and compiles cleanly to `wasm32-unknown-unknown` (`--features wasm`).

For loss development and reserve uncertainty, see [reserving-kernels](https://github.com/SinisterRob/reserving-kernels). Both libraries use [actuarial-core](https://github.com/SinisterRob/actuarial-core) for shared numerical routines.

## API Stability

`pricing-kernels` is at `v0.4.x`. Core rating, credibility, experience-rating, layer-pricing, and underwriting-risk APIs are tested against literature benchmarks; minor pre-1.0 releases may refine signatures.

## Documentation & Repository

- API documentation: <https://docs.rs/pricing-kernels>
- Source repository: <https://github.com/SinisterRob/pricing-kernels>
- Literature citations: [`docs/SOURCES.md`](https://github.com/SinisterRob/pricing-kernels/blob/main/docs/SOURCES.md)

## Installation

`pricing-kernels` requires Rust 1.97 or later.

```bash
cargo add pricing-kernels
```

Or add it to `Cargo.toml`:

```toml
[dependencies]
pricing-kernels = "0.4"
```

## Getting Started

### Classification Minimum Bias (Bailey & Simon 1960)

```rust
use pricing_kernels::prelude::*;

fn main() -> Result<(), PricingError> {
    let exposures = vec![1000.0, 800.0, 500.0, 400.0];
    let losses = vec![100.0, 120.0, 150.0, 180.0];

    let result = bailey_simon_multiplicative(2, 2, &exposures, &losses, &SolverOptions::default())?;
    println!("Base Rate: {:.2}", result.base_rate);
    println!("Row Relativities: {:?}", result.relativities_dim1);
    println!("Column Relativities: {:?}", result.relativities_dim2);
    Ok(())
}
```

### Workers' Compensation Experience Rating (NCCI ERP)

```rust
use pricing_kernels::prelude::*;

fn main() -> Result<(), PricingError> {
    let spec = NcciErpSpec {
        split_point: 18_500.0,
        expected_losses: 120_000.0,
        d_ratio: 0.38,
        weight_w: 0.18,
        ballast_b: 25_000.0,
        apply_era: true,
    };

    let claims = vec![
        ExperienceClaim { incurred: 45_000.0, is_medical_only: false },
        ExperienceClaim { incurred: 8_200.0, is_medical_only: false },
        ExperienceClaim { incurred: 12_000.0, is_medical_only: true },
    ];

    let erp = calculate_ncci_experience_mod(&spec, &claims)?;
    println!("Experience Mod: {:.2} (unrounded {:.4})", erp.mod_factor, erp.mod_factor_unrounded);
    Ok(())
}
```

### Severity Layering & Increased Limits Factors (ILFs)

```rust
use pricing_kernels::prelude::*;

fn main() -> Result<(), PricingError> {
    let lomax = SeverityDistribution::Lomax { alpha: 2.2, theta: 150_000.0 };

    let ilf_1m = lomax.increased_limits_factor(1_000_000.0, 500_000.0)?;
    println!("$1M ILF: {:.4}", ilf_1m);

    let layer = CommercialLayer::try_new(1_000_000.0, 4_000_000.0, 1.0)?;
    let layer_cost = layer.layer_expected_loss(&lomax)?;
    println!("Layer Expected Loss: ${:.2}", layer_cost);
    Ok(())
}
```

### Retrospective Rating Plan Solver

```rust
use pricing_kernels::prelude::*;

fn main() -> Result<(), PricingError> {
    let entry_ratios = vec![0.2, 0.6, 1.0, 1.4, 1.8];
    let probs = vec![0.1, 0.2, 0.4, 0.2, 0.1];
    let table_m = TableMEngine::from_discrete_pdf(&entry_ratios, &probs)?;

    let spec = RetroPlanSpec {
        standard_premium: 750_000.0,
        expected_loss_ratio: 0.65,
        lcf: 1.12,
        tax_multiplier: 1.035,
        max_retro_ratio: 1.35,
        min_retro_ratio: 0.55,
        expense_ratio: 0.18,
    };

    let plan = solve_balanced_retro_plan(&spec, &table_m, &SolverOptions::default())?;
    println!("Basic Premium Factor: {:.4}", plan.basic_premium_factor);
    println!("Basic Premium Dollars: ${:.2}", plan.basic_premium_dollars);
    Ok(())
}
```

## Where to start in the source

Use `pricing_kernels::prelude::*` for the common functions and models. For a workflow that owns its inputs, start with a validated type at the crate root.

| Starting data | Entry point | Next operation |
| --- | --- | --- |
| Rating observations | `DesignMatrix` | Fit a model with `GlmFit` |
| Grouped losses and exposures | `CredibilityPanel` | Estimate Bühlmann–Straub credibility |
| Severity and contract terms | `CommercialLayer`, `LayerTower` | Compute expected loss with participation |
| Historical premium and loss periods | `RateIndicationSpec` | Compare loss-ratio and pure-premium indications |
| Event losses or simulated years | `EventLossTable`, `YearLossTable` | Compute exceedance probabilities |
| Aligned line losses | `ScenarioMatrix` | Allocate capital across lines |

`actuarial-core` provides the linear algebra, special functions, quadrature, common severity integrals, compound Panjer and FFT calculations, and capital allocation engines. Pricing supplies contract terms, validates the inputs and outputs, and translates errors into `PricingError`. Pricing SD allocation treats scenarios as equally probable outcomes and uses population SD. The adapter rescales the multiplier passed to core, which uses sample SD.

## Modules

| Area | Modules | Capabilities |
| --- | --- | --- |
| Classification & Scoring | `classification::{minimum_bias, irls_glm, regularized_glm, diagnostics, scoring}` | Bailey–Simon minimum bias, Householder-QR IRLS GLMs, Elastic Net / Ridge / LASSO, Negative Binomial / Hurdle / ZIP, B-splines & natural cubic splines, random-intercept GLMMs, Gini/Lorenz/VIF diagnostics, zero-alloc `MultiplicativeRater` |
| Credibility | `credibility::{classical, buhlmann_straub, hachemeister, hierarchical}` | Limited-fluctuation, non-parametric Bühlmann–Straub, Hachemeister regression trend, and Jewell two-level hierarchical credibility |
| Experience, Retro & Deductibles | `experience::{ncci_erp, iso_erp, table_m, table_l, retrospective, deductible}` | NCCI & ISO ERP, Table M and Table L, balanced retro solvers, and large deductibles (ALAE inside/pro-rata/outside + aggregate caps) |
| Severity, ILFs & Exposure Curves | `layers::{ilf, fitting, evt_fitting, alae_ilf, mbbefd, reinsurance}` | Parametric & spliced EVT/GPD MLE, ALAE-aware ILFs, `LayerTower` (`tower!`), Swiss Re MBBEFD curves, burning cost, reinstatements, sliding-scale and profit commissions |
| Trending & Rate Indications | `trending::{parallelogram, trend, indication, ratemaking}` | Parallelogram on-leveling (`rate_changes!`), extension of exposures, exponential/AWP trending, Pure Premium & Loss Ratio indications, Myers–Cohn profit loads, rate-capping off-balance |
| Underwriting-Risk Capital | `underwriting_risk::{aggregate, catastrophe, risk_load, capital}` | Panjer `(a, b, 0)` & tilted radix-2 FFT aggregate distributions, Cat ELT & seeded YLT OEP/AEP/PML, Wang/PH/Kreps/RMK risk loads, Euler and Myers–Read allocation |

## Performance

Historical single-threaded `--release` Criterion medians on an Intel Core i9-14900K (`rustc 1.97`, pure Rust, `#![forbid(unsafe_code)]`). Reproduce locally with `cargo bench --locked --bench pricing_bench`.

<p align="center">
  <img src="https://raw.githubusercontent.com/SinisterRob/pricing-kernels/main/assets/benchmarks.svg" alt="pricing-kernels steady-state benchmark latency" width="100%" />
</p>

<details>
<summary>Full benchmark table (17 kernels)</summary>

| Kernel | Median (`i9-14900K`) | Domain |
| --- | :---: | :---: |
| Multiplicative Rater (single policy) | `1.55 ns` | Classification |
| Parallelogram On-Level (3 rate changes) | `11.1 ns` | Trending |
| NCCI Experience Mod (ERP) | `11.1 ns` | Experience |
| ILF Mixed Exponential | `37.9 ns` | Layers |
| MBBEFD Layer Exposure Factor | `43.2 ns` | Layers |
| ILF Lognormal | `43.8 ns` | Layers |
| Bühlmann–Straub Credibility (`3×3`) | `45.6 ns` | Credibility |
| Balanced Retro Plan (Table L) | `0.49 µs` | Experience |
| Bailey–Simon Minimum Bias (`10×10`) | `0.60 µs` | Classification |
| Balanced Retro Plan (Table M) | `0.64 µs` | Experience |
| Poisson IRLS GLM (`3×2`) | `0.73 µs` | Classification |
| Weighted Gini Index (200 obs) | `0.86 µs` | Classification |
| Panjer Recursion (Poisson, 256 pts) | `1.77 µs` | Capital |
| Tweedie Ridge IRLS GLM (`3×2`) | `3.59 µs` | Classification |
| Cat ELT OEP / PML (100 events) | `11.9 µs` | Capital |
| Euler TVaR Allocation (500 scenarios) | `13.0 µs` | Capital |
| Tilted FFT Aggregate (1,024 pts) | `30.7 µs` | Capital |

</details>

## Browser and native exports

The `wasm` feature exposes twelve C entry points. Numeric errors return `NaN`. Check that `pk_max_claims()` is positive and that both claim pointers are nonzero before writing. The amounts are `Float64Array` elements and the medical-only flags are bytes. Any nonzero flag means medical-only. Populate the first `n` slots before each call to `pk_ncci_experience_mod`. The caller must check that `n` is an integer between zero and capacity before passing it as a WebAssembly `i32`.

Keep the buffers on the calling thread and within the same instance. Recreate JavaScript views after memory growth. The [smoke test](https://github.com/SinisterRob/pricing-kernels/blob/main/scripts/wasm-smoke.mjs) shows the calling convention. Native builds with unwinding enabled translate caught panics to `NaN`, zero capacity or a null pointer. The browser build uses `panic=abort`. An unexpected trap requires the host to discard the instance.

## Running the Tests

The checkout pins Rust 1.100.1 for development. The library supports Rust 1.97 or later. With cargo-nextest and Node installed, the following commands include the longer Monte Carlo test and exercise the compiled browser exports.

```bash
cargo nextest run --locked --all-features --run-ignored all
cargo test --locked --doc --all-features
cargo build --locked --release --target wasm32-unknown-unknown --features wasm
node scripts/wasm-smoke.mjs
```

The tests include independent model references in `tests/fixtures/pricing_oracles.json`. Cargo runs them offline once the Rust dependencies are cached. To regenerate the reference values with statsmodels 0.14.6 and NumPy 2.5.5, run `OPENBLAS_NUM_THREADS=1 python3 scripts/pricing-oracles.py`. The random-intercept GLMM uses a separate dense reference solver. Regenerate its fixtures with SciPy 1.17.1 and `OPENBLAS_NUM_THREADS=1 python3 scripts/glmm-oracle.py`. Review fixture changes before accepting a new reference.

To measure the cost of pricing 16-layer towers and large aggregate grids, run `cargo bench --locked --bench pricing_bench -- numerical`. The [layer and GLMM review](https://github.com/SinisterRob/pricing-kernels/blob/main/.review/layers-glmm.md) records numerical checks and local timing results.

## Actuarial Standards

`pricing-kernels` is provided "as-is" under the MIT or Apache-2.0 license and does not constitute an actuarial opinion, rate filing, or regulatory advice. Under ASOP 23, ASOP 25, ASOP 53, and ASOP 56, the practitioner remains solely responsible for data validation, assumption selection, jurisdictional compliance, and independent verification of all outputs.

## License

Dual-licensed under [MIT](https://github.com/SinisterRob/pricing-kernels/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SinisterRob/pricing-kernels/blob/main/LICENSE-APACHE), at your option.

## Contributions

Bug reports, numerical parity checks, and feature requests are welcome via GitHub issues. External code pull requests are not being accepted at this stage.
