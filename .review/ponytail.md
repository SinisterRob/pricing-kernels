# Pricing kernel performance review

The starting checkout was clean at `bd19ab17445e4aaa48a673f2ccc8481e47327ada`. The same Criterion harness ran against each version. The baseline test run passed 244 tests and skipped one ignored test.

## Release measurements

Times are medians in microseconds with Criterion 95% confidence intervals for the median. Measurements used the pinned Rust 1.100.1 toolchain on an Intel Core i9-14900K. Both runs used the workstation build queue with three CPUs and 3 GB. The kernels remained single threaded. These are warm calls with input data prepared once. They include result construction and destruction. Compilation and process startup are outside the timings.

| Public workload | Before (µs) | After (µs) | Speedup |
| --- | ---: | ---: | ---: |
| Poisson aggregate through Table M | 1,064 [1,062–1,065] | 25.98 [25.92–26.12] | 40.9× |
| Burning cost, 64 layers | 1,860 [1,859–1,865] | 55.29 [55.20–55.35] | 33.6× |
| Burning cost, 16 layers | 488.9 [488.6–489.3] | 53.48 [53.23–53.68] | 9.14× |
| Burning cost, one layer | 30.78 [30.57–31.04] | 31.33 [30.90–33.51] | 0.98× |
| Annual aggregate PML, 100,000 years | 1,440 [1,438–1,443] | 148.1 [146.9–149.0] | 9.72× |
| Panjer API, 2,048 bins | 1,067 [1,067–1,067] | 9.47 [9.41–9.58] | 113× |
| Untilted FFT API, 16,384 bins | 1,559 [1,558–1,560] | 57.82 [57.76–58.00] | 27.0× |
| Spliced Gamma–Pareto, 16 layers | 2.163 [2.163–2.163] | 1.900 [1.893–1.906] | 1.14× |
| Gamma, 16 layers | 1.857 [1.855–1.860] | 1.871 [1.865–1.882] | 0.99× |

The Poisson cases use a count mean of 1,000 and one fixed claim amount. The Table M workflow builds the aggregate at a $100 step and then constructs the complete rating table. The two grid benchmarks use a unit step. For these inputs the count recurrence can start at the mode and fill only multiples of the claim amount. The first omitted count must have a Poisson upper-tail bound of at most exp(−50) before normalization. Tilted transforms, mixed severities and borderline grids retain the general algorithms. The Panjer scaling budget still applies. These measurements do not imply a speedup for an arbitrary FFT or for all pricing work.

The treaty inputs cover ten years, 10,000 deterministic heavy-tailed losses and ascending $25,000 layers with 80% participation. Each claim now goes through validation, year matching, trend and development once. Ascending layers allow a stop when the next attachment is out of reach. Unsorted towers still visit all layers. The one-layer control shows no improvement. The PML calculation selects one order statistic instead of sorting the entire sample.

## Scope and line counts

Tokei 15.0.0 counted Rust code in `src`, excluding the six trailing test modules beginning at `#[cfg(test)]`. Tests, examples, benchmarks, scripts, documentation, generated files and dependencies were outside both counts.

| Module | Before | After this pass | Combined checkout |
| --- | ---: | ---: | ---: |
| Classification | 3,651 | 3,632 | 3,632 |
| Credibility | 974 | 974 | 1,010 |
| Experience | 1,128 | 1,055 | 1,065 |
| Layers | 4,875 | 4,823 | 4,823 |
| Root modules | 542 | 483 | 483 |
| Trending | 1,113 | 1,096 | 1,096 |
| Underwriting risk | 2,112 | 2,119 | 2,127 |
| **Total** | **14,395** | **14,182** | **14,236** |

The measured reduction was 213 lines (1.48%) before concurrent edits to credibility, table interpolation and discretization, and 159 lines (1.10%) including them. The 25% target would require removing 3,599 lines. The largest modules contain distinct models, stability checks and public interfaces. The reductions here come from sharing Table M and L construction, using existing validation helpers and calling actuarial-core directly for linear algebra and quadrature.

## Reproduction

Use a separate checkout of the baseline commit with the updated `benches/pricing_bench.rs` copied in. Run the following in each checkout. Use different baseline names if sharing a Criterion directory.

```sh
workstation compute queue --class build --cpus 3 --memory 3G -- \
  cargo bench --locked --bench pricing_bench -- 'portfolio|numerical' \
  --noplot --warm-up-time 0.3 --measurement-time 1 --sample-size 25 --save-baseline comparison
workstation compute queue --class build --cpus 3 --memory 3G -- \
  cargo bench --locked --bench pricing_bench -- \
  --noplot --warm-up-time 0.1 --measurement-time 0.4 --sample-size 15 --save-baseline controls
```

Read `.median` in each `target/criterion/*/*/comparison/estimates.json`. Divide nanoseconds by 1,000 for the table. To count production code in either checkout, run

```sh
snapshot=$(mktemp -d)
for file in src/*.rs src/*/*.rs; do
    mkdir -p "$snapshot/$(dirname "$file")"
    sed '/^#\[cfg(test)\]/,$d' "$file" > "$snapshot/$file"
done
tokei --no-ignore "$snapshot/src" -o json | jq '.Rust.code'
```


## Numerical checks

The release comparison used Poisson means 0.01, 4.5, 100, 708.5, 999.25, 1,000, 1,500.5 and 3,000, each with fixed claims of one, two and three grid steps. The step was one. Panjer ran with 2,048 and 4,096 bins, untilted FFT with 2,048 and 16,384. All 23 errors matched in variant and message. The 73 successful results differed by at most 8.90 × 10⁻¹⁶ per bin and 9.40 × 10⁻¹³ in the sum of absolute probability differences. Maximum relative mean change was 6.40 × 10⁻¹³. Against the independent variance formula λ times the squared claim size, the maximum relative error fell from 4.36 × 10⁻⁹ to 7.84 × 10⁻¹².

All 40 original 16-layer totals matched exactly for Gamma and spliced severities with shapes 0.2, 1, 2, 5 and 50 and scales 10⁻⁸, 1, 50,000 and 10¹². Each width was half the scale, with 80% participation and splice at 2.75 scales with tail index 2.2. An earlier experiment combining adjacent layers hid integration errors for extreme inputs. The final implementation caches only the splice probability and evaluates each layer. The regression cases in [pricing_workflows.rs](../tests/pricing_workflows.rs) include propagation of the tail integration failure.

## Additional controls

The shorter sweep used 15 samples with 0.1 s warm-up and 0.4 s measurement per case. Times here are nanoseconds. The combined checkout includes the concurrent work described above. Other jobs were running, so minor differences are uncertain.

| Criterion case | Before (ns) | Combined (ns) | Ratio |
| --- | ---: | ---: | ---: |
| `bailey_simon_10x10` | 732.6 [713.9–1,748] | 758.4 [755.2–759.8] | 0.966× |
| `bailey_simon_64x32` | 11,435 [11,431–11,459] | 12,092 [12,070–12,662] | 0.946× |
| `glm_irls_poisson_3x2` | 1,216 [1,215–1,234] | 1,306 [1,295–1,322] | 0.932× |
| `glm_irls_tweedie_ridge_3x2` | 4,503 [4,451–4,531] | 4,597 [4,554–4,621] | 0.98× |
| `regularized_glm_elastic_net_40x3` | 51,120 [50,245–51,672] | 51,663 [51,602–51,982] | 0.99× |
| `scoring_multiplicative_single` | 1.245 [1.239–1.259] | 1.316 [1.309–1.328] | 0.947× |
| `weighted_gini_200` | 1,008 [980.3–2,714] | 1,019 [1,009–1,023] | 0.989× |
| `buhlmann_straub_3x3` | 53.25 [53.19–53.33] | 83.29 [81.3–86.44] | 0.639× |
| `jewell_hierarchical_credibility_2x2` | 143.9 [143.2–145.6] | 148.5 [146.3–149.7] | 0.97× |
| `parallelogram_on_level_3_changes` | 11.4 [11.35–11.51] | 12.09 [12.01–12.22] | 0.943× |
| `rate_capping_off_balance_6` | 107.5 [107.3–107.7] | 112.2 [111.3–112.4] | 0.958× |
| `ncci_experience_mod` | 12.27 [12.17–12.3] | 12.79 [12.75–12.9] | 0.959× |
| `solve_balanced_retro_plan` | 645.4 [638.9–657.6] | 607.8 [600.6–627.4] | 1.06× |
| `solve_balanced_retro_plan_table_l` | 514.3 [501.6–516.9] | 452 [449.9–459.7] | 1.14× |
| `alae_aware_ilf_bivariate_included` | 46,226 [46,058–46,829] | 47,734 [47,602–48,113] | 0.968× |
| `fit_evt_mle_pareto_ii_20` | 35,689 [19,417–97,800] | 19,579 [19,525–19,634] | 1.82× |
| `ilf_lognormal` | 50.25 [50.12–50.62] | 50.66 [50.54–51.14] | 0.992× |
| `ilf_mixed_exponential` | 44.43 [44.22–44.81] | 44.02 [43.95–44.19] | 1.01× |
| `mbbefd_layer_exposure_factor` | 64.27 [63.79–64.86] | 65.03 [64.71–65.72] | 0.988× |
| `elt_oep_pml_100` | 9,672 [9,620–9,738] | 9,979 [9,867–10,059] | 0.969× |
| `euler_tvar_500_scenarios` | 3,563 [3,534–3,577] | 3,609 [3,596–3,616] | 0.987× |
| `fft_aggregate_1024` | 34,011 [33,941–34,067] | 35,103 [34,984–35,128] | 0.969× |
| `panjer_poisson_256` | 2,865 [2,858–2,880] | 2,994 [2,985–3,087] | 0.957× |
| `simulate_ylt_from_elt_1000y` | 4,458 [4,447–4,482] | 21,879 [12,748–23,287] | 0.204× |

### Repeat measurements

A second run used the saved baseline and combined release binaries back to back with the 25-sample settings. The simulation regression above did not reproduce. The Bühlmann–Straub slowdown persisted in the combined checkout. That implementation changed concurrently to handle extreme units, so these results cannot isolate the contribution of this pass. Classification timings varied substantially while the machine was busy. The smaller Panjer and tilted FFT controls remained close on repeat.

| Criterion case | Before (µs) | Combined (µs) | Ratio |
| --- | ---: | ---: | ---: |
| `bailey_simon_64x32` | 12.009 [11.86–12.256] | 17.834 [12.189–20.677] | 0.673× |
| `glm_irls_poisson_3x2` | 1.3119 [1.3063–1.3195] | 2.2677 [1.68–2.4311] | 0.579× |
| `scoring_multiplicative_single` | 0.0012749 [0.001272–0.0012782] | 0.0013015 [0.0012944–0.0013068] | 0.98× |
| `buhlmann_straub_3x3` | 0.055843 [0.055477–0.056059] | 0.081318 [0.08108–0.081445] | 0.687× |
| `gamma_tower_16` | 1.927 [1.9239–1.9384] | 1.8816 [1.8759–1.8923] | 1.02× |
| `burning_cost_1` | 37.604 [35.154–43.901] | 31.384 [31.323–31.454] | 1.2× |
| `fft_aggregate_1024` | 34.899 [34.839–35.059] | 34.442 [34.426–34.673] | 1.01× |
| `panjer_poisson_256` | 3.0603 [2.9905–3.084] | 3.0091 [2.9971–3.0229] | 1.02× |
| `simulate_ylt_from_elt_1000y` | 4.6682 [4.648–4.6983] | 4.6214 [4.5928–4.6494] | 1.01× |

## Verification

The combined checkout passed 261 tests with all features and ignored tests included, 259 with default features disabled and one ignored, and 12 doctests. Both Clippy runs, the minimum Rust version check, the WebAssembly smoke test, documentation, examples, formatting and whitespace checks passed.

A separate stress sweep compared the two-layer total with the sum of two standalone calls. Each layer had 80% participation, the first attached at zero and the second at the first limit. All 150 Gamma and 4,200 spliced cases agreed within 2 × 10⁻¹¹ relative tolerance or returned matching errors. The sweep covered scales from 10⁻²⁸⁰ to 10²⁸⁰, shapes from 0.001 to 100,000 and tail indices near one.

```sh
cargo fmt --all -- --check
git diff --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo nextest run --locked --all-features --run-ignored all
cargo nextest run --locked --no-default-features
cargo test --locked --doc --all-features
cargo build --locked --release --target wasm32-unknown-unknown --features wasm
node scripts/wasm-smoke.mjs
cargo +1.97.0 check --locked --lib --tests --examples --benches --all-features
cargo clippy --locked --all-targets --no-default-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --all-features
cargo run --locked --example commercial_xl_pricing
cargo run --locked --example rate_indication
```
