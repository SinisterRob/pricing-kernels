# WASM and native C exports · December 16, 2026

The [previous screen](remaining-bounds-mir.tsv) reported 12 exports without direct unwind guards. The eight explicit functions and four macro-generated ILF functions all use the same [boundary code](../src/wasm_exports.rs). The [Node host](../scripts/wasm-smoke.mjs) exercises the compiled module directly.

## Caller contract

| Exports | Success | Invalid input or caught unwind |
| --- | --- | --- |
| Four increased-limit factors, two exposure-curve calculations, credibility, on-level factor and NCCI modification | Finite number | NaN |
| Claim capacity | 256 | Zero on a caught unwind |
| Amount and medical-only addresses | Nonzero addresses within the instance | Null on a caught unwind |

The credibility formula retains its documented limit of one for infinite observed volume. The NCCI batch count is an unsigned 32-bit argument. JavaScript converts values to integers before the module sees them, so the caller must validate counts before conversion. A count above 256 fails before any claim is read. Only the requested prefix is consumed, with any nonzero medical-only flag treated as true.

Thread-local cells replace the mutable globals and raw pointer reads. The host still receives the same typed pointers. The browser and Rust slice entry points now stream claims through one [NCCI implementation](../src/experience/ncci_erp.rs). Neither a temporary claim vector nor pointer arithmetic is required. Adding ballast to expected losses of 10³⁰⁸ with an equal ballast previously returned a modification of zero for an empty batch with unit excess weight. Scaling both sums by the same power of two restores the correct result of 0.50.

## Limits of panic handling

The native guard catches Rust panics on unwind-enabled builds. It also guards disposal of a panic payload whose destructor panics. A second ordinary string payload is released. An arbitrary second custom payload is deliberately retained to prevent a further destructor panic crossing the C boundary.

The browser target uses `panic=abort`. A direct guard in MIR does not catch a WebAssembly trap, allocation failure or abort. Input validation and bounded memory access handle expected failures. Hosts should discard an instance that unexpectedly traps. The exported memory contract still requires the caller to avoid concurrent writes, use the correct instance and recreate views after memory growth.

## Runtime verification

* The Node smoke test checks the two buffers for bounds, overlap, alignment and stability across memory growth. It checks empty, full, oversized and invalid batches, stale tails, nonzero flags, ERA on and off, recovery and isolation across instances.
* All 34 floating-point argument positions were probed with NaN and both infinities. Each probe was followed by a repeat of the valid call. The documented infinite-volume limit is checked separately from the error cases.
* A local comparison with the preceding sprint's release build matched all 12 export names and arities. Across 257 inputs, all eight scalar calculations and two NCCI batches per input matched exactly, for 2,570 matching results. The batches covered lengths 0 through 256 with alternating medical flags and both ERA settings.
* Both boundary tests passed under Miri with leak checking enabled. The initial run caught a leaked nested panic message and a rounding difference in the NCCI scale. The final code releases ordinary nested messages and forms the decimal scale by integer exponentiation.
* All 286 native tests passed with all features and ignored cases enabled, plus 12 doctests. Formatting, Clippy, rustdoc, examples, Rust 1.97, package verification and the release WASM smoke test passed. The 1,193 default-feature API signatures, paths and kinds matched the preceding sprint in both directions.

## Compiler verification

The static graph dated 03:29:54 UTC had eight explicit export functions. The live source, emitted MIR and runtime export table supplied the four generated functions. The graph lacked the sibling runner's implementation, which was checked directly.

The initial runner reported 28 panic candidates. Each of two builds contained 12 calls to `std::panic::catch_unwind`, another call during panic payload disposal and one `AssertUnwindSafe` type declaration. The scanner matched the namespace substring `::panic`. It also listed a test-only C function as a missing production symbol. The native test now exercises the guard directly, without declaring a synthetic C entry point.

The [runner patch](rk-audit-pricing.patch) distinguishes the two guard paths from panic calls. It checks every occurrence in a statement and requires the export body to call the standard guard directly. The negative controls cover indexing assertions, panic formatting, explicit panics, resumed unwinding, unwrap and a helper that merely contains the guard's name. All 11 runner tests passed. The patch also updates the pricing probe's lockfile to 0.4.3.

The screen covers the emitted bodies in these configurations. No manual file sign-offs or broader Stage 1 checkpoint are claimed.

The [final compiler screen](wasm-boundary-mir.tsv) passed with zero panic candidates and zero FFI findings in each configuration. The guarded function names in native all-feature and WASM MIR matched the previous list of 12 exactly. The semantic pass covered all 73 scoped Rust files in the native and Windows test builds. Stage 0, allocation, scaling, Windows cross-compilation, WASM build and smoke checks passed. The default-feature property task passed 282 tests and skipped one.

| Evidence | Identifier |
| --- | --- |
| Database | `target/rk-audit/release-043/audit.sqlite` |
| Measured tree before this report and review index update | `b56fdd0e43e7a1b63f34f7f6d00324e81e7f687e` |
| Snapshot | `42f59f9c3024f9d8ab943165dece24292eac7b19ff69975db9b036d18f4a328b` |
| Stage 0 attestation | `571641acbc8dba8b5dc0a63321ec91dfdeade0d1ebe41bf938a3820cdd084306` |
| Runner SHA-256 | `61beb333538ce652b9aa484e776755ce91f6afab0de84d9d6d13c02286fdb9e0` |
| Local release WASM SHA-256 before Binaryen | `a4214e01b8bb321c33ef664eca900f082b807af9cd295e7e888099498e60163f` |
