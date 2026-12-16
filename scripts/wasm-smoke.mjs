#!/usr/bin/env node
/**
 * Runtime smoke test for the compiled wasm32-unknown-unknown C-ABI binary.
 *
 * Usage:
 *   node scripts/wasm-smoke.mjs [path/to/pricing_kernels.wasm]
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import zlib from "node:zlib";

const wasmPath =
  process.argv[2] ?? "target/wasm32-unknown-unknown/release/pricing_kernels.wasm";

const bytes = fs.readFileSync(wasmPath);
const gzipBytes = zlib.gzipSync(bytes, { level: 9 }).length;

const { instance, module } = await WebAssembly.instantiate(bytes);
const e = instance.exports;

const requiredExports = [
  "memory",
  "pk_max_claims",
  "pk_claim_amounts_ptr",
  "pk_claim_med_only_ptr",
  "pk_ilf_lomax",
  "pk_ilf_lognormal",
  "pk_ilf_gamma",
  "pk_ilf_spliced_gamma_pareto",
  "pk_mbbefd_swiss_re_g",
  "pk_mbbefd_layer_factor",
  "pk_classical_credibility",
  "pk_parallelogram_olf",
  "pk_ncci_experience_mod",
];

for (const name of requiredExports) {
  assert.ok(name in e, `Missing WASM export: ${name}`);
}

const assertClose = (actual, expected, tol, label) => {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= tol,
    `${label}: expected ${expected} ± ${tol}, got ${actual}`,
  );
};

// 1. Scratch buffer capacity
const maxClaims = e.pk_max_claims();
assert.equal(maxClaims, 256);
const amountsPtr = e.pk_claim_amounts_ptr();
const flagsPtr = e.pk_claim_med_only_ptr();
assert.ok(amountsPtr > 0 && flagsPtr > 0);
assert.equal(amountsPtr % Float64Array.BYTES_PER_ELEMENT, 0);
const amountsEnd = amountsPtr + maxClaims * Float64Array.BYTES_PER_ELEMENT;
const flagsEnd = flagsPtr + maxClaims;
assert.ok(amountsEnd <= flagsPtr || flagsEnd <= amountsPtr, "Claim buffers overlap");
assert.ok(Math.max(amountsEnd, flagsEnd) <= e.memory.buffer.byteLength);

// 2. Increased Limit Factors (Lomax & Lognormal)
const ilfLomax = e.pk_ilf_lomax(2.5, 50_000.0, 500_000.0, 100_000.0);
assert.ok(Number.isFinite(ilfLomax) && ilfLomax > 1.0, `Invalid Lomax ILF: ${ilfLomax}`);
assertClose(e.pk_ilf_lomax(2.5, 50_000.0, 100_000.0, 100_000.0), 1.0, 1e-12, "Lomax ILF at basic limit");

const ilfLognorm = e.pk_ilf_lognormal(11.0, 1.0, 500_000.0, 100_000.0);
assert.ok(Number.isFinite(ilfLognorm) && ilfLognorm > 1.0, `Invalid Lognormal ILF: ${ilfLognorm}`);
// Gamma with shape one is exponential. The ratio at twice the base is 1 + exp(-1).
assertClose(e.pk_ilf_gamma(1, 100, 200, 100), 1 + Math.exp(-1), 1e-12, "Gamma ILF");
assertClose(e.pk_ilf_spliced_gamma_pareto(2, 100, 250, 2.5, 300, 300), 1, 1e-12, "Spliced ILF at base");

// 3. Swiss Re / Bernegger MBBEFD exposure curve & layer factor
const gHalf = e.pk_mbbefd_swiss_re_g(3.0, 0.5);
assert.ok(Number.isFinite(gHalf) && gHalf > 0.5 && gHalf < 1.0, `Invalid MBBEFD G(0.5): ${gHalf}`);
const layerFactor = e.pk_mbbefd_layer_factor(3.0, 250_000.0, 500_000.0, 1_000_000.0);
assert.ok(Number.isFinite(layerFactor) && layerFactor > 0.0 && layerFactor < 1.0, `Invalid MBBEFD layer factor: ${layerFactor}`);

// 4. Classical credibility
assertClose(e.pk_classical_credibility(1082.0, 1082.0), 1.0, 1e-12, "Full credibility");
assertClose(e.pk_classical_credibility(1082.0, 270.5), 0.5, 1e-12, "Quarter volume -> Z=0.5");

// 5. Parallelogram on-level factor
const olf = e.pk_parallelogram_olf(2025.0, 2025.5, 1.10);
assert.ok(Number.isFinite(olf) && olf > 1.0 && olf < 1.10, `Invalid parallelogram OLF: ${olf}`);

// 6. NCCI Experience Mod via static WASM scratch buffers
const amounts = new Float64Array(e.memory.buffer, amountsPtr, maxClaims);
const medOnly = new Uint8Array(e.memory.buffer, flagsPtr, maxClaims);
amounts.set([5_000.0, 32_000.0, 12_500.0]);
medOnly.set([1, 0, 0]);
const mod = e.pk_ncci_experience_mod(18_500.0, 80_000.0, 0.30, 0.20, 25_000.0, 1, 3);
// Primary 32,500 + weighted excess 2,700 + expected excess 44,800 + ballast 25,000.
assertClose(mod, 1, 0, "NCCI experience mod");
const batch = (n) => e.pk_ncci_experience_mod(18_500, 80_000, 0.30, 0.20, 25_000, 1, n);
assert.ok(Number.isNaN(batch(maxClaims + 1)), "Over-capacity batch should return NaN");
amounts.fill(0);
medOnly.fill(0);
amounts[maxClaims - 1] = Number.NaN;
assert.ok(Number.isNaN(batch(maxClaims)), "Last scratch slot must be validated");
assertClose(batch(maxClaims - 1), 0.66, 0, "Shorter batch ignores stale scratch tail");
amounts[maxClaims - 1] = 0;
assertClose(batch(maxClaims), 0.66, 0, "Full capacity recovers after invalid input");
assert.ok(Number.isNaN(batch(0xffff_ffff)));
assertClose(batch(0), 0.66, 0, "Empty batch");
assertClose(e.pk_ncci_experience_mod(1, 1e308, 0.5, 1, 1e308, 0, 0), 0.5, 0, "Large ballast");

// A host must refresh views after memory growth. The two addresses stay stable.
e.memory.grow(1);
assert.equal(e.pk_claim_amounts_ptr(), amountsPtr);
assert.equal(e.pk_claim_med_only_ptr(), flagsPtr);
const refreshed = new Float64Array(e.memory.buffer, amountsPtr, maxClaims);
const flags = new Uint8Array(e.memory.buffer, flagsPtr, maxClaims);
const single = (exports, era) => exports.pk_ncci_experience_mod(100, 100, 0.5, 1, 0, era, 1);
for (const value of [-1, NaN, Infinity, -Infinity]) {
  refreshed[0] = value;
  assert.ok(Number.isNaN(single(e, 1)));
}
refreshed[0] = 100;
flags[0] = 255;
assertClose(single(e, 1), 0.30, 0, "Nonzero medical flag");
assertClose(single(e, 0), 1, 0, "ERA disabled");
const other = await WebAssembly.instantiate(module);
assertClose(single(other.exports, 1), 0, 0, "Independent scratch buffers");
assertClose(single(e, 1), 0.30, 0, "Original instance retained its claims");

// 7. Invalid inputs return NaN rather than trapping
assert.ok(Number.isNaN(e.pk_ilf_lomax(-1.0, 50_000.0, 500_000.0, 100_000.0)), "Negative alpha should return NaN");
assert.ok(Number.isNaN(e.pk_classical_credibility(0.0, 100.0)), "Zero full_standard should return NaN");
assert.ok(Number.isNaN(e.pk_mbbefd_swiss_re_g(-1.0, 0.5)), "Negative c should return NaN");

// Check every floating-point input independently, including the macro exports.
const probes = {
  pk_ilf_lomax: [2, 100, 200, 100],
  pk_ilf_lognormal: [3, 1, 200, 100],
  pk_ilf_gamma: [1, 100, 200, 100],
  pk_ilf_spliced_gamma_pareto: [2, 100, 250, 2.5, 300, 100],
  pk_mbbefd_swiss_re_g: [3, 0.5],
  pk_mbbefd_layer_factor: [3, 10, 20, 100],
  pk_classical_credibility: [100, 25],
  pk_parallelogram_olf: [2025, 2025.5, 1.10],
  pk_ncci_experience_mod: [100, 100, 0.5, 1, 0, 1, 1],
};
for (const [name, args] of Object.entries(probes)) {
  const expected = e[name](...args);
  assert.ok(Number.isFinite(expected), name);
  const floatCount = name === "pk_ncci_experience_mod" ? 5 : args.length;
  for (let i = 0; i < floatCount; i++) {
    for (const bad of [NaN, Infinity, -Infinity]) {
      const invalid = [...args];
      invalid[i] = bad;
      const result = e[name](...invalid);
      if (name === "pk_classical_credibility" && i === 1 && bad === Infinity) {
        assert.equal(result, 1); // Documented limit at infinite observed volume.
      } else {
        assert.ok(Number.isNaN(result), `${name} argument ${i} accepted ${bad}`);
      }
      assert.equal(e[name](...args), expected, `${name} failed to recover`);
    }
  }
}

console.log(
  `WASM smoke test passed (${wasmPath}: ${bytes.length.toLocaleString()} bytes raw, ${gzipBytes.toLocaleString()} bytes gzip)`,
);
console.log(
  `  Lomax ILF = ${ilfLomax.toFixed(4)}, MBBEFD G(0.5) = ${gHalf.toFixed(4)}, NCCI mod = ${mod.toFixed(4)}`,
);
