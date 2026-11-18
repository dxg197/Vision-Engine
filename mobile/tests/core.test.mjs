// Parity tests: the JS core must reproduce the Python station on the same SKU and features.
// Run: node --test mobile/tests/   (Node >= 18). Goldens: python scripts/mobile_golden.py mobile/tests/golden.json
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import * as core from "../core.js";

const here = fileURLToPath(new URL(".", import.meta.url));
const G = JSON.parse(readFileSync(here + "golden.json", "utf8"));
const f32 = (s) => { const b = Buffer.from(s, "base64"); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const D = G.dim;
const close = (a, b, rel = 1e-4) => Math.abs(a - b) <= rel * Math.max(Math.abs(a), Math.abs(b), 1e-30);

test("dequantised bank is bit-identical to Python", () => {
  const sku = core.Sku.fromJSON(G.sku), ref = f32(G.bank_dequantised);
  assert.equal(sku.bank.length, ref.length);
  for (let i = 0; i < ref.length; i++) assert.equal(sku.bank[i], ref[i], `row value ${i}`);
});

test("scores, verdicts and heat match Python on a Python-built SKU", () => {
  const sku = core.Sku.fromJSON(G.sku);
  G.test_patches.forEach((p, i) => {
    const v = core.inspect(sku, f32(p));
    assert.ok(close(v.score, G.scores[i]), `score ${i}: js ${v.score} py ${G.scores[i]}`);
    assert.equal(v.passed, G.passed[i], `verdict ${i}`);
    const h = f32(G.heat[i]);
    for (let k = 0; k < h.length; k += 37) assert.ok(close(v.heat[k], h[k], 1e-3) || Math.abs(v.heat[k] - h[k]) < 1e-4);
  });
  const planted = core.Sku.fromJSON({ ...G.sku, threshold: G.sku.threshold * 1e6 });   // planted: verdicts must move
  assert.ok(G.test_patches.every(p => core.inspect(planted, f32(p)).passed));
});

test("threshold retune matches Python, including the false-alarm cap", () => {
  for (const c of G.retune_cases) {
    const sku = core.Sku.fromJSON(G.sku);
    Object.assign(sku, { goodScores: c.goods, okScores: [], defectScores: c.defects, maxFar: c.max_far, threshold: 10 });
    core.retune(sku);
    assert.ok(close(sku.threshold, c.threshold, 1e-9), `far ${c.max_far}: js ${sku.threshold} py ${c.threshold}`);
  }
});

test("JS enrolment behaves like Python's on the same features", () => {
  const feats = G.train_patches.map(f32);
  const sku = core.enroll("G-1", feats, { dim: D, fingerprint: G.sku.fingerprint, spec: G.sku.spec, budget: 300 });
  assert.ok(sku.threshold > 0.5 * G.sku.threshold && sku.threshold < 2 * G.sku.threshold,
    `threshold js ${sku.threshold} vs py ${G.sku.threshold}`);
  const agree = G.test_patches.filter((p, i) => core.inspect(sku, f32(p)).passed === G.passed[i]).length;
  assert.ok(agree >= G.test_patches.length - 2, `verdict agreement ${agree}/${G.test_patches.length}`);
  writeFileSync(here + "js_sku.json", JSON.stringify(sku.toJSON()));        // read back by the Python test
  writeFileSync(here + "js_scores.json", JSON.stringify(G.test_patches.map(p => core.inspect(sku, f32(p)).score)));
});

test("mark OK teaches the bank and persists through JSON", () => {
  const sku = core.Sku.fromJSON(G.sku);
  sku.bankBudget = 2000;              // room for every correction (with budget 300 the trim keeps only half of them, as in Python)
  const goods = G.test_patches.map(f32).filter((_, i) => G.test_labels[i] === 0);
  const worst = goods.reduce((a, b) => (core.inspect(sku, a).ratio > core.inspect(sku, b).ratio ? a : b));
  const before = core.inspect(sku, worst).ratio, rec = core.markOk(sku, [worst]);
  assert.ok(rec.added_patches > 0 && sku.version === 2);
  const again = core.Sku.fromJSON(JSON.parse(JSON.stringify(sku.toJSON())));
  const after = core.inspect(again, worst).ratio;
  assert.ok(after <= 0.52 && after < before, `ratio ${before} -> ${after}`);
});

test("mark defect lowers the threshold only on a miss", () => {
  const sku = core.Sku.fromJSON(G.sku);
  const bad = f32(G.test_patches[G.test_labels.indexOf(1)]);
  sku.threshold = 1e9;                                                      // planted: everything passes
  assert.equal(core.markDefect(sku, [bad]).missed, 1);
  assert.ok(sku.threshold < 1e9);
  const t = sku.threshold;
  assert.equal(core.markDefect(sku, [bad]).missed, 0);
  assert.equal(sku.threshold, t);
});

test("bundles verify hashes and the model fingerprint", async () => {
  const sku = core.Sku.fromJSON(G.sku), fp = G.sku.fingerprint;
  const b = await core.exportBundle([sku], fp);
  const [back] = await core.importBundle(JSON.parse(JSON.stringify(b)), fp);
  assert.equal(back.sku, "G-1");
  await assert.rejects(core.importBundle(b, "other-model"), /built for model/);
  const bad = JSON.parse(JSON.stringify(b));
  bad.skus["G-1"] = bad.skus["G-1"].replace('"version":1', '"version":9');   // planted tamper
  await assert.rejects(core.importBundle(bad, fp), /damaged/);
});
