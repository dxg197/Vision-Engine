// Cross-language evidence parity: JS must hash records exactly like vision_engine/evidence.py, apply the same outcome
// policy, and produce chains Python can verify (tests/test_mobile_parity.py reads js_results.json).
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import * as core from "../core.js";

const here = fileURLToPath(new URL(".", import.meta.url));
const G = JSON.parse(readFileSync(here + "evidence_golden.json", "utf8"));

test("canonical JSON and record hashes match Python byte for byte", async () => {
  for (const g of G.records) {
    assert.equal(core.canonical(g.record), g.canonical);
    assert.equal(await core.recordHash(g.record), g.record_hash);
  }
  assert.throws(() => core.canonical({ x: NaN }));                       // planted: NaN has no canonical form
});

test("outcome policy matches Python", () => {
  for (const c of G.decide) {
    const r = core.decide(...c.args);
    assert.equal(r.outcome, c.outcome);
    assert.deepEqual(r.flags, c.flags);
  }
});

test("chains verify, and edits, deletions and swaps are caught", async () => {
  let prev = null;
  const recs = [];
  for (let i = 0; i < 4; i++) {
    const r = await core.chainRecord({ schema: core.RESULT_SCHEMA, request_id: "req-" + i, result_id: "res-" + i,
      station_id: "stn-test", outcome: i % 2 ? "pass" : "suspect", measurements: { ratio: 0.5 + i / 3 } }, prev);
    recs.push(r);
    prev = r;
  }
  assert.deepEqual(await core.verifyChain(recs), { ok: true, records: 4, firstError: null });
  writeFileSync(here + "js_results.json", JSON.stringify({ station: { station_id: "stn-test", signing: { alg: "none" } }, records: recs }));
  const edited = structuredClone(recs);
  edited[1].measurements.ratio = 0.01;                                    // planted: edit
  assert.match((await core.verifyChain(edited)).firstError.reason, /content changed/);
  assert.match((await core.verifyChain([recs[0], recs[2], recs[3]])).firstError.reason, /chain broken/);          // deletion
  assert.match((await core.verifyChain([recs[0], recs[2], recs[1], recs[3]])).firstError.reason, /chain broken/); // swap
});
