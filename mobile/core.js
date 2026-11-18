// Inspection Station core for phones, tablets and glasses. Pure JS with no DOM and no dependencies, so it runs in a
// Web Worker, in the page, and in Node for the parity tests.
//
// It mirrors vision_engine/station.py:
//   - per-SKU bank: a greedy k-center coreset of patch features, stored as uint8 codes with a per-dimension lo/scale,
//     always scored in its dequantised form;
//   - image score: the largest distance from any patch to its nearest bank row;
//   - enrolment threshold, from good parts only: k-fold scores, mean + z*sd, never below the highest of those scores;
//   - mark OK: patches farther than novelty*threshold join the bank; corrections are kept first when the bank is
//     trimmed back to budget, but take at most half of it;
//   - mark defect: the threshold is re-picked to catch as many confirmed defects as possible while the false-alarm
//     rate on labelled good parts stays <= maxFar (ties go to the higher threshold).
// SKU files use the JSON format "ve-station-sku-json/1", which Python reads and writes with SkuModel.to_json/from_json.
//
// One deliberate difference from Python: the coreset runs on a seeded random pool of at most `pool` patches (default
// 6000), so enrolment takes seconds on a phone. Bank selection is therefore not bit-identical to Python, but scoring a
// given bank is (the parity tests check this).

export const SKU_FORMAT = "ve-station-sku-json/1";

// ---------------------------------------------------------------------------------------------- utilities ----
export function mulberry32(seed) {                       // small, seedable PRNG
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled(n, rnd) {
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  return idx;
}

function gather(feats, D, rows) {                        // rows: array of row indices -> Float32Array
  const out = new Float32Array(rows.length * D);
  rows.forEach((r, i) => out.set(feats.subarray(r * D, r * D + D), i * D));
  return out;
}

function concat(arrs) {
  const n = arrs.reduce((s, a) => s + a.length, 0), out = new Float32Array(n);
  let o = 0; for (const a of arrs) { out.set(a, o); o += a.length; }
  return out;
}

const b64e = (u8) => {
  if (typeof Buffer !== "undefined") return Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString("base64");
  let s = ""; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
};
const b64d = (s) => {
  if (typeof Buffer !== "undefined") { const b = Buffer.from(s, "base64"); return new Uint8Array(b.buffer, b.byteOffset, b.length).slice(); }
  const bin = atob(s), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8;
};

// ------------------------------------------------------------------------------------------ quantisation ----
export function quantise(bank, D) {
  const N = bank.length / D, lo = new Float32Array(D).fill(Infinity), hi = new Float32Array(D).fill(-Infinity);
  for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) {
    const v = bank[i * D + d]; if (v < lo[d]) lo[d] = v; if (v > hi[d]) hi[d] = v;
  }
  const scale = new Float32Array(D);
  for (let d = 0; d < D; d++) scale[d] = Math.max((hi[d] - lo[d]) / 255, 1e-8);
  const codes = new Uint8Array(N * D);
  for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) {
    codes[i * D + d] = Math.min(255, Math.max(0, Math.round((bank[i * D + d] - lo[d]) / scale[d])));
  }
  return { codes, lo, scale };
}

export function dequantise(codes, lo, scale, D) {
  const out = new Float32Array(codes.length);
  for (let i = 0; i < codes.length; i++) { const d = i % D; out[i] = Math.fround(codes[i] * scale[d]) + lo[d]; }
  return out;
}

const roundTrip = (bank, D) => { const q = quantise(bank, D); return dequantise(q.codes, q.lo, q.scale, D); };

// ---------------------------------------------------------------------------------------------- distances ----
function sqNorms(x, D) {
  const n = x.length / D, out = new Float32Array(n);
  for (let i = 0; i < n; i++) { let s = 0; for (let d = 0; d < D; d++) { const v = x[i * D + d]; s += v * v; } out[i] = s; }
  return out;
}

/** Nearest-bank distance for every patch: Float32Array(P). */
export function nnDist(patches, bank, D, bankNorms = null) {
  const P = patches.length / D, N = bank.length / D, bn = bankNorms || sqNorms(bank, D), out = new Float32Array(P);
  for (let p = 0; p < P; p++) {
    const po = p * D; let pn = 0;
    for (let d = 0; d < D; d++) pn += patches[po + d] * patches[po + d];
    let best = Infinity;
    for (let i = 0; i < N; i++) {
      const bo = i * D; let dot = 0;
      for (let d = 0; d < D; d++) dot += patches[po + d] * bank[bo + d];
      const s = pn - 2 * dot + bn[i]; if (s < best) best = s;
    }
    out[p] = Math.sqrt(Math.max(best, 0));
  }
  return out;
}

const maxOf = (a) => { let m = -Infinity; for (const v of a) if (v > m) m = v; return m; };

// ------------------------------------------------------------------------------------------------ coreset ----
/** Greedy k-center over rows of feats (N x D). `forced` rows (Float32Array) are selected first and returned first. */
export function coreset(feats, D, n, seed = 0, forced = null) {
  const N = feats.length / D, nf = forced ? forced.length / D : 0;
  if (n - nf <= 0) return forced ? forced.slice(0, n * D) : new Float32Array(0);
  if (N <= n - nf) return forced ? concat([forced, feats]) : feats.slice();
  const sq = sqNorms(feats, D), mind = new Float32Array(N);
  const distTo = (vec, vn) => {
    for (let i = 0; i < N; i++) {
      const o = i * D; let dot = 0;
      for (let d = 0; d < D; d++) dot += feats[o + d] * vec[d];
      const s = Math.max(sq[i] - 2 * dot + vn, 0); if (s < mind[i]) mind[i] = s;
    }
  };
  mind.fill(Infinity);
  const sel = [];
  if (nf) { const fn = sqNorms(forced, D); for (let j = 0; j < nf; j++) distTo(forced.subarray(j * D, j * D + D), fn[j]); }
  else { const first = Math.floor(mulberry32(seed)() * N); sel.push(first); distTo(feats.subarray(first * D, first * D + D), sq[first]); }
  while (sel.length < n - nf) {
    let bi = 0, bv = -1; for (let i = 0; i < N; i++) if (mind[i] > bv) { bv = mind[i]; bi = i; }
    sel.push(bi); distTo(feats.subarray(bi * D, bi * D + D), sq[bi]);
  }
  const picked = gather(feats, D, sel);
  return forced ? concat([forced, picked]) : picked;
}

function poolOf(feats, D, pool, seed) {
  const N = feats.length / D;
  if (N <= pool) return feats;
  return gather(feats, D, shuffled(N, mulberry32(seed ^ 0x9E3779B9)).slice(0, pool));
}

function buildBank(featsList, D, budget, seed, pool) {
  const all = concat(featsList), b = coreset(poolOf(all, D, pool, seed), D, Math.min(budget, all.length / D), seed);
  return roundTrip(b, D);                                 // calibrate against exactly what will be stored
}

// ----------------------------------------------------------------------------------------------- SKU model ----
export class Sku {
  constructor(o) { Object.assign(this, o); this._bank = null; this._norms = null; }

  get bank() {
    if (!this._bank) { this._bank = dequantise(this.codes, this.lo, this.scale, this.dim); this._norms = sqNorms(this._bank, this.dim); }
    return this._bank;
  }

  setBank(bank) { Object.assign(this, quantise(bank, this.dim)); this.rows = bank.length / this.dim; this._bank = null; }

  log(event, extra = {}) { this.events.push({ t: Date.now() / 1000, event, version: this.version, ...extra }); }

  bytes() { return this.codes.length + 8 * this.dim; }

  summary() {
    return {
      sku: this.sku, version: this.version, rows: this.rows, kb: Math.round(this.bytes() / 102.4) / 10,
      threshold: this.threshold, nEnrolled: (this.events.find(e => e.event === "enroll") || {}).n_images || 0,
      nOk: this.events.filter(e => e.event === "mark_ok").length,
      nDefect: this.events.filter(e => e.event === "mark_defect").length,
    };
  }

  toJSON() {
    return {
      format: SKU_FORMAT, sku: this.sku, fingerprint: this.fingerprint, spec: this.spec, dim: this.dim, rows: this.rows,
      threshold: this.threshold, bank_budget: this.bankBudget, version: this.version, max_far: this.maxFar, review_band: this.reviewBand ?? 0.15,
      good_scores: this.goodScores, ok_scores: this.okScores.slice(-500), defect_scores: this.defectScores.slice(-500),
      events: this.events.slice(-200), codes: b64e(this.codes), lo: b64e(new Uint8Array(this.lo.buffer.slice(0))),
      scale: b64e(new Uint8Array(this.scale.buffer.slice(0))),
    };
  }

  static fromJSON(j) {
    if (j.format !== SKU_FORMAT) throw new Error(`not a SKU file (format ${j.format})`);
    return new Sku({
      sku: j.sku, fingerprint: j.fingerprint, spec: j.spec, dim: j.dim, rows: j.rows, threshold: j.threshold,
      bankBudget: j.bank_budget, version: j.version, maxFar: j.max_far ?? 0.05, reviewBand: j.review_band ?? 0.15, goodScores: j.good_scores || [],
      okScores: j.ok_scores || [], defectScores: j.defect_scores || [], events: j.events || [],
      codes: b64d(j.codes), lo: new Float32Array(b64d(j.lo).buffer), scale: new Float32Array(b64d(j.scale).buffer),
    });
  }
}

// ----------------------------------------------------------------------------------------------- operations ----
/** Score one image's patches (Float32Array P*D) against a SKU. heat = per-patch distance / threshold. */
// Outcome policy, identical to vision_engine/station.py `decide`. Abstention is checked first, so an image the station
// cannot judge is never reported as a pass or a fail.
export const LOW_CONTRAST_STD = 4.0, UNFAMILIAR_MEDIAN_RATIO = 0.8;   // tuned on VisA; see vision_engine/station.py
export function decide(ratio, medianRatio, pixelStd, reviewBand) {
  const flags = [];
  if (pixelStd < LOW_CONTRAST_STD) flags.push("low_contrast_image");
  if (medianRatio > UNFAMILIAR_MEDIAN_RATIO) flags.push("image_unlike_enrolled_product");
  if (flags.length) return { outcome: "abstain", flags };
  if (ratio > 1.0) return { outcome: "suspect", flags };
  if (ratio > 1.0 - reviewBand) return { outcome: "review", flags: ["near_threshold"] };
  return { outcome: "pass", flags };
}

function median(a) {
  const s = Float32Array.from(a).sort(), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : s[n / 2 - 1];          // lower median, as torch.median
}

/** pixelStd: std of the analysed image's pixels (0..255); defaults to "contrast fine" when unknown. */
export function inspect(sku, patches, pixelStd = 255) {
  const bank = sku.bank, d = nnDist(patches, bank, sku.dim, sku._norms), score = maxOf(d);
  const heat = new Float32Array(d.length); for (let i = 0; i < d.length; i++) heat[i] = d[i] / sku.threshold;
  const ratio = score / sku.threshold, medianRatio = median(heat);
  const { outcome, flags } = decide(ratio, medianRatio, pixelStd, sku.reviewBand ?? 0.15);
  return { passed: score <= sku.threshold, score, threshold: sku.threshold, ratio, heat, outcome, flags, medianRatio };
}

/** Good-only threshold from cross-fold scores (see Python `_calibrate`). featsList: per-image Float32Array(P*D). */
export function calibrate(featsList, D, budget, z = 3, seed = 0, folds = 5, pool = 6000) {
  const n = featsList.length;
  if (n < 4) {
    const bank = buildBank(featsList, D, budget, seed, pool), bn = sqNorms(bank, D);
    const s = featsList.map(f => maxOf(nnDist(f, bank, D, bn)));
    return { threshold: maxOf(s) * 1.5 + 1e-6, scores: s, rule: "in-bank x1.5 (n<4)" };
  }
  const k = Math.min(folds, n), idx = shuffled(n, mulberry32(seed)), scores = new Array(n);
  for (let f = 0; f < k; f++) {
    const hold = idx.filter((_, i) => i % k === f), keep = idx.filter((_, i) => i % k !== f);
    const bank = buildBank(keep.map(i => featsList[i]), D, Math.floor(budget * keep.length / n), seed, pool);
    const bn = sqNorms(bank, D);
    for (const h of hold) scores[h] = maxOf(nnDist(featsList[h], bank, D, bn));
  }
  const mean = scores.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(scores.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
  return { threshold: Math.max(mean + z * sd, maxOf(scores)), scores, rule: `${k}-fold mean+${z}sd, floor max` };
}

export function enroll(name, featsList, { dim, fingerprint, spec, budget = 1000, z = 3, seed = 0, pool = 6000, maxFar = 0.05 }) {
  const t0 = Date.now();
  const cal = calibrate(featsList, dim, budget, z, seed, 5, pool);
  const sku = new Sku({ sku: name, fingerprint, spec, dim, threshold: cal.threshold, bankBudget: budget, version: 1,
    maxFar, goodScores: cal.scores, okScores: [], defectScores: [], events: [] });
  sku.setBank(buildBank(featsList, dim, budget, seed, pool));
  sku.log("enroll", { n_images: featsList.length, bank_rows: sku.rows, threshold: sku.threshold, rule: cal.rule,
    seconds: (Date.now() - t0) / 1000 });
  return sku;
}

export function retune(sku) {
  if (!sku.defectScores.length) return false;
  const g = sku.goodScores.concat(sku.okScores), d = sku.defectScores;
  const all = g.concat(d).sort((a, b) => a - b);
  const cands = [all[0] * 0.99]; for (let i = 1; i < all.length; i++) cands.push((all[i] + all[i - 1]) / 2);
  cands.push(all[all.length - 1] * 1.01);
  const allowed = Math.floor(sku.maxFar * g.length);
  let best = null, bestMiss = Infinity;
  for (const t of cands) {
    if (g.filter(v => v > t).length > allowed) continue;
    const miss = d.filter(v => v <= t).length;
    if (miss < bestMiss || (miss === bestMiss && t > best)) { bestMiss = miss; best = t; }
  }
  if (best === null) return false;
  const changed = Math.abs(best - sku.threshold) > 1e-12;
  sku.threshold = best;
  return changed;
}

export function markOk(sku, patchesList, novelty = 0.5) {
  const D = sku.dim, before = patchesList.map(p => inspect(sku, p).score), news = [];
  for (const p of patchesList) {
    const d = nnDist(p, sku.bank, D, sku._norms), rows = [];
    for (let i = 0; i < d.length; i++) if (d[i] > novelty * sku.threshold) rows.push(i);
    news.push(gather(p, D, rows));
  }
  const add = concat(news), nAdd = add.length / D;
  let bank = nAdd ? concat([sku.bank, add]) : sku.bank;
  if (bank.length / D > 1.25 * sku.bankBudget) {
    const cap = Math.floor(sku.bankBudget / 2);
    const keepNew = nAdd <= cap ? add : coreset(add, D, cap);
    bank = coreset(sku.bank, D, sku.bankBudget, 0, keepNew);
  }
  sku.setBank(bank); sku.version += 1;
  const after = patchesList.map(p => inspect(sku, p).score);
  sku.okScores.push(...after);
  const retuned = retune(sku);
  const rec = { n_images: patchesList.length, added_patches: nAdd, bank_rows: sku.rows, scores_before: before,
    scores_after: after, threshold: sku.threshold, retuned };
  sku.log("mark_ok", rec);
  return rec;
}

export function markDefect(sku, patchesList) {
  const s = patchesList.map(p => inspect(sku, p).score), old = sku.threshold;
  const missed = s.filter(v => v <= old).length;
  sku.defectScores.push(...s);
  if (retune(sku)) sku.version += 1;
  const rec = { n_images: patchesList.length, scores: s, missed, threshold_before: old, threshold_after: sku.threshold };
  sku.log("mark_defect", rec);
  return rec;
}

// ------------------------------------------------------------------------------------------------- bundles ----
async function sha256hex(text) {
  const data = new TextEncoder().encode(text);
  const subtle = (globalThis.crypto && globalThis.crypto.subtle) || (await import("node:crypto")).webcrypto.subtle;
  return Array.from(new Uint8Array(await subtle.digest("SHA-256", data))).map(b => b.toString(16).padStart(2, "0")).join("");
}

/** Bundle = {manifest:{format, fingerprint, files:{sku: {sha256, version}}}, skus:{sku: <json string>}} */
export async function exportBundle(skus, fingerprint) {
  const out = { manifest: { format: "ve-station-bundle-json/1", fingerprint, created: Date.now() / 1000, files: {} }, skus: {} };
  for (const s of skus) {
    const txt = JSON.stringify(s.toJSON());
    out.skus[s.sku] = txt;
    out.manifest.files[s.sku] = { sha256: await sha256hex(txt), version: s.version, bytes: txt.length };
  }
  return out;
}

/** Verifies every hash and the backbone fingerprint before returning anything. */
export async function importBundle(bundle, fingerprint) {
  const m = bundle.manifest;
  if (!m || m.format !== "ve-station-bundle-json/1") throw new Error("not a station bundle");
  if (m.fingerprint !== fingerprint) throw new Error(`bundle was built for model ${m.fingerprint}, this device runs ${fingerprint}`);
  const out = [];
  for (const [name, info] of Object.entries(m.files)) {
    const txt = bundle.skus[name];
    if (typeof txt !== "string" || (await sha256hex(txt)) !== info.sha256) throw new Error(`bundle damaged: ${name}`);
    out.push(Sku.fromJSON(JSON.parse(txt)));
  }
  return out;
}

// ------------------------------------------------------------------------------------------- evidence records ----
// gg-inspection-result/1, hash-chained exactly like vision_engine/evidence.py: record_hash = SHA-256 of the RFC 8785
// canonical JSON of the record without record_hash/signature. JSON.stringify already prints numbers in the ECMAScript form
// JCS requires, so only key order needs handling. Phone records are unsigned (signature: null, station signing alg
// "none"); the chain still makes edits, deletions and reordering detectable.
export const RESULT_SCHEMA = "gg-inspection-result/1";
export function canonical(o) {
  if (o === null || typeof o !== "object") {
    if (typeof o === "number" && !Number.isFinite(o)) throw new Error("NaN/Infinity cannot be canonicalised");
    return JSON.stringify(o);
  }
  if (Array.isArray(o)) return "[" + o.map(canonical).join(",") + "]";
  return "{" + Object.keys(o).sort().map(k => JSON.stringify(k) + ":" + canonical(o[k])).join(",") + "}";
}
export async function sha256Hex(data) {
  const bytes = typeof data === "string" ? new TextEncoder().encode(data) : data;
  const subtle = (globalThis.crypto && globalThis.crypto.subtle) || (await import("node:crypto")).webcrypto.subtle;
  return Array.from(new Uint8Array(await subtle.digest("SHA-256", bytes))).map(b => b.toString(16).padStart(2, "0")).join("");
}
export async function recordHash(rec) {
  const { record_hash, signature, ...body } = rec;
  return sha256Hex(canonical(body));
}
/** Chains rec after `prev` ({record_hash, seq} of the last record, or null). */
export async function chainRecord(rec, prev) {
  const r = { ...rec, seq: prev ? prev.seq + 1 : 1, previous_audit_hash: prev ? prev.record_hash : "genesis" };
  r.record_hash = await recordHash(r);
  r.signature = null;
  return r;
}
export async function verifyChain(records) {
  let prev = "genesis", seq = 0;
  const seen = new Set();
  for (let i = 0; i < records.length; i++) {
    const r = records[i], bad = (reason) => ({ ok: false, records: records.length, firstError: { index: i, reason } });
    if (r.schema !== RESULT_SCHEMA) return bad("unknown schema");
    if (r.previous_audit_hash !== prev) return bad("chain broken");
    if (r.seq !== seq + 1) return bad("sequence gap");
    if ((await recordHash(r)) !== r.record_hash) return bad("record content changed");
    if (seen.has(r.request_id)) return bad("duplicate request_id");
    seen.add(r.request_id); prev = r.record_hash; seq = r.seq;
  }
  return { ok: true, records: records.length, firstError: null };
}
