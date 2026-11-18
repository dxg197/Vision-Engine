// Runs the station core off the main thread: enrolment (coreset + calibration) takes seconds on a phone.
import * as core from "./core.js";

const skus = new Map();      // name -> core.Sku (hot cache)

function get(json) {
  let s = skus.get(json.sku);
  if (!s || s.version !== json.version) { s = core.Sku.fromJSON(json); skus.set(json.sku, s); }
  return s;
}

self.onmessage = async ({ data: { id, op, args } }) => {
  try {
    let out;
    if (op === "enroll") {
      const s = core.enroll(args.name, args.feats, args.opts);
      skus.set(s.sku, s); out = { sku: s.toJSON(), summary: s.summary() };
    } else if (op === "inspect") {
      const s = get(args.sku), v = core.inspect(s, args.patches, args.pixelStd);
      out = { passed: v.passed, score: v.score, ratio: v.ratio, threshold: v.threshold, heat: v.heat,
        outcome: v.outcome, flags: v.flags, medianRatio: v.medianRatio, reviewBand: s.reviewBand ?? 0.15 };
    } else if (op === "markOk") {
      const s = get(args.sku), rec = core.markOk(s, [args.patches]); out = { rec, sku: s.toJSON() };
    } else if (op === "markDefect") {
      const s = get(args.sku), rec = core.markDefect(s, [args.patches]); out = { rec, sku: s.toJSON() };
    } else if (op === "setMaxFar") {
      const s = get(args.sku); s.maxFar = args.maxFar; core.retune(s); out = { sku: s.toJSON() };
    } else if (op === "exportBundle") {
      out = await core.exportBundle(args.skus.map(j => core.Sku.fromJSON(j)), args.fingerprint);
    } else if (op === "importBundle") {
      out = (await core.importBundle(args.bundle, args.fingerprint)).map(s => s.toJSON());
    } else throw new Error(`unknown op ${op}`);
    self.postMessage({ id, ok: true, out });
  } catch (e) {
    self.postMessage({ id, ok: false, error: e.message || String(e) });
  }
};
