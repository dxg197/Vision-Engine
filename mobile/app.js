// Inspection Station app: camera, teaching, inspection, feedback, products, activity, settings, glasses mode.
// All analysis runs on this device: the embedder runs on the main thread (ONNX Runtime Web), the station core in a worker.
import { RESULT_SCHEMA, chainRecord, sha256Hex } from "./core.js";
import { Embedder } from "./embedder.js";
import { store } from "./store.js";

// Outcome words the operator sees. Results are decision support: nothing here rejects stock or moves a machine.
const WORD = { pass: "PASS", review: "CHECK", suspect: "FAIL", abstain: "RETAKE" };
const WHY = { low_contrast_image: "Too dark or blank: check the camera and light", image_unlike_enrolled_product: "This doesn't look like the selected product", near_threshold: "Borderline: please check this part" };
const COLOR = { pass: "var(--ok)", review: "var(--accent)", suspect: "var(--no)", abstain: "var(--ink-3)" };

const $ = (s) => document.querySelector(s);
const state = {
  emb: null, skus: new Map(), active: null, mode: "inspect", busy: false, last: null, autoTimer: null,
  teach: null, settings: { maxFar: 0.05, model: "int8", glasses: false }, stream: null,
};

// ---------------------------------------------------------------------------------------------- worker RPC ----
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let rid = 0; const pending = new Map();
worker.onmessage = ({ data }) => { const p = pending.get(data.id); pending.delete(data.id); data.ok ? p.res(data.out) : p.rej(new Error(data.error)); };
const call = (op, args) => new Promise((res, rej) => { const id = ++rid; pending.set(id, { res, rej }); worker.postMessage({ id, op, args }); });

// ------------------------------------------------------------------------------------------------- helpers ----
let toastTimer;
function toast(msg, ms = 2600) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), ms); }
function status(msg, bad = false) { const s = $("#status"); s.textContent = msg; s.classList.toggle("bad", bad); }
function notice(msg) { const n = $("#notice"); n.textContent = msg || ""; n.hidden = !msg; }
const fmtMs = (ms) => `${Math.round(ms)} ms`;
function say(text) { if (state.settings.glasses && "speechSynthesis" in window) { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(text)); } }
function buzz(pattern) { if (navigator.vibrate) navigator.vibrate(pattern); }

// ---------------------------------------------------------------------------------------- evidence records ----
// gg-inspection-result/1, hash-chained in IndexedDB with the same canonical hashing as the desktop station
// (vision_engine/evidence.py verifies phone exports). Phone records are unsigned: signing alg "none".
async function stationId() {
  let id = await store.getSetting("stationId", null);
  if (!id) { id = "stn-" + crypto.randomUUID(); await store.setSetting("stationId", id); }
  return id;
}
function pixelStats(img) {                       // std of RGB values, and the analysed pixels as CHW uint8 for hashing
  const { data } = img, n = img.width * img.height, chw = new Uint8Array(3 * n);
  let s = 0, s2 = 0;
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) { const v = data[4 * i + c]; chw[c * n + i] = v; s += v; s2 += v * v; }
  const m = s / (3 * n);
  return { std: Math.sqrt(Math.max(0, s2 / (3 * n) - m * m) * (3 * n) / (3 * n - 1)), chw };
}
let chainQueue = Promise.resolve();              // records are appended strictly one at a time
function logResult(fields) {
  const job = chainQueue.then(async () => {
    const rec = await chainRecord({
      schema: RESULT_SCHEMA, request_id: "req-" + crypto.randomUUID(), result_id: "res-" + crypto.randomUUID(),
      created_at: new Date().toISOString(), station_id: await stationId(), engine_version: "vision-engine-station-mobile/0.2",
      model_id: `${state.emb.spec.backbone}@${state.emb.size}px/${state.emb.variant}`, model_hash: state.emb.fingerprint,
      operator_id: null, not_measured: ["physical_dimensions", "defect_type", "pose", "surface_deviation"],
      uncertainty: { kind: "none_estimated" }, ...fields }, await store.lastResult());
    await store.addResult(rec);
    return rec;
  });
  chainQueue = job.catch(() => {});
  return job;
}

// ------------------------------------------------------------------------------------------------- camera ----
async function startCamera() {
  if (state.stream) return true;
  if (!navigator.mediaDevices?.getUserMedia) { notice("This browser has no camera access. Use Photo to inspect pictures."); return false; }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 1280 } }, audio: false });
    $("#video").srcObject = state.stream; await $("#video").play().catch(() => {});
    notice(""); return true;
  } catch (e) {
    notice(e.name === "NotAllowedError" ? "Camera blocked. Allow camera access for this site in the browser settings, then reload."
      : e.name === "NotFoundError" ? "No camera found. Use Photo to inspect pictures." : `Camera unavailable: ${e.message}`);
    return false;
  }
}
const videoReady = () => $("#video").videoWidth > 0;

// --------------------------------------------------------------------------------------------- embeddings ----
async function features(source, mode) {
  const img = state.emb.pixels(source, mode);
  const { patches, ms } = await state.emb.embed(Embedder.chw(img));
  return { patches, ms, img };
}
async function fileToBitmap(file) { return createImageBitmap(file); }

// ---------------------------------------------------------------------------------------------- products ----
async function loadProducts() {
  state.skus.clear();
  for (const j of await store.allSkus()) state.skus.set(j.sku, j);
  const want = await store.getSetting("active", null);
  setActive(state.skus.has(want) ? want : [...state.skus.keys()][0] || null);
}
function usable(j) { return j && j.fingerprint === state.emb?.fingerprint; }
function setActive(name) {
  state.active = name; store.setSetting("active", name);
  $("#productName").textContent = name || "No product";
  const j = state.skus.get(name);
  $("#emptyState").hidden = !!name; $("#inspectControls").hidden = !name; hideResult();
  if (j && !usable(j)) notice(`“${name}” was taught with the other model setting. Switch the model in Settings, or teach it again.`);
  else notice("");
  renderProducts();
}
function summary(j) {
  const ev = j.events || [];
  return { taught: (ev.find(e => e.event === "enroll") || {}).n_images || 0, fixes: ev.filter(e => e.event === "mark_ok" || e.event === "mark_defect").length,
    kb: Math.round((j.rows * j.dim + 8 * j.dim) / 102.4) / 10 };
}
function renderProducts() {
  const items = [...state.skus.values()].sort((a, b) => a.sku.localeCompare(b.sku));
  const html = items.map(j => {
    const s = summary(j), ok = usable(j);
    return `<li data-sku="${encodeURIComponent(j.sku)}" class="${j.sku === state.active ? "active" : ""}">
      <div class="grow"><div class="name">${escapeHtml(j.sku)}</div>
      <div class="meta">${s.taught} parts taught · ${s.fixes} corrections · ${s.kb} KB · v${j.version}</div></div>
      ${ok ? '<span class="pill pass">Ready</span>' : '<span class="pill info">Other model</span>'}</li>`;
  }).join("") || `<li><div class="grow meta">No products yet.</div></li>`;
  $("#productList").innerHTML = html; $("#pickerList").innerHTML = html;
}
const escapeHtml = (s) => s.replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// --------------------------------------------------------------------------------------------------- views ----
function show(view) {
  for (const v of ["inspect", "products", "activity", "settings"]) $(`#view-${v}`).hidden = v !== view;
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("on", b.dataset.view === view));
  if (view === "activity") renderActivity();
  if (view === "inspect") startCamera();
  if (view !== "inspect") stopAuto();
}

// ------------------------------------------------------------------------------------------------- inspect ----
function hideResult() { $("#result").hidden = true; $("#verdict").className = "verdict"; clearOverlay(); state.last = null; }
function clearOverlay() { const c = $("#overlay"); c.getContext("2d").clearRect(0, 0, c.width, c.height); }

function drawResult(img, heat, freeze) {
  const c = $("#overlay"), g = c.getContext("2d"), S = img.width, [gh, gw] = state.emb.grid;
  c.width = S; c.height = S; g.clearRect(0, 0, S, S);
  if (freeze) g.putImageData(img, 0, 0);
  const cw = S / gw, ch = S / gh;
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    const a = Math.min(1, Math.max(0, (heat[y * gw + x] - 0.6) / 0.5));
    if (a > 0) { g.fillStyle = `rgba(232,64,72,${0.65 * a})`; g.fillRect(x * cw, y * ch, cw + 0.5, ch + 0.5); }
  }
}

async function inspect(source, mode = "crop") {
  const j = state.skus.get(state.active);
  if (!j || state.busy) return;
  if (!usable(j)) { toast("This product needs the other model setting."); return; }
  state.busy = true; $("#btnInspect").disabled = true;
  try {
    const t0 = performance.now();
    const f = await features(source, mode);
    const px = pixelStats(f.img);
    const v = await call("inspect", { sku: j, patches: f.patches, pixelStd: px.std });
    const total = performance.now() - t0;
    const auto = !!state.autoTimer, word = WORD[v.outcome];
    $("#verdict").className = `verdict ${v.outcome}${auto && !state.settings.glasses ? " small" : ""}`;
    $("#verdict").textContent = word;
    drawResult(f.img, v.heat, !auto && !state.settings.glasses);   // glasses: heat only, black stays see-through
    $("#meterFill").style.width = `${Math.min(100, (v.ratio / 1.5) * 100)}%`;
    $("#meterFill").style.background = COLOR[v.outcome];
    const why = (v.flags || []).map(x => WHY[x]).filter(Boolean)[0];
    $("#resultMeta").textContent = state.settings.glasses
      ? `${word} · ${state.active}`.slice(0, 48)                                            // one line, <= 48 chars (glasses card budget)
      : (why ? why + " · " : "") + `Score ${v.ratio.toFixed(2)} × limit · ${fmtMs(total)} (model ${fmtMs(f.ms)}) · ${state.active} v${j.version}`;
    $("#result").hidden = auto; $("#inspectControls").hidden = !auto && !state.settings.glasses ? true : false;
    if (state.settings.glasses) $("#inspectControls").hidden = false;
    status(`${state.emb.variant} · ${fmtMs(total)}`);
    buzz({ pass: 30, review: [40, 40, 40], suspect: [80, 60, 80], abstain: [20, 20, 20, 20, 20] }[v.outcome]);
    say({ pass: "pass", review: "check", suspect: "fail", abstain: "retake" }[v.outcome]);
    const rec = await logResult({
      operation: "inspect_2d", sku_id: j.sku, sku_version: j.version,
      input_hashes: { analysed_pixels_sha256: await sha256Hex(px.chw) },
      units: "dimensionless anomaly score; 1.0 = this SKU's threshold; not a physical measurement",
      status: v.outcome === "abstain" ? "insufficient_data" : "ok", outcome: v.outcome,
      measurements: { score: +v.score.toFixed(6), threshold: +v.threshold.toFixed(6), ratio: +v.ratio.toFixed(6),
        median_patch_ratio: +v.medianRatio.toFixed(6), review_band: v.reviewBand },
      quality_flags: v.flags, review_status: "unreviewed", reviews_result_id: null,
      provenance: { code: "mobile/core.js", sku_threshold_rule: "good-only cross-fold, retuned by confirmed defects (max_far)" },
    });
    state.last = { patches: f.patches, img: f.img, v, resultId: rec.result_id };
    // A RETAKE can't be taught from: marking another product's part "OK" would teach it into this product's model.
    const retake = v.outcome === "abstain";
    $("#btnOk").hidden = $("#btnDefect").hidden = retake;
    $("#btnNext").textContent = retake ? "Retake" : "Next";
    store.log({ event: "inspect", sku: state.active, version: j.version, passed: v.passed, outcome: v.outcome, result_id: rec.result_id,
      ratio: +v.ratio.toFixed(4), ms: Math.round(total) });
  } catch (e) { toast(`Inspection failed: ${e.message}`); }
  finally { state.busy = false; $("#btnInspect").disabled = false; }
}

function next() { hideResult(); $("#inspectControls").hidden = false; }

async function feedback(kind) {
  const j = state.skus.get(state.active), last = state.last;
  if (!j || !last) return;
  if (last.v.outcome === "abstain") { toast("Retake this one: the station couldn't judge the image."); return; }
  const out = await call(kind === "ok" ? "markOk" : "markDefect", { sku: j, patches: last.patches });
  state.skus.set(j.sku, out.sku); await store.putSku(out.sku);
  await logResult({
    operation: "review", sku_id: j.sku, sku_version: out.sku.version, input_hashes: {}, units: "none", status: "ok", outcome: null,
    measurements: kind === "ok" ? { added_patches: out.rec.added_patches, threshold: +out.sku.threshold.toFixed(6) }
      : { missed: out.rec.missed, threshold: +out.sku.threshold.toFixed(6) },
    quality_flags: [], review_status: kind === "ok" ? "marked_ok" : "confirmed_defect", reviews_result_id: last.resultId || null,
    provenance: { code: "mobile/core.js", action: "operator review; SKU model updated" },
  });
  store.log({ event: kind === "ok" ? "mark_ok" : "mark_defect", sku: j.sku, version: out.sku.version, result_id: last.resultId });
  if (kind === "ok") toast(out.rec.added_patches ? "Learned. Parts like this will pass." : "Noted.");
  else toast(out.rec.missed ? "Missed defect recorded. The station is now stricter." : "Defect confirmed.");
  say(kind === "ok" ? "learned" : "recorded"); renderProducts(); next();
}

function startAuto() {
  stopAuto();
  state.autoTimer = setInterval(() => { if (videoReady() && !state.busy && state.mode === "inspect") inspect($("#video")); }, 1200);
  hideResult(); $("#inspectControls").hidden = false;
}
function stopAuto() { if (state.autoTimer) { clearInterval(state.autoTimer); state.autoTimer = null; $("#autoToggle").checked = false; } }

// --------------------------------------------------------------------------------------------------- teach ----
function startTeach() {
  stopAuto(); show("inspect"); $("#picker").close?.();
  state.mode = "teach"; state.teach = { feats: [] };
  $("#inspectPanel").hidden = true; $("#teachPanel").hidden = false; $("#thumbs").innerHTML = ""; $("#teachName").value = "";
  hideResult(); updateTeach();
}
function updateTeach() {
  const n = state.teach.feats.length;
  $("#teachBadge").hidden = false; $("#teachBadge").textContent = `${n} / 20 good parts`;
  $("#btnTeachDone").disabled = n < 5;
  $("#teachHint").innerHTML = n < 5 ? "Frame one good part inside the square, then tap <b>Good part</b>. Vary position and lighting a little, the way the line does."
    : n < 20 ? `You can finish now. ${20 - n} more parts will make it more reliable.` : "That's plenty. Tap <b>Done</b>.";
}
async function teachAdd(source, mode) {
  if (state.busy) return;
  state.busy = true; $("#btnCapture").disabled = true;
  try {
    const f = await features(source, mode);
    state.teach.feats.push(f.patches);
    const c = document.createElement("canvas"); c.width = c.height = f.img.width; c.getContext("2d").putImageData(f.img, 0, 0);
    const im = new Image(); im.src = c.toDataURL("image/jpeg", 0.6); $("#thumbs").prepend(im);
    buzz(20); updateTeach();
  } catch (e) { toast(`Capture failed: ${e.message}`); }
  finally { state.busy = false; $("#btnCapture").disabled = false; }
}
async function teachDone() {
  const name = $("#teachName").value.trim();
  if (!/^[\w.\- ]{1,40}$/.test(name)) { toast("Give the product a name: letters, numbers, spaces, - _ ."); $("#teachName").focus(); return; }
  if (state.skus.has(name) && !confirm(`Replace the existing product “${name}”?`)) return;
  $("#btnTeachDone").disabled = true; $("#teachBadge").textContent = "Learning…"; status("Learning…");
  try {
    const t0 = performance.now();
    const out = await call("enroll", { name, feats: state.teach.feats, opts: { dim: state.emb.dim, fingerprint: state.emb.fingerprint, spec: state.emb.spec, budget: 1000, maxFar: state.settings.maxFar } });
    await store.putSku(out.sku); state.skus.set(name, out.sku);
    store.log({ event: "enroll", sku: name, n: state.teach.feats.length, seconds: +((performance.now() - t0) / 1000).toFixed(1) });
    endTeach(); setActive(name);
    toast(`${name} is ready. Learned from ${out.summary.nEnrolled} parts in ${((performance.now() - t0) / 1000).toFixed(1)} s.`, 4000);
    status(`${state.emb.variant} · ready`);
  } catch (e) { toast(`Could not learn: ${e.message}`); $("#btnTeachDone").disabled = false; }
}
function endTeach() { state.mode = "inspect"; state.teach = null; $("#teachPanel").hidden = true; $("#inspectPanel").hidden = false; $("#teachBadge").hidden = true; }

// ------------------------------------------------------------------------------------------------ activity ----
async function renderActivity() {
  const ev = await store.recent(500), today = new Date().toDateString();
  const t = ev.filter(e => new Date(e.t).toDateString() === today && e.event === "inspect");
  const oc = (e) => e.outcome || (e.passed ? "pass" : "suspect");          // events from before outcomes existed
  const count = (o) => t.filter(e => oc(e) === o).length;
  const fixes = ev.filter(e => new Date(e.t).toDateString() === today && /mark_/.test(e.event)).length;
  $("#stats").innerHTML = [["Inspected", t.length], ["Passed", count("pass")], ["Check", count("review") + count("abstain")], ["Failed", count("suspect")]]
    .map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join("");
  $("#stats").title = `${fixes} corrections today`;
  $("#activityList").innerHTML = ev.slice(0, 60).map(e => {
    const time = new Date(e.t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const what = e.event === "inspect" ? `<span class="pill ${oc(e)}">${WORD[oc(e)]}</span>`
      : `<span class="pill info">${{ enroll: "Taught", mark_ok: "Marked OK", mark_defect: "Defect", import: "Imported" }[e.event] || e.event}</span>`;
    return `<li>${what}<div class="grow"><div class="name">${escapeHtml(e.sku || "")}</div><div class="meta">${time}${e.ratio ? ` · score ${e.ratio}` : ""}</div></div></li>`;
  }).join("") || "<li><div class='grow meta'>Nothing yet today.</div></li>";
}
async function exportCsv() {
  const ev = await store.recent(100000);
  // Legacy format, kept exactly (Diamond's importer checks it): 7 columns, result = PASS/FAIL meaning score <= threshold.
  // The four-way outcomes and result IDs are in the verifiable Results export instead.
  const rows = [["time", "event", "product", "version", "result", "score", "ms"]].concat(ev.reverse().map(e =>
    [new Date(e.t).toISOString(), e.event, e.sku || "", e.version || "", e.passed === undefined ? "" : (e.passed ? "PASS" : "FAIL"), e.ratio ?? "", e.ms ?? ""]));
  download(`inspection-log-${new Date().toISOString().slice(0, 10)}.csv`, rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n"), "text/csv");
}
async function exportResults() {        // verifiable with vision_engine.evidence.verify_export
  const records = await store.allResults();
  if (!records.length) return toast("No results yet.");
  const out = { format: "gg-inspection-results-export/1", station: { station_id: await stationId(), signing: { alg: "none" } }, records };
  download(`inspection-results-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(out), "application/json");
}
// Native shells (android/, ios/) bundle the app and provide a save bridge; WebViews don't handle blob downloads.
const native = window.StationNative || (window.webkit?.messageHandlers?.saveFile ? { saveFile: (n, t, d) => window.webkit.messageHandlers.saveFile.postMessage({ name: n, type: t, text: d }) } : null);
function download(name, text, type) {
  if (native) { native.saveFile(name, type, text); return; }
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }

// ------------------------------------------------------------------------------------------------ settings ----
async function applySettings() {
  document.body.classList.toggle("glasses", state.settings.glasses);
  $("#setFar").value = String(state.settings.maxFar); $("#setModel").value = state.settings.model; $("#setGlasses").checked = state.settings.glasses;
  if (state.settings.glasses) startVoice(); else stopVoice();
}
async function loadModel() {
  status("Loading model…");
  try {
    state.emb = await Embedder.load(state.settings.model);
    status(`${state.emb.variant} · ready`);
    $("#about").textContent = `Model ${state.emb.spec.backbone} ${state.emb.variant} · ${state.emb.size}px · fingerprint ${state.emb.fingerprint}. Runs offline on this device; photos are never stored or sent.`;
  } catch (e) { status("Model failed to load", true); notice(`The model could not be loaded: ${e.message}. Reload to try again.`); throw e; }
}

// -------------------------------------------------------------------------------------------- voice (glasses) ----
let recog = null;
function startVoice() {
  const R = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!R || recog) return;
  recog = new R(); recog.continuous = true; recog.interimResults = false; recog.lang = "en-US";
  recog.onresult = (e) => {
    const said = e.results[e.results.length - 1][0].transcript.toLowerCase();
    if (/\binspect|check|scan\b/.test(said)) $("#btnInspect").click();
    else if (/\b(good|okay|ok|fine)\b/.test(said)) $("#btnOk").click();
    else if (/\bdefect|bad|reject\b/.test(said)) $("#btnDefect").click();
    else if (/next product/.test(said)) cycleProduct(1);
    else if (/\bnext\b/.test(said)) next();
  };
  recog.onend = () => { if (recog) try { recog.start(); } catch {} };
  try { recog.start(); } catch {}
}
function stopVoice() { if (recog) { const r = recog; recog = null; r.onend = null; try { r.stop(); } catch {} } }
function cycleProduct(d) {
  const names = [...state.skus.keys()].sort(); if (!names.length) return;
  const i = (names.indexOf(state.active) + d + names.length) % names.length; setActive(names[i]); say(names[i]);
}

// --------------------------------------------------------------------------------------------------- wiring ----
function wire() {
  document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => show(b.dataset.view));
  document.addEventListener("click", (e) => { if (e.target.closest("[data-action=new-product]")) { e.preventDefault(); startTeach(); } });
  $("#productChip").onclick = () => { renderProducts(); $("#picker").showModal(); };
  const pick = (e) => { const li = e.target.closest("li[data-sku]"); if (!li) return; setActive(decodeURIComponent(li.dataset.sku)); $("#picker").close(); show("inspect"); };
  $("#pickerList").onclick = pick; $("#productList").onclick = pick;
  $("#btnInspect").onclick = () => (videoReady() ? inspect($("#video")) : toast("Camera not ready. Use Photo instead."));
  $("#fileInspect").onchange = async (e) => { const f = e.target.files[0]; if (f) await inspect(await fileToBitmap(f), "squash"); e.target.value = ""; };
  $("#btnOk").onclick = () => feedback("ok"); $("#btnDefect").onclick = () => feedback("defect"); $("#btnNext").onclick = next;
  $("#autoToggle").onchange = (e) => (e.target.checked ? startAuto() : stopAuto());
  $("#btnCapture").onclick = () => (videoReady() ? teachAdd($("#video"), "crop") : toast("Camera not ready. Use “Add photos instead”."));
  $("#fileTeach").onchange = async (e) => { for (const f of e.target.files) await teachAdd(await fileToBitmap(f), "squash"); e.target.value = ""; };
  $("#btnTeachDone").onclick = teachDone; $("#btnTeachCancel").onclick = endTeach;
  $("#btnCsv").onclick = exportCsv;
  $("#btnResults").onclick = exportResults;
  $("#setFar").onchange = async (e) => {
    state.settings.maxFar = +e.target.value; await store.setSetting("settings", state.settings);
    const j = state.skus.get(state.active);
    if (j && usable(j)) { const out = await call("setMaxFar", { sku: j, maxFar: state.settings.maxFar }); state.skus.set(j.sku, out.sku); await store.putSku(out.sku); }
    toast("Saved.");
  };
  $("#setModel").onchange = async (e) => { state.settings.model = e.target.value; await store.setSetting("settings", state.settings); await loadModel(); setActive(state.active); };
  $("#setGlasses").onchange = async (e) => { state.settings.glasses = e.target.checked; await store.setSetting("settings", state.settings); applySettings(); };
  $("#btnExport").onclick = async () => {
    const skus = [...state.skus.values()].filter(usable);
    if (!skus.length) return toast("No products to export for this model.");
    const b = await call("exportBundle", { skus, fingerprint: state.emb.fingerprint });
    download(`products-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(b), "application/json");
  };
  $("#fileImport").onchange = async (e) => {
    const f = e.target.files[0]; e.target.value = ""; if (!f) return;
    try {
      const list = await call("importBundle", { bundle: JSON.parse(await f.text()), fingerprint: state.emb.fingerprint });
      let n = 0;
      for (const j of list) { const cur = state.skus.get(j.sku); if (cur && cur.version > j.version) continue; await store.putSku(j); state.skus.set(j.sku, j); n++; store.log({ event: "import", sku: j.sku, version: j.version }); }
      renderProducts(); if (!state.active && n) setActive(list[0].sku); toast(`Imported ${n} product${n === 1 ? "" : "s"}.`);
    } catch (err) { toast(`Import refused: ${err.message}`, 4500); }
  };
  $("#btnReset").onclick = async () => { if (confirm("Erase all products and history on this device?")) { await store.clearAll(); location.reload(); } };
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea")) return;
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); state.mode === "teach" ? $("#btnCapture").click() : (state.last && !state.autoTimer ? next() : $("#btnInspect").click()); }
    else if (e.key === "o" || e.key === "O") $("#btnOk").click();
    else if (e.key === "d" || e.key === "D") $("#btnDefect").click();
    else if (e.key === "ArrowRight") cycleProduct(1); else if (e.key === "ArrowLeft") cycleProduct(-1);
  });
}

async function main() {
  wire();
  state.settings = { ...state.settings, ...(await store.getSetting("settings", {})) };
  applySettings();
  const cam = startCamera();
  await loadModel();
  await loadProducts();
  await cam;
  if (!native && "serviceWorker" in navigator && location.protocol === "https:") navigator.serviceWorker.register("sw.js").catch(() => {});
}
main();
