// On-device feature extractor: ONNX Runtime Web (WASM SIMD, MIT licence, vendored under vendor/ort) running the graph
// exported by vision_engine/mobile_export.py. Input: RGB 0..255, S x S, float32 CHW. Output: patch features (P x D).
//
// Preprocessing has to match the Python station. Uploaded photos are resized to S x S without cropping, like PIL
// BILINEAR in data.read_image. Camera frames are cropped to the centre square first; the app draws that square as the
// framing guide, so the operator sees exactly what is analysed.

let ortMod = null;

async function ort() {
  if (!ortMod) {
    ortMod = await import("./vendor/ort/ort.wasm.min.mjs");
    const base = new URL("./vendor/ort/", import.meta.url).href;
    ortMod.env.wasm.wasmPaths = base;
    // threads need cross-origin isolation (COOP/COEP headers); without it, run single-threaded rather than fail
    ortMod.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  }
  return ortMod;
}

export class Embedder {
  static async load(variant = "int8") {
    const manifest = await (await fetch(new URL("./models/manifest.json", import.meta.url))).json();
    const file = variant === "int8" ? "embedder.int8.onnx" : "embedder.onnx";
    if (!manifest.files[file]) throw new Error(`model file ${file} missing from manifest`);
    const bytes = new Uint8Array(await (await fetch(new URL(`./models/${file}`, import.meta.url))).arrayBuffer());
    const digest = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)))
      .map(b => b.toString(16).padStart(2, "0")).join("");
    if (digest !== manifest.files[file].sha256) throw new Error("model file is damaged (SHA-256 mismatch)");
    const o = await ort();
    const session = await o.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    return new Embedder(o, session, manifest, variant);
  }

  constructor(o, session, manifest, variant) {
    this.ort = o; this.session = session; this.manifest = manifest; this.variant = variant;
    this.size = manifest.size; this.dim = manifest.dim; this.grid = manifest.grid;
    // The int8 graph gives slightly different features, so its SKUs carry their own fingerprint and the desktop station
    // will not load them by mistake. The fp32 graph matches PyTorch to about 3e-6 and shares the desktop fingerprint.
    this.fingerprint = variant === "int8" ? `${manifest.fingerprint}-i8` : manifest.fingerprint;
    this.spec = { ...manifest.spec, runtime: `onnxruntime-web/${variant}` };
  }

  /** source: video, image, ImageBitmap or canvas. mode "crop" = centre square (camera), "squash" = whole frame (photos). */
  pixels(source, mode = "crop") {
    const S = this.size;
    const w = source.videoWidth || source.naturalWidth || source.width, h = source.videoHeight || source.naturalHeight || source.height;
    let sx = 0, sy = 0, sw = w, sh = h;
    if (mode === "crop") { const m = Math.min(w, h); sx = (w - m) / 2; sy = (h - m) / 2; sw = sh = m; }
    const c = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(S, S) : Object.assign(document.createElement("canvas"), { width: S, height: S });
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "medium";
    g.drawImage(source, sx, sy, sw, sh, 0, 0, S, S);
    return g.getImageData(0, 0, S, S);
  }

  /** ImageData (S x S RGBA) -> Float32Array CHW 0..255 */
  static chw(img) {
    const { width: W, height: H, data } = img, n = W * H, out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { out[i] = data[4 * i]; out[n + i] = data[4 * i + 1]; out[2 * n + i] = data[4 * i + 2]; }
    return out;
  }

  /** Float32Array CHW (3*S*S, 0..255) -> { patches: Float32Array(P*D), ms } */
  async embed(chw) {
    const t0 = performance.now();
    const x = new this.ort.Tensor("float32", chw, [1, 3, this.size, this.size]);
    const out = await this.session.run({ image: x });
    return { patches: out.patches.data, ms: performance.now() - t0 };
  }
}
