// Offline support: the whole app, the runtime and the models are cached on first load, so the station keeps working
// with no network. Bump VERSION whenever any cached file changes.
const VERSION = "station-v2";   // v2: outcomes + hash-chained result records
const FILES = ["./", "index.html", "app.css", "app.js", "core.js", "embedder.js", "store.js", "worker.js", "manifest.webmanifest",
  "icon.svg", "icon-192.png", "icon-512.png", "models/manifest.json", "models/embedder.int8.onnx",
  "vendor/ort/ort.wasm.min.mjs", "vendor/ort/ort-wasm-simd-threaded.mjs", "vendor/ort/ort-wasm-simd-threaded.wasm"];
self.addEventListener("install", (e) => e.waitUntil(caches.open(VERSION).then(c => c.addAll(FILES)).then(() => self.skipWaiting())));
self.addEventListener("activate", (e) => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== VERSION).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET" || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(caches.match(e.request, { ignoreSearch: true }).then(hit => hit || fetch(e.request).then(res => {
    if (res.ok) { const copy = res.clone(); caches.open(VERSION).then(c => c.put(e.request, copy)); }   // e.g. the 11 MB exact model, on demand
    return res;
  })));
});
