// The vendored ONNX Runtime Web (WASM) must reproduce the PyTorch station's features for the exported graph.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

const here = fileURLToPath(new URL(".", import.meta.url));
const f32 = (s) => { const b = Buffer.from(s, "base64"); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const G = JSON.parse(readFileSync(here + "embed_golden.json", "utf8"));
const man = JSON.parse(readFileSync(here + "../models/manifest.json", "utf8"));

async function session(file) {
  const ort = await import("../vendor/ort/ort.wasm.min.mjs");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = here + "../vendor/ort/";
  return { ort, s: await ort.InferenceSession.create(readFileSync(here + "../models/" + file), { executionProviders: ["wasm"] }) };
}

test("manifest fingerprint is the desktop station's", () => assert.equal(man.fingerprint, G.fingerprint));

for (const [file, tol] of [["embedder.onnx", 1e-4], ["embedder.int8.onnx", null]]) {
  test(`${file} in ONNX Runtime Web matches PyTorch`, async () => {
    const { ort, s } = await session(file);
    const out = (await s.run({ image: new ort.Tensor("float32", f32(G.chw), [1, 3, man.size, man.size]) })).patches.data;
    const ref = f32(G.patches);
    assert.equal(out.length, ref.length);
    let maxAbs = 0, maxRef = 0, dot = 0, na = 0, nb = 0;
    for (let i = 0; i < ref.length; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(out[i] - ref[i])); maxRef = Math.max(maxRef, Math.abs(ref[i]));
      dot += out[i] * ref[i]; na += out[i] ** 2; nb += ref[i] ** 2;
    }
    const cos = dot / Math.sqrt(na * nb);
    if (tol) assert.ok(maxAbs / maxRef < tol, `fp32 rel err ${maxAbs / maxRef}`);
    else assert.ok(cos > 0.99, `int8 cosine ${cos}`);
    console.log(file, "rel", (maxAbs / maxRef).toExponential(2), "cos", cos.toFixed(5));
  });
}
