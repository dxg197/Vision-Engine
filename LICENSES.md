# Third-party components

Anything shipped to customers is listed here first, with its licence. The ship gate is the same as Mobile Assistant's: MIT, Apache-2.0, BSD or CC-BY, with any exception written down here.

| Component | Where | Licence | Status |
|---|---|---|---|
| ONNX Runtime Web 1.20.1 (WASM build only) | `mobile/vendor/ort/` (vendored, unmodified) | MIT, `mobile/vendor/ort/LICENSE` | OK |
| ResNet-18 ImageNet weights (torchvision `resnet18-f37072fd.pth`), truncated after layer3 and exported into `mobile/models/*.onnx` | station backbone | Code: BSD-3. The weights were trained on ImageNet, whose terms are non-commercial research. | **Accepted for distribution by owner decision** (recorded in the GG Spatial Intelligence handoff, 2026-11-18). Release engineering still records provenance: source URL and SHA-256 as above, plus the ImageNet notice in third-party notices. |
| Wide-ResNet-50-2 ImageNet weights | benchmark reference only | same as above | Not shipped |
| VisA dataset | benchmarks only, `/data/vision-engine/data/visa` on research | CC BY 4.0 | OK for published comparisons, with attribution |
| MVTec AD / AD 2 | not downloaded | CC BY-NC-SA 4.0 | Research only |
| `cryptography` (optional; Ed25519 result signatures) | desktop station | Apache-2.0 OR BSD-3-Clause | OK. Without it the station falls back to HMAC-SHA256 from the standard library. |
| PyTorch, NumPy, Pillow, onnx, onnxruntime, onnxscript | build and export tools (not shipped in the app) | BSD / MIT / HPND | OK |

Not used: DTRN reference code (patent pending, must not be redistributed; see the Sensor Intelligence CLAUDE.md). Nothing from `dtrn-reference` is in `mobile/`.
