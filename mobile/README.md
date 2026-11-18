# Inspection Station: phones, tablets and glasses

An installable web app (PWA). Operators teach it a product from about 20 good parts, then every part gets PASS or FAIL with a heatmap. **Everything runs on the device:** photos are never stored or uploaded. After the first load it works with no network.

## Screens

- **Inspect.** The camera with a square framing guide and one big button. A result shows a large PASS or FAIL, the heatmap, and three buttons: *Actually OK*, *Defect*, *Next*. *Auto* re-inspects every 1.2 s, for a phone or tablet on a stand. *Photo* inspects a picture instead.
- **Teach.** Name the product, tap *Good part* 5–20 times, then *Done*. A ready model takes about 6 s on a laptop.
- **Products.** Every product taught on this device, with parts taught, corrections, size (about 120 KB each) and version. Tap one to switch to it.
- **Today.** Counts of parts inspected, passed, failed and corrected, the activity list, and a CSV export.
- **Settings.**
  - *False alarms allowed* (1 in 100 to 1 in 10).
  - Model: *Compact* (int8, 2.9 MB) or *Exact desktop match* (fp32, 11 MB).
  - *Glasses mode*.
  - Export or import products as a checksummed bundle.
  - Erase all data.
- **Glasses mode.** A black heads-up layout with one large word and one line of text under 48 characters, the same card budget as Mobile Assistant. Voice commands where the browser supports them: "inspect", "good", "defect", "next", "next product". Keys: Enter or Space, O, D, and the arrow keys.
  - On RealWear, the on-screen button words work as voice commands automatically.

## Running it

The camera needs a secure context, so serve the app over HTTPS, or from `localhost` while developing:

```bash
cd mobile && python3 -m http.server 8790      # then open http://localhost:8790 on this machine
```

To try it on a phone, put the `mobile/` folder behind HTTPS. Any static host works, or a tunnel to your laptop. Open it in Safari or Chrome, then use *Add to Home Screen* or *Install*.

## Devices

| Device | Status |
|---|---|
| iPhone / iPad (Safari, iOS 17+) | Should work: camera, offline and install are all standard web features. **Not yet run on hardware.** |
| Android phones and tablets (Chrome) | Should work, as above. **Not yet run on hardware.** |
| RealWear Navigator, Vuzix (Android, Chrome or WebView) | Should work in glasses mode. **Not yet run on hardware.** |
| Apple Vision Pro (Safari) | Photos only: visionOS does not give web pages its main cameras. |
| Meta Ray-Ban Display | **Not possible as a web app.** The glasses have no browser, and Mobile Assistant keeps their camera off. It needs a native shell (Mobile Assistant's SwiftUI/Compose apps with the Meta Wearables toolkit), and that toolkit's terms need a legal read first. |

Tested in desktop Chrome with a phone-sized and a tablet-sized viewport, with a fake camera and uploaded photos. Synthetic parts: 12 of 12 correct, about 250 ms per inspection, of which about 105 ms is the model on one CPU thread.

## How it is built

| File | Role |
|---|---|
| `core.js` | The station logic: memory bank, k-center coreset, nearest-neighbour score, false-alarm-capped threshold, feedback, bundles. No dependencies. |
| `worker.js` | Runs `core.js` in a Web Worker, so enrolment doesn't freeze the screen. |
| `embedder.js` | ONNX Runtime Web (WASM, single thread unless the page is cross-origin isolated). Checks the model's SHA-256 before loading it. |
| `store.js` | IndexedDB: products, activity and settings. |
| `sw.js` | Offline cache. Bump `VERSION` whenever any shipped file changes. |
| `models/` | Built by `scripts/build_mobile.py`. `manifest.json` holds the station fingerprint, file hashes and parity. |

**Compatibility with the desktop station.** SKU files use the JSON format `ve-station-sku-json/1`, which Python reads and writes with `SkuModel.to_json` / `from_json`.
- The *Exact desktop match* model has the desktop fingerprint, so products move both ways.
- The *Compact* int8 model gives slightly different features, so it uses its own fingerprint (`…-i8`), and those products stay on devices.

**Parity tests** (`node --test mobile/tests/*.test.mjs`, Node 18+; `pytest tests/test_mobile_parity.py` with `VE_NODE` set):
- The JS memory bank is bit-identical to Python's.
- Scores agree within 1e-4 relative, with identical PASS/FAIL.
- Threshold retuning is identical, including the false-alarm cap.
- A SKU enrolled in JS scores the same in Python.
- ONNX Runtime Web matches PyTorch to 1.3e-6 for fp32, and 0.998 cosine for int8.
- On 8 VisA categories, int8 costs about 0.5 AUROC points: 0.810 against 0.814 for fp32.

## Known limits

- Accuracy is that of the station itself (see `STATION.md`). It is a screening aid for visually distinct defects.
- Only the WASM CPU backend is included. WebGPU would be faster on supported devices, but adds 22 MB.
- The licence of the pretrained backbone weights is unresolved (see `LICENSES.md`).

## Native apps

Both shells bundle the same web app. They need no network, and the Android app doesn't even request internet permission.

| | Android (`android/`) | iOS / iPadOS (`ios/`) |
|---|---|---|
| Build | `android/build.sh` → `dist/InspectionStation.apk`. Uses only the Android SDK and JDK 17: no Gradle, no third-party libraries. | `ios/build.sh` (XcodeGen, then a simulator build). For a device: open `ios/InspectionStation.xcodeproj`, set your team under *Signing & Capabilities*, choose the device, press Run. |
| How files are served | Intercepted requests on `https://appassets.androidplatform.net/`, Android's reserved, secure WebView asset host. | A small HTTP server bound to `127.0.0.1` only (`LocalServer.swift`), so WebKit grants camera access. |
| Camera | Android CAMERA runtime permission, then granted to the page. | `NSCameraUsageDescription` system prompt, then granted to the page. |
| Export (CSV, bundles) | Saved to Downloads. | Share sheet: Save to Files, AirDrop, Mail. |
| Size | 25.6 MB: both models, the WASM runtime, the app | about the same |
| Signing | A test key generated in `android/.keys/` (git-ignored). For a release, set `KEYSTORE`, `KS_PASS` and `KEY_ALIAS`. | Your Apple team (a free Apple ID works for 7 days; TestFlight needs a paid account). |
| Verified | Emulator: install, launch, camera, model load, 3 good parts captured (the emulator then stalled under laptop load). | Simulator: launch, page ready, model load, camera feed, no page errors. |

**Not available inside the apps:** voice commands. Android WebView has no speech recognition, and on iOS it isn't wired up. The keyboard and buttons still work.

**Debugging the iOS app:** page errors are forwarded to the device log with the prefix `[station]`. Debug builds can also be inspected from Safari's Develop menu.

## Outcomes and result records (v2)

- **Four outcomes.** The phone uses the same policy as the desktop station: **PASS**, **CHECK** (just under the threshold, so a person should look), **FAIL**, and **RETAKE** (blank or dark image, or not the selected product). On a RETAKE the *Actually OK* and *Defect* buttons are hidden, so the model is never taught from an image it couldn't judge.
- **Result records.** Every inspection and review is stored in IndexedDB as a hash-chained `gg-inspection-result/1` record. *Today → Results* exports them as JSON, which `vision_engine.evidence.verify_export` checks. Phone records are unsigned (signing algorithm `none`): the chain makes edits detectable, but doesn't prove which device wrote them.
- **Database upgrade.** The IndexedDB schema is now version 2, which adds the `results` store. Existing products and history are kept, and the offline cache is `station-v2`.

- **CSV export is unchanged.** It keeps its 7 legacy columns, and `result` is still PASS/FAIL meaning score ≤ threshold, because Diamond's importer checks this format. CHECK and RETAKE appear only in the app and in the Results export.
