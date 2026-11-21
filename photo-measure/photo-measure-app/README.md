# Photo Measure

A local measurement app for object size, camera distance, rectangular boxes, and room floors, with a developer handoff for Diamond Mobile and Vision Engine integration.

**Delivery status:** the browser app and shared geometry are runnable. Native iOS/Android source projects and integration examples are included. Native projects have not been built or physically tested in this delivery environment. The package makes no claim of measured real-world accuracy.

Start with [START_HERE.md](START_HERE.md) for a short walkthrough.

The complete [Word developer handoff](docs/Photo_Measure_Developer_Handoff.docx) and its [Markdown source](docs/HANDOFF.md) cover the build, measurement contracts, Diamond integration, Vision Engine integration, and release acceptance sequence. `FILE_MANIFEST.json` inventories the source package with SHA-256 hashes.

## Run the browser app

Install **Node.js 18 or later**, extract the complete package, and run these commands from its root:

```sh
node scripts/serve.mjs
```

Open **http://127.0.0.1:8080/**. Keep the terminal running; press Ctrl+C to stop. No `npm install`, API key, account, or backend service is required.

On macOS you can use `start.command`; on Windows use `start.bat`. These launchers prefer Node and can fall back to a locally installed Python 3 server. If the browser opens before the server starts, refresh once. Directly opening `web/index.html` can show the interface, but the local server is the recommended path for predictable browser storage and optional service-worker behavior.

The server binds to this computer only by default. A phone cannot reach the computer's `127.0.0.1`. To use an actual phone, build the native shell or serve the assets through a suitable HTTPS development/deployment setup. Live AR capture requires the native shell; a regular browser tab does not activate ARKit or ARCore.

## Measurement modes

| Mode | Implemented behavior | Main conditions |
|---|---|---|
| **Object size** | Choose a photo, mark a known rectangular reference, measure a segment or outline an area, and export an annotated image. | Reference and target must lie on one flat plane. Reference dimensions and corner order must be correct. The geometry adjusts for perspective on that plane, not arbitrary 3D shape or lens distortion. |
| **Distance: known target** | Estimate optical-axis depth and camera-to-midpoint range from a known target edge. | The target edge must be parallel to the camera image plane. Camera intrinsics must match the actual lens, zoom, crop, orientation, and measurement raster. No universal phone calibration is assumed. |
| **Distance: height and angle** | Calculate horizontal ground distance and slant range, with bounds propagated from the entered height/angle bounds. | Level ground, a target on that level, camera optical-center height, and downward viewing-ray angle. The app does not automatically measure a distant object's range or phone tilt. |
| **Distance: live camera** | Native plane hit-test/raycast capture returns camera-to-target distance. | A supported device, camera permission, a detected surface, and normal tracking. Physical accuracy remains unvalidated. |
| **3D measure** | Three adjacent box edges produce width, depth, height, and volume. Includes synthetic examples and capture import. | A rectangular object, one coordinate frame/session, and approximately perpendicular edges. Capture order is origin, width endpoint, depth endpoint, height endpoint. |
| **Room** | Ordered floor corners produce floor area, perimeter, wall lengths, and optional constant-height volume. | A simple boundary on one horizontal floor level. Crossed, repeated, doubled-back, and nonlevel outlines are rejected. |

There is no automatic object detection, depth fusion, dense 3D reconstruction, curved-surface measurement, hidden-edge reconstruction, or automatic room scan. Native AR currently uses detected planes. A single arbitrary photograph without a known reference or calibration does not establish metric scale.

## Save and export

Saved measurements stay in the current browser/WebView's local storage. They are not a cloud backup and can disappear if that storage is cleared. Export records to retain or transfer them. Saved records contain numeric inputs, pixel/metric evidence when available, assumptions, calibration claims, and validation status; they do not automatically retain the original photo. Use annotated-image export when you want an image file.

Recorded quantities use meters, square meters, and cubic meters even when the UI displays centimeters, inches, or feet. Synthetic examples remain labeled synthetic. Other measurements remain unvalidated. Photos and measurement payloads are not uploaded by this application's measurement code; no analytics, advertising, cloud inference, or paid API is required.

## Run checks and prepare native assets

The complete check runner requires Node 18+ and **Python 3.10+** for the Python-to-Node bridge test:

```sh
python3 scripts/sync_native_assets.py
node scripts/test.mjs
```

On Windows, the sync command can be `py -3 scripts/sync_native_assets.py`. The test runner uses the Windows Python launcher (`py -3`) by default; set `PHOTO_MEASURE_PYTHON` to a Python executable path if your installation uses a different entry point.

The asset-sync command copies `web/` into both native projects. Repeat it after changing web assets. The check runner performs JavaScript syntax checks, **19 core check groups**, **15 integration tests**, and local asset/native-copy parity checks. These verify software behavior with controlled inputs, not camera or AR accuracy. See [Validation](docs/VALIDATION.md).

## Native apps

Read [native/README.md](native/README.md) for the shared capture/export bridge, point ordering, and device acceptance checks, then follow the platform guide:

- [iOS build instructions](native/ios/README.md): Mac, Xcode, XcodeGen, and a supported physical device for AR. Swift/UIKit, WKWebView, ARKit/SceneKit. No signed IPA or generated Xcode project is included.
- [Android build instructions](native/android/README.md): Android SDK, JDK 17, and the pinned Gradle toolchain. Kotlin, WebView, and ARCore. No built APK or wrapper JAR is included.

Android photo selection uses the **system document/photo picker**. Its HTML capture hint does not launch a dedicated still-camera intent. Use an existing camera photo or the picker's available options for photo modes; **live AR opens the camera directly**. Devices without AR support can still use photo/calculated modes.

## Diamond and Vision Engine

[Integration guide](docs/integration.md) documents the inspected repository commits, the versioned measurement contract, local attachment adapter, Python/Node bridge, and production gaps. It preserves business/workspace scope and keeps these unsigned consumer estimates separate from signed inspection results. No production repository was changed, no desktop was paired, and no inventory disposition is automated.

Run the synthetic Vision bridge example:

```sh
node integrations/measurement-cli.cjs < examples/vision-planar-request.json
python3 integrations/vision_bridge.py examples/vision-planar-request.json
```

Both compute a **0.05 m** segment from a synthetic reference. The subprocess bridge is for offline development/conformance work; the current packaged Diamond runtime requires an approved in-process integration.

## Project map

| Path | Contents |
|---|---|
| `web/` | Shared interface, local assets, geometry, and optional service worker. |
| `native/` | iOS/Android shells, AR capture, native exports, and synchronized web assets. |
| `integrations/` | JSON Schema, validator, local Diamond/Vision adapters, and CLI/Python bridge. |
| `examples/` | Synthetic captures, camera inputs, and integration request/result files. |
| `tests/`, `scripts/` | Executable checks, local server, and native asset preparation. |
| `docs/` | Validation evidence and integration handoff. |

## Distribution and ownership

The proposed distribution policy is free personal and internal business use,
with resale and paid product/service integration requiring a separate written
license. [LICENSING_POLICY.md](LICENSING_POLICY.md) and
[LICENSE-DRAFT.txt](LICENSE-DRAFT.txt) contain the concrete policy and draft terms.
Confirm the actual licensor and adopt the final terms before public release;
this handoff does not invent ownership or publish a grant on an unidentified
owner's behalf. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) identifies the
declared platform/build dependencies and their separate terms.
