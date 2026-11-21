# Photo Measure Developer Handoff

Version 0.2.0 | 20 November 2026 | Prepared for the Diamond Mobile and Vision Engine teams

## Delivery summary

Photo Measure is a working local browser application with shared measurement code, iOS and Android native source projects, and developer adapters for Diamond Mobile and Vision Engine. The source package includes every authored runtime file and both synchronized copies of the web interface. It can support a free standalone measuring tool and a reusable Measure feature in Diamond.

The browser application, geometry, record validation, and development bridge have been executed successfully. The native projects contain real ARKit and ARCore capture implementations, but they have not been compiled, signed, or tested on physical devices in this delivery environment. This handoff is a development source release; it does not contain an installable IPA or APK, a store submission, or a completed production integration.

Measurements remain estimates. The package records their method, source, assumptions, and validation status. Synthetic examples remain labeled as examples, and real/manual inputs remain unvalidated. No physical accuracy percentage or universal centimeter tolerance has been established.

The local app does not require a paid inference API, backend, account, advertising, or analytics. Photos are processed on the device. Store distribution, maintenance, device testing, and any future hosted Vision service are separate product costs. The owner should select the final app identity and distribution terms before release.

## Package contents and first run

Extract the complete ZIP and open a terminal in the photo-measure-app folder. With Node.js 18 or later installed, run:

```sh
node scripts/serve.mjs
```

Open http://127.0.0.1:8080/ and leave the terminal running. Press Ctrl+C to stop. There is no npm dependency installation. The included start.command on macOS and start.bat on Windows are convenient alternatives; they prefer Node and can fall back to an installed Python 3 server. If macOS does not preserve executable permissions after extraction, use bash start.command.

The default server is reachable only from the computer on which it runs. A phone cannot use that computer's loopback address. For physical phone work, build the native shell or serve the shared assets through an appropriate HTTPS development setup. A regular browser tab runs the photo and calculated modes; live AR requires the native host.

| Location | What the developer receives |
|---|---|
| web | Complete HTML, CSS, JavaScript, icon, manifest, optional offline cache, and shared geometry. |
| native/ios | Swift application, ARKit capture, WKWebView host, property lists, XcodeGen specification, and bundled web assets. |
| native/android | Kotlin application, ARCore capture and camera renderer, Gradle configuration, manifest, resources, and bundled web assets. |
| integrations | Measurement schema, semantic validator, local attachment and Vision helpers, Node CLI, and Python development caller. |
| examples and tests | Synthetic captures, reproducible requests/results, numerical checks, contract checks, and package checks. |
| docs | This handoff, repository-specific integration guide, validation evidence, and a real browser-exported test record collection. |
| scripts and launchers | Local server, native asset synchronization, test runner, and desktop launch commands. |

START_HERE.md gives a short walkthrough. README.md covers the complete project. The platform READMEs contain build prerequisites and device checks. FILE_MANIFEST.json inventories the packaged files and their SHA-256 hashes, excluding the manifest itself.

## Measurement modes

### Object size and surface area

Choose a photograph containing a rectangle whose width and height are known. Enter those actual dimensions, mark its four corners in order, and then mark a segment or an ordered polygon. The first reference edge defines its width. A planar homography converts image points into coordinates on the reference plane, correcting perspective on that plane. The interface supports zoom, corner adjustment, coordinate entry, unit conversion, local saving, and annotated PNG export.

The reference and measured feature must lie on the same flat surface. A reference on a tabletop does not calibrate a raised box top. Lens distortion, inaccurate reference dimensions, blur, and misplaced points are not automatically corrected. A larger reference close to the feature generally reduces extrapolation; the interface identifies segments outside the reference.

The photo-plane screen can downsample the working raster to a maximum long edge of 3000 pixels. Exported pixel points refer to that orientation-normalized working raster, before CSS scaling. They must not be interpreted as coordinates in a differently cropped, rotated, or resized original photograph.

### Camera distance from a known target

The user marks a known edge and supplies camera intrinsics for the exact image: horizontal and vertical focal lengths in pixels, principal point, and raster dimensions. The shared core converts the edge to normalized camera coordinates, infers optical-axis depth, and reports straight-line distance to the edge midpoint. It handles unequal horizontal and vertical focal lengths and an off-center target.

The edge must be parallel to the image plane, and the calibration must match the lens, zoom, crop, orientation, and raster. A phone model name or EXIF focal length alone does not supply all of this information. The current interface accepts an explicit calibration profile or manual entries; automatic camera calibration is not implemented. The included example produces 2.5 m from a 0.5 m edge. Doubling the known edge produces 5 m and retains its example label.

### Distance from height and angle

This method calculates distance over level ground from the camera optical-center height and the downward viewing-ray angle from horizontal. It returns both horizontal ground distance and straight-line slant range. The app does not automatically sense that angle or a distant object's range; the user enters the inputs.

Optional height and angle bounds produce deterministic output bounds. They describe only the entered input ranges, not a statistical confidence interval. Ground slope, sensor alignment, endpoint selection, and other unmodeled effects remain outside those bounds. Inputs whose angle bounds cross the horizon are rejected, and near-horizontal estimates are constrained because small angular errors can produce very large range changes.

### Live camera distance

The native host uses a center reticle and a hit on an actually detected plane. It returns the target point and camera position from the capture frame. The core computes their Euclidean separation in meters. ARKit and ARCore support is checked at runtime; photo and calculated modes remain useful when AR is unavailable.

This version uses plane raycasts/hit tests. It does not sample a depth image, fuse LiDAR, run a dense reconstruction, or turn arbitrary distant objects into measurable surfaces. Tracking must be normal, and interruption cancels the active capture.

### Rectangular objects

Capture four points in this order: origin, width endpoint, depth endpoint, height endpoint. The three edges meet at the origin. The core checks approximate perpendicularity, returns width/depth/height, and multiplies them for a rectangular-box volume. The UI, native bridge, JSON fixtures, and development CLI use the same capture order. The underlying boxFromEdges function takes width, height, depth arguments; the callers perform that explicit reordering.

The result assumes a rectangular object. It does not discover hidden edges or measure arbitrary curved shapes. Native point selection is limited to detected surfaces; the device study must establish which objects and materials are practical to capture.

### Room floor plans

Capture visible floor corners in boundary order. The outline closes automatically. A simple horizontal polygon produces floor area, perimeter, and wall lengths. An optional constant room height produces a volume. The calculation rejects crossing, repeated, doubled-back, and nonlevel outlines.

The native and shared validation require the maximum floor-point height span to be no more than 0.02 m. This is a geometry consistency gate, not a claim that the camera is accurate to 2 cm. The implementation does not scan rooms automatically, detect doors, reconstruct sloping floors, or infer ceiling height.

## Architecture and shared contracts

The shared JavaScript core is dependency-free and can run in a browser or Node. Native Swift/Kotlin code supplies platform camera observations and file dialogs. The same web assets render the interface inside the two native hosts. This keeps the current calculations consistent while allowing a later Rust or Python port to use the numerical fixtures as conformance tests.

| Layer | Responsibility | Boundary |
|---|---|---|
| web/core/planar.js | Reference-plane calibration and segment measurement. | Does not infer scale without a known reference. |
| web/core/measurement.js | Range, 3D distance, boxes, room polygons, and capture validation. | Rejects incompatible frames and invalid geometry. |
| web interface | Point entry, visual results, local history, PNG and JSON export. | Numeric history does not automatically retain photographs. |
| Native host | AR sessions, detected-plane picks, anchors, permissions, and save/share UI. | Requires platform build and physical-device validation. |
| Integration adapters | Consumer record validation, scoped attachment preparation, and reviewed comparison helpers. | Do not send records to production or issue signed inspection dispositions. |

After any shared web edit, regenerate both bundled asset copies:

```sh
python3 scripts/sync_native_assets.py
node scripts/test.mjs
```

Use py -3 for Python commands on Windows when appropriate. The complete tests need Python 3.10 or later for the real Python-to-Node caller. PHOTO_MEASURE_PYTHON can select a different Python executable. The service worker is network first and falls back to its cache only offline. Its cache name is a content hash of the web assets: after changing anything under web/, run node scripts/web_asset_hash.cjs --write (tests/service-worker.test.cjs fails until you do).

### Capture coordinate rules

Native capture points use meters in a right-handed world frame with Y up. X and Z span the horizontal floor. Points, camera pose, and anchors belong to one session. The native projects reset or cancel interrupted sessions rather than mixing coordinates. Camera optical calculations use a distinct X-right, Y-down, Z-forward convention internally; scalar results are exported without mislabeling camera coordinates as world coordinates.

The capture envelope includes schemaVersion, sessionId, coordinateSystem, units, tracking, timestamp, points, cameraPosition, and source. Optional native mode and point-label fields route the interface but are stripped by validateCapture before retention. A valid format and normal tracking establish consistency, not physical correctness.

### Measurement records

The consumer schema is version 1.0. Required fields include id, createdAt, mode, method, source, units, values, assumptions, warnings, validationStatus, and context. Optional image, inputs, capture, calibration, and uncertainty fields retain reproducible evidence when available.

| Field group | Meaning |
|---|---|
| mode | size, distance, box, or room. |
| source | manual, synthetic, arkit, arcore, or vision; provenance rather than an accuracy score. |
| values | SI quantities: meters, square meters, cubic meters, and wall lengths, as indicated by field names. |
| image and inputs | Exact measurement-raster coordinates and relevant numeric inputs. |
| validationStatus | App records are unvalidated or synthetic. Field validation requires separate evidence. |
| context | Host-supplied business/workspace and optional item, inspection, device, or session identifiers. |
| calibration and uncertainty | Method claims and declared bounds; imported flags alone do not establish trust. |

The export-all format is a container with schemaVersion and records. Validate every records entry against the single-record schema. The container itself is not one measurement. The semantic validator additionally checks finite numbers, pixel bounds, interval ordering, estimate inclusion, capture source, and session consistency. See integrations/measurement.schema.json and docs/integration.md for the complete contract.

## Native build and capture bridge

### iOS

Use a Mac with Xcode 16 or later, an installed iOS SDK, and XcodeGen. The app's minimum deployment target is iOS 16. Generate the project from the supplied specification:

```sh
python3 scripts/sync_native_assets.py
cd native/ios
xcodegen generate
open PhotoMeasure.xcodeproj
```

Select the PhotoMeasure scheme, configure the team's signing identity and approved bundle identifier, and run on a supported physical iPhone/iPad. The supplied Info.plist retains camera/photo descriptions; project generation does not overwrite it. The host checks ARWorldTrackingConfiguration.isSupported and requests camera access when capture starts. The simulator can inspect the UI but cannot validate physical tracking. [A1]

An unsigned simulator compile command is included in native/ios/README.md. App icons, release signing, final privacy review, and store packaging remain release tasks. The privacy manifest describes the authored source and must be reviewed against the final linked application.

### Android

The source pins JDK 17, Gradle 8.13, Android Gradle Plugin 8.13.2, Kotlin 2.1.20, compile/target SDK 36, and minimum API 26. It declares AndroidX WebKit 1.12.1 and ARCore 1.48.0. The documented build setup uses SDK Build Tools 35.0.0. These are explicit dependency pins, not a statement that they are the newest releases. The AGP compatibility reference supports the selected Gradle/JDK setup. [A2]

```sh
python3 scripts/sync_native_assets.py
cd native/android
gradle :app:assembleDebug
```

Use an installed Gradle 8.13 distribution or configure that version in Android Studio. A wrapper JAR is not bundled; the README explains how to generate one. Configure the SDK through ANDROID_HOME or a local, untracked local.properties file. A successful build writes app/build/outputs/apk/debug/app-debug.apk.

The shell checks ARCore availability and installation when capture is requested. AR and autofocus are optional hardware capabilities. [A3] Photo selection uses the system document/photo picker; this build does not launch a dedicated still-camera intent from the photo button. Live AR opens the camera directly. Saving uses the system create-document dialog and writes to the selected URI. Android process death can discard an unfinished picker, export, or unsaved capture.

### Bridge and local security

The web UI calls a narrow capture action with distance, box, or room mode. iOS receives WKScriptMessage calls; Android receives the PhotoMeasureNative interface. A completed capture returns through window.PhotoMeasureBridge.receive. Export requests contain a filename, MIME type, and base64 bytes; the host opens the platform share/save UI. Opening a dialog is not reported as a completed save.

iOS accepts privileged bridge messages only from the trusted bundled main frame. The planar iframe forwards its export request to that parent. Android serves only bundled assets with WebViewAssetLoader, blocks foreign navigation/resources, and does not request application Internet permission. [A4] Keep remote content and unsanitized HTML out of these privileged views when embedding them in Diamond.

## Diamond Mobile integration

The integration guide is grounded in these inspected repository snapshots:

| Component | Revision |
|---|---|
| Diamond Mobile | 08bce7923cfcc42587994ed6d2c9869ae405287f |
| Diamond Desktop | 4065451ebe73ee2fc172cc3fba2191f5db579b2a |
| Vision Engine revision declared by Desktop vendor manifest | cff400f77f2bff738c94d8804e848f67e3196490 |

Mobile has a Rust core/FFI with SwiftUI and Kotlin shells. Its current spatial parser expects signed inspection contracts. The inspected iOS capture screen has a separate ARKit scene-depth workflow. Desktop validates depth captures, creates a point cloud, and calls its vendored Vision spatial pipeline. It rejects unscaled photo-only captures with needs_depth. These facts define an integration boundary: a consumer measurement must enter a separate Measure/attachment path. [R1–R4]

Embed the shared interface and approved native capture bridge as a local Measure feature. Assign the authorized workspace/business context from Diamond at record creation. Reuse existing pairing, access controls, and lifecycle behavior. Store imported consumer measurements as unsigned review attachments, separately from gg-spatial-result/1 and gg-inspection-result/1.

The shipped prepareLocalImport helper checks that a record's business/workspace matches trusted host arguments and that the host has authorized the operation. It returns a cloned local attachment and content fingerprint. It does not create a network endpoint, pair a desktop, change inventory, sign evidence, or grant access. A standalone export has no authorized business context; the receiving app must require the user to select an allowed destination and preserve the original import. Never rewrite a conflicting scope silently.

No Diamond repository was modified by this handoff. Production work consists of integrating the feature into the actual shell, providing authorized attachment storage/import, and testing it with the existing Rust and platform layers. The free local tool can coexist with the existing business inspection workflow without changing that workflow's entitlements.

## Vision Engine integration

The development bridge already executes the shipped geometry from Python through a bounded Node JSON CLI:

```sh
node integrations/measurement-cli.cjs \
  < examples/vision-planar-request.json
python3 integrations/vision_bridge.py \
  examples/vision-planar-request.json
```

Both return the synthetic 0.05 m reference-plane result. Supported operations cover planar size, known-target range, ground distance, tracked point distance, camera distance, boxes, rooms, and record validation. Requests are capped at 1 MiB, and the Python subprocess has a 10-second timeout.

This caller is development/conformance tooling. Desktop's current packaged runtime uses the vendored engine in process. Production integration should execute the geometry in an approved embedded context or port the small functions into Rust/Python in process, using the supplied fixtures to verify equivalence. Do not add a Node subprocess to the packaged application without a deliberate architecture and packaging decision. [R3]

A Vision detector can propose edges, reference corners, or defect boundaries. Map model points back from any crop/resize to the exact measurement raster and allow user correction. Physical scale still comes from a known reference, correct camera calibration, or validated metric capture. The attachDetection helper stores model identity/score separately; detector confidence is not measurement accuracy.

The compareTolerance helper requires trusted host calibration/validation evidence tied to the record fingerprint and a bounded interval. It reports within-interval, outside-interval, overlaps-limit, or unassessed. It always retains reviewRequired and leaves inspectionDisposition empty. Self-declared verified flags in imported JSON are insufficient. A test registry in the unit suite exercises the branch; it does not constitute a real calibration study.

For later surface inspection, reuse Vision's existing metric-cloud registration/reference-comparison path and evidence verification. A few selected points, box dimensions, or a floor polygon are not a dense point cloud. Do not fabricate depth, signatures, registration, or shop coordinates from them. The source-of-truth Vision checkout must be changed through the existing vendoring process described in docs/integration.md. [R4–R5]

## Verification and remaining release work

The reproducible software checks pass: 19 core check groups, 15 integration tests, JavaScript parsing, 13 local HTML asset references, and exact parity between shared assets and both native bundles. JSON Schema Draft 2020-12 validation also passed for the schema and generated example. The CLI and Python caller execute actual computations.

Desktop Chrome QA exercised all four modes, created a planar polygon, checked example provenance after an input edit, rejected a horizon-crossing ground estimate, saved seven records, verified persistence after reload, changed display units to feet, and downloaded the record collection. All seven downloaded records passed the integration validator. An annotated 1000 by 788 pixel PNG downloaded and passed visual inspection. The retained JSON evidence is in docs/qa/browser-example-export.json.

| Browser example | Observed output |
|---|---|
| Planar segment | 0.32 m |
| Known target distance | 2.5 m; 5 m after doubling the known edge |
| Ground input of 1.5 m and 15 degrees | About 5.6 m horizontal range |
| Box of 0.6 by 0.4 by 0.3 m | 0.072 cubic meters |
| Room floor with optional 2.5 m height | 18 square meters, 18 m perimeter, 45 cubic meters |

These checks establish software behavior with controlled inputs. Native builds, smartphone UI behavior, camera permissions, real photo-file selection/import, physical accuracy, and production Diamond/Vision flows remain unverified. Static native review corrected frame timing, permission concurrency, room-height consistency, lifecycle rendering, project generation, and rotation issues, but it cannot replace a compiler or physical-device test.

### Developer acceptance sequence

1. Run the source checks from a clean extraction and reproduce the Vision example. Confirm all authored runtime files are present.
2. Build both native targets with the documented toolchains. Resolve compiler and packaging failures, verify asset bundling, and add approved identity/signing/icons.
3. Exercise supported and unsupported phones, first permission grant/denial/restoration, ARCore install/update, interruptions, rotation, file selection, export cancellation, and successful save/share.
4. Measure independently verified planar lengths, distances, boxes, and rooms across the intended devices, ranges, angles, lighting, textures, and operators. Record refusals and outliers as well as successes.
5. Establish the operating envelope, repeatability, absolute/relative errors, calibration validity, and uncertainty before advertising numerical accuracy. Keep validation evidence versioned by device and method.
6. Integrate authorized consumer attachment storage in Diamond and an approved in-process Vision adapter. Preserve review requirements and existing signed-result verification. Then complete distribution/privacy/dependency review for the final applications.

The detailed acceptance record is docs/VALIDATION.md. Native lifecycle checks are in native/README.md. THIRD_PARTY_NOTICES.md identifies platform/build dependencies; it does not grant a new license on the owner's behalf.

## References

Repository references require access to the private Diamond repositories. The integration guide contains additional file-level links and exact revision evidence.

Mobile sources: [R1] [capture and Rust FFI](https://github.com/dxg197/GG-AntFarm-Mobile/blob/08bce7923cfcc42587994ed6d2c9869ae405287f/core/antfarm-ffi/src/capture.rs); [R2] [iOS capture screen](https://github.com/dxg197/GG-AntFarm-Mobile/blob/08bce7923cfcc42587994ed6d2c9869ae405287f/apps/ios/Diamond/UI/CaptureSection.swift).

Desktop and Vision sources: [R3] [inspection capture contract](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/docs/INSPECTION_CAPTURE.md); [R4] [spatial pipeline](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/vendor/vision_engine/spatial/pipeline.py); [R5] [vendoring script](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/packaging/vendor_vision_engine.py).

Platform references: [A1] [Apple ARSession](https://developer.apple.com/documentation/arkit/arsession); [A2] [Android Gradle plugin compatibility](https://developer.android.com/build/releases/agp-8-13-0-release-notes); [A3] [ARCore optional setup](https://developers.google.com/ar/develop/java/enable-arcore); [A4] [WebViewAssetLoader](https://developer.android.com/reference/androidx/webkit/WebViewAssetLoader).
