# Diamond Mobile and Vision Engine integration

**Snapshot reviewed: 20 November 2026 (America/Chicago).** This package implements a standalone measurement app, shared geometry, native capture starters, a consumer record contract, and local integration examples. It does **not** modify the Diamond repositories, add a production Diamond import screen, deploy a Vision Engine service, or emit trusted inspection results.

The recommended first integration is a separate **Measure** feature in Diamond Mobile. Keep the local measurement experience free if that is the product decision. Preserve existing desktop pairing, business scope, capability checks, inspection signing, and operator review when a user later attaches a measurement to a business workflow.

## 1. What the current repositories actually contain

| Component | Inspected revision | Verified integration surface |
|---|---|---|
| `dxg197/GG-AntFarm-Mobile` | `08bce7923cfcc42587994ed6d2c9869ae405287f` | Rust core and FFI, SwiftUI iOS shell, Kotlin Android shell; strict spatial-result parsing; an iOS ARKit depth-capture screen and a Rust inspection-capture staging/upload core. |
| `dxg197/GG-Desktop-Assistant` | `4065451ebe73ee2fc172cc3fba2191f5db579b2a` | Python desktop capture pipeline, signed spatial and 2D inspection-result consumers, business/capability gates, and a vendored subset of Vision Engine. |
| Vendored Vision Engine | manifest revision `cff400f77f2bff738c94d8804e848f67e3196490` | `vision_engine.spatial` cloud registration and reference comparison, geometry/ingest validation, result schema, evidence hashing, and signing. This is the revision declared by Desktop's vendor manifest, not an independently fetched Vision Engine checkout. |

Evidence: Mobile's [capture implementation](https://github.com/dxg197/GG-AntFarm-Mobile/blob/08bce7923cfcc42587994ed6d2c9869ae405287f/core/antfarm-ffi/src/capture.rs), [iOS capture screen](https://github.com/dxg197/GG-AntFarm-Mobile/blob/08bce7923cfcc42587994ed6d2c9869ae405287f/apps/ios/Diamond/UI/CaptureSection.swift), and [spatial parser](https://github.com/dxg197/GG-AntFarm-Mobile/blob/08bce7923cfcc42587994ed6d2c9869ae405287f/core/antfarm-spatial/src/lib.rs); Desktop's [capture integration document](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/docs/INSPECTION_CAPTURE.md), [vendor manifest](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/vendor/vision_engine/VENDORED.json), and [2D inspection-result consumer](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/core/inspection_results.py). Access to these private repositories is required to open the links.

A separate reachable GitHub repository for Vision Engine was not identified. Desktop's [vendor script](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/packaging/vendor_vision_engine.py) describes a sibling Vision Engine checkout that CI cannot fetch remotely. Use that checkout and re-vendor through the existing process when changing Vision Engine itself. Do not edit the copied vendor files as the source of truth.

### Existing inspection capture is a different workflow

The current iOS `CaptureSection` acquires sensor-oriented JPEGs, camera intrinsics and poses, scene depth, and depth confidence. Rust validates shape, dimensions, frame conventions, file sizes, and capture contents before transmission through the existing link. The inspected screen requires ARKit scene-depth support; its source does not establish that every standard smartphone can run that existing depth workflow. The Android tree reviewed did not contain an equivalent inspection camera screen under that name. [Mobile capture source](https://github.com/dxg197/GG-AntFarm-Mobile/blob/08bce7923cfcc42587994ed6d2c9869ae405287f/apps/ios/Diamond/UI/CaptureSection.swift)

Desktop's existing `capture_begin` protocol requires depth and explicitly rejects an unscaled photo-only capture with `needs_depth`. It builds a point cloud and calls Vision Engine `compare_reference`, which registers the cloud against an owner-pinned reference and reports unsigned nearest-point distances. Insufficient registration data leads to abstention. It does not derive physical defect sizes merely from a photograph or bounding box. [Desktop capture contract](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/docs/INSPECTION_CAPTURE.md); [Vision pipeline](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/vendor/vision_engine/spatial/pipeline.py)

The source documents assumed depth uncertainty, synthetic registration tests, and outstanding real-device validation. Reusing that pipeline does not make this new app field validated. The vendored Vision result builder retains `review_required` and explicitly records uncalibrated uncertainty. [Vision result builder](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/vendor/vision_engine/spatial/result.py)

## 2. Shipped integration components

| File | Purpose |
|---|---|
| `integrations/measurement.schema.json` | JSON Schema 2020-12 for one consumer measurement. |
| `integrations/measurement-record.cjs` | Dependency-free Node semantic validation, including finite quantities, image bounds, interval consistency, and capture-session consistency. |
| `integrations/measurement-cli.cjs` | Bounded JSON stdin/stdout bridge to the same geometry used by the app. |
| `integrations/vision_bridge.py` | Python standard-library caller for the Node bridge, with fixed executable arguments and a timeout. |
| `integrations/vision-adapter.cjs` | Separate detector metadata and a conservative interval-comparison helper. |
| `integrations/diamond-adapter.cjs` | Scope-checked preparation of a local, unsigned measurement attachment. No transport or pairing code. |
| `examples/vision-planar-request.json` | Deterministic synthetic input: a 100 × 50 mm reference and a 50 mm target segment. |
| `examples/vision-measurement.json` | The resulting synthetic record. It is not field evidence. |
| `tests/integration.test.cjs` | Executable contract, scope, interval, geometry, CLI, and Python-bridge checks. |

Run the local bridge from the package root:

```sh
node integrations/measurement-cli.cjs < examples/vision-planar-request.json
python3 integrations/vision_bridge.py examples/vision-planar-request.json
node --test tests/integration.test.cjs
```

Node and Python must already be installed. The geometry, validators, adapters, and Python caller have no downloaded runtime libraries. The native projects have their own platform build requirements.

**Deployment boundary:** this subprocess bridge is for offline development, conformance checks, and experiments. The current Desktop documentation describes a packaged runtime with the vendored engine in process and no subprocess capture path. Do not add a Node subprocess to that application without a separate architecture and packaging review. A production adapter should either run the JS in an approved embedded context or port the small pure geometry functions into Rust/Python in process, retaining the shipped numerical fixtures as conformance tests. [Desktop packaging notes](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/docs/INSPECTION_CAPTURE.md)

## 3. Record contract

The single-record envelope is:

```json
{
  "schemaVersion": "1.0",
  "id": "measurement-example",
  "createdAt": "2026-11-21T12:00:00Z",
  "mode": "size",
  "method": "planar-reference",
  "source": "manual",
  "units": "m",
  "values": {"lengthM": 0.05},
  "assumptions": ["Reference and endpoints lie in the same plane."],
  "warnings": ["Physical accuracy has not been validated."],
  "validationStatus": "unvalidated",
  "context": {}
}
```

Required modes are `size`, `distance`, `box`, and `room`. Sources are `manual`, `synthetic`, `arkit`, `arcore`, or `vision`. The source describes how a measurement was obtained; it is not an accuracy grade. The UI creates `unvalidated` records for real/manual inputs and `synthetic` records for examples. A source of `synthetic` must retain `validationStatus: synthetic`.

`values` uses SI units throughout. Length names end in `M`; surface/floor areas end in `M2`; volume ends in `M3`. `units: m` identifies the base spatial unit; it does not mean area or volume is a linear length. Supported quantities are `lengthM`, `widthM`, `heightM`, `depthM`, `slantRangeM`, `horizontalM`, `areaM2`, `floorAreaM2`, `perimeterM`, `volumeM3`, and `wallLengthsM`. Room height/volume can be `null` when height has not been supplied. The UI can display inches, feet, or centimeters without changing the stored metric values.

Optional evidence and inputs:

- `image`: exact width and height of the **orientation-normalized measurement raster**, plus reference corners, endpoints, or polygon outline in that raster's continuous pixel coordinates. Origin is top-left; x points right and y points down. These are not CSS coordinates. They need not be the original JPEG dimensions: the photo-plane screen can downsample the working raster. The original photograph is not automatically retained by the record. `originalExifOrientation`, if known, is provenance, not another instruction to rotate the already normalized points. Optional `sha256` identifies the exact associated raster-file bytes when retained by a host.
- `inputs`: restricted numeric values needed to reproduce the computation, such as reference dimensions, known target length, focal lengths in pixels, principal point, or camera height and downward ray angle. A camera profile must describe the exact same lens, zoom, orientation, crop, and raster size as its endpoints. Matching width/height alone does not prove a correct profile.
- `capture`: sanitized output from `MeasurementCore.validateCapture`, containing meter-valued points, camera position, session, timestamp, and normal tracking. World coordinates are right-handed with Y up. X/Z form a horizontal floor plane. Points from different sessions must not be combined. Camera optical-axis calculations use a separate camera convention internally; the record stores their scalar depth/range, not camera coordinates mislabeled as world coordinates.
- `calibration`: calibration identifier, method, and a `verified` claim. This field is false for app-generated measurements. Imported flags do not establish trust.
- `uncertainty`: interval bounds for named quantities. `bounded-input` describes deterministic propagation of declared bounds, not a confidence interval. `empirical` requires a separately established validation process; optional `coverage` is a probability only for such empirically justified intervals. Intervals must contain the recorded estimate. Unmodeled effects remain unmodeled.
- `context`: optional business, workspace, item, inspection, device, and capture-session identifiers. These labels are not permissions. An embedded Diamond host should supply its own authorized business/workspace context when the record is created.

The app's “export all” file is a batch container `{schemaVersion:"1.0", records:[...]}`. Validate every entry in `records` with this schema. The batch container itself is not a single measurement record.

The semantic validator intentionally adds checks that JSON Schema cannot express concisely: finite JavaScript numbers; pixel points inside the declared dimensions; matching raster sizes; ordered interval bounds that contain the estimate; normalized tracking/frame constraints; and matching capture/record session and source. Validation proves format consistency only. It does not certify the scene, endpoint selection, dimensions, calibration, lens distortion, tracking accuracy, or measurement's physical correctness.

## 4. Diamond Mobile integration plan

### A. Add a separate local Measure feature

Embed the `web/` assets in an appropriately restricted WebView or port the interface while retaining the same pure math. Reuse the native capture bridge from this package for supported devices. The native shells here are standalone starters; they are not patches to Diamond's production shell. Place the feature beside, rather than inside, the signed inspection-results viewer. Photos and manual reference measurements can run locally without a Vision service.

Business context should originate from the existing host selection. Preserve the current Rust core, workspace boundaries, and owner grants. A newly imported consumer record is an attachment for review. It must not be parsed as `gg-spatial-result/1`, because Mobile's current strict spatial parser expects a different contract. [Mobile spatial contract](https://github.com/dxg197/GG-AntFarm-Mobile/blob/08bce7923cfcc42587994ed6d2c9869ae405287f/core/antfarm-spatial/src/lib.rs)

### B. Begin with explicit export/import

The adapter has one pure operation:

```js
const {prepareLocalImport} = require('./integrations/diamond-adapter.cjs');
const attachment = prepareLocalImport(record, {
  businessId: activeAuthorizedBusinessId,
  workspaceId: activeAuthorizedWorkspaceId,
  canImportMeasurements: hostHasAuthorizedThisImport
});
```

All three inputs come from the trusted host, independently of the imported JSON. `canImportMeasurements` is an adapter argument, **not a newly implemented Diamond capability or network operation**. The host must enforce its real access checks before calling it. The adapter rejects missing or mismatched business/workspace IDs and returns a cloned unsigned attachment with a local content fingerprint. It does not create a transport endpoint, pair a desktop, send a message, change inventory, or grant access.

A standalone export normally has an empty context. A receiving host must require explicit user selection of the intended authorized scope before creating a new bound attachment, and must retain the original import for provenance. Do not silently overwrite a preexisting different business/workspace identifier to make a check pass. In an embedded feature, assign the scope at record creation and avoid this ambiguity.

The fingerprint is a deterministic local SHA-256 content identity for this adapter. It uses sorted-key JSON; it is **not** the existing RFC 8785 evidence hash, a cryptographic signature, or proof of who made the measurement.

### C. Add a reviewed production transport later

The inspected Desktop capture documentation already defines `capture.send`, `geometry.ask`, producer identity, explicit business IDs, and server-enforced grants. Keep those boundaries. A future measurement-attachment endpoint needs an explicit schema, authorization rule, lifecycle, and tests in the real repository; this handoff deliberately does not invent an accepted link message or reuse `capture_begin` for a payload it rejects. A free local measuring tool can coexist with the current Business-tier inspection workflow; this package does not alter that entitlement policy. [Existing capture/access protocol](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/docs/INSPECTION_CAPTURE.md)

## 5. Vision Engine integration plan

### Calibrated image measurements

A detector or segmentation model can propose an object edge, reference corners, or defect endpoints. It cannot create physical scale merely by assigning a label or a confidence score. Convert proposed points back from any model crop/resize into the exact measurement raster. Confirm the reference size and same-plane assumption before calling `planar-size`; keep a user correction step for the proposed geometry. Distance from a known target additionally needs matching camera intrinsics and the frontoparallel target assumption.

The local CLI implements these operations:

| Operation | Essential inputs | Output |
|---|---|---|
| `planar-size` | Measurement raster, four ordered reference corners, width/height in meters, two endpoints, explicit same-plane assertion | Length on the reference plane. |
| `known-target-range` | Raster, known edge length, endpoints, matching intrinsics, explicit frontoparallel assertion | Optical-axis depth and straight-line range to the edge midpoint. |
| `ground-distance` | Camera optical-center height, ray depression angle, optional declared bounds | Horizontal ground distance, slant range, deterministic bounds. |
| `tracked-distance` | Two normal-tracking points in one metric capture | Point-to-point size. |
| `camera-distance` | Camera position and one target point in one capture | Straight-line camera-to-target range. |
| `box` | Origin followed by width, depth, and height adjacent endpoints, matching the UI/native capture order | Rectangular-box dimensions and volume, after angle checks. |
| `room` | Ordered simple horizontal floor polygon and optional constant height | Floor area, perimeter, wall lengths, optional volume. |
| `validate-record` | `record` containing one measurement | `{valid, errors}`; format checks only. |

`vision_bridge.measure(request)` returns the same result from Python. The executable path and CLI arguments are configured by the developer, never by an imported record. Requests are capped at 1 MiB and subprocess execution at 10 seconds. There are no uploads or hidden model calls in this bridge.

`attachDetection(record, {modelId, score})` preserves model output in a separate `detection` object with `scoreMeaning: detector-output-not-measurement-accuracy`. A 0.99 model score does not imply 99% dimensional accuracy. No box-to-meters inference is provided.

### Dimension thresholds and uncertain defects

`compareTolerance(record, {quantity, min, max}, trustedEvidence)` supports an operator's comparison, not an automated inspection disposition. It returns `unassessed` if the record is synthetic/unvalidated, calibration is unverified, no interval exists, or host-owned evidence is missing/mismatched. Evidence must bind a trusted calibration/validation study to this exact record fingerprint. Reading self-declared `verified:true` from an imported file is insufficient.

With accepted evidence and an interval, the helper reports `within-interval`, `outside-interval`, or `overlaps-limit`. It always returns `reviewRequired:true` and `inspectionDisposition:null`. For a one-sided defect limit, use a nonnegative range such as `[0, limit]`. If the uncertainty interval straddles the limit, the result remains a review case. No function automatically passes a part, fails a part, releases stock, or changes a hold.

The checked-in example and tests exercise synthetic behavior. The positive trusted-evidence test constructs a test-only registry response to verify branching; it is not evidence that a device or method has been physically validated.

### Existing 3D reference comparison

For future surface/reference inspection, preserve the existing metric cloud path and call the actual Vision functions `register_clouds(source, target, ...)` or `compare_reference(source, target, ...)` with validated `Cloud` inputs. They produce the existing schema and preserve frame/hash/registration checks. Consumer point picks and a box volume are not a reconstructed dense cloud. Do not fabricate PLY data, sensor depth, signed evidence, or a shop-coordinate transform from them. [Current Vision pipeline](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/vendor/vision_engine/spatial/pipeline.py)

Keep `gg-inspection-result/1` and `gg-spatial-result/1` in their existing verification paths. The current signed result formats include canonical evidence hashes, audit-chain metadata, and signatures; their consumers have independent trust requirements. This package's unsigned consumer record cannot substitute for them. [Spatial schema](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/vendor/vision_engine/spatial/schema_spatial_result_v1.json); [2D consumer](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/core/inspection_results.py)

## 6. Acceptance evidence and remaining work

The integration test suite exercises all measurement modes, scalar/area/room records, sanitized native captures, image dimensions/orientation, uncertainty intervals, synthetic status, finite numbers, scope mismatches, calibration trust, detector-score separation, real CLI execution, and a real Python-to-Node call. It verifies deterministic behavior with known inputs. It does not establish camera, AR, or inspection accuracy.

Before a production Diamond release, the owner/developer still needs to integrate the feature in the real shell, run native builds, test device permissions and lifecycle, implement an authorized attachment import/storage path, and conduct physical measurement studies on supported devices and conditions. Before dimensional inspection use, add a trusted calibration registry, versioned validation studies, method-specific uncertainty, and the organization's explicit review/disposition workflow. The current handoff intentionally leaves all actual measurements unvalidated until that evidence exists.
