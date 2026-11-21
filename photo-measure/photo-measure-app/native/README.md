# Native Photo Measure applications

These projects host the shared browser interface and add real native AR capture. They are source deliverables, not signed applications. **Neither native project has been built or tested on a physical device in this delivery environment.** A macOS/Xcode build and an Android SDK/Gradle build are release gates, not completed checks.

## What is implemented

- iOS: Swift/UIKit shell with WKWebView, native photo/file selection, camera permission, ARKit/SceneKit camera view, detected-plane raycasts, anchor markers, undo, finish, cancellation, interruption handling, and native share-sheet export.
- Android: Kotlin shell with an isolated local WebViewAssetLoader origin, system file/photo picker, native save dialog, ARCore installation/camera permission handling, GLSurfaceView camera background renderer, detected-plane hit tests, numbered markers, undo, finish, cancellation, and interruption handling.
- Both: distance, box, and room capture with a common versioned JSON result. Computation of length, box dimensions, floor area, and perimeter belongs to the shared web core.
- Both: a reachable **3D scan** tab starts a sampled moving-camera capture, outlines the recorded crop, and exports its images, camera intrinsics and metric camera poses as a folder. Reconstruction runs in the companion spatial inspection SDK; the native shell does not yet run that Python pipeline on the phone.
- Photos, dimensions, and native capture payloads are not uploaded by this source. No cloud anchors, geospatial APIs, ads, analytics SDKs, or LLM are used. Android Google Play Services for AR installation and platform/vendor services are outside this application's measurement data path.

The Distance, Box and Room implementations use detected planes. The 3D scan implementation records RGB views and AR camera motion for subsequent triangulation. LiDAR/depth-point sampling, a complete surface mesh, automatic room reconstruction on the phone, image segmentation, and automatic edge selection are not implemented in the native shell.

## Shared asset preparation

From the package root, run:

```sh
python3 scripts/sync_native_assets.py
```

The host apps expect `web/` to be copied, preserving relative paths, into:

- `native/ios/PhotoMeasure/Resources/www/`
- `native/android/app/src/main/assets/www/`

Do not point either privileged bridge at a remote website. The asset directories are runtime inputs; package them when handing over a ready-to-open native project. Repeat synchronization after every web code change.

## Capture bridge

The trusted main web UI requests capture as follows:

```js
// iOS
window.webkit.messageHandlers.photoMeasure.postMessage({action: 'capture', mode: 'distance'});
// Android
window.PhotoMeasureNative.capture(JSON.stringify({mode: 'distance'}));
```

`mode` is `distance`, `box`, `room`, or `scan`. The shell invokes `window.PhotoMeasureBridge.receive(payload)` when capture finishes or fails. The app must define that callback before requesting capture. The first three modes use the point result below. `scan` uses the folder export contract described later in this document.

```json
{
  "schemaVersion": "1.0",
  "sessionId": "unique-native-session-id",
  "coordinateSystem": "right-handed-y-up",
  "units": "m",
  "tracking": "normal",
  "timestamp": "2026-11-20T12:00:00Z",
  "points": [{"x": 0.2, "y": -0.5, "z": -1.4}],
  "pointLabels": ["target"],
  "cameraPosition": {"x": 0, "y": 0, "z": 0},
  "source": "arkit",
  "mode": "distance",
  "captureMethod": "existing_plane_geometry",
  "accuracyValidated": false
}
```

The timestamp above is an illustrative schema value. Actual captures produce the current UTC timestamp. `source` is `arkit` or `arcore`. Platform-specific monotonic frame timestamps are optional metadata; they must not be treated as wall-clock dates.

### Coordinate and point contracts

Coordinates are right-handed, Y-up metres in one native session. X/Z directions are session-relative and are not compass directions. Negative Z commonly lies ahead of the initial camera. Never combine points from different sessions by treating their raw coordinates as one world frame.

| Mode | Point order | Camera reference |
| --- | --- | --- |
| Distance | One target point | Camera pose from the same measurement frame |
| Box | Common origin, width endpoint, depth endpoint, height endpoint | Latest finish-frame pose, metadata only |
| Room | At least three floor corners in perimeter order, without repeating the first | Latest finish-frame pose, metadata only |

Box order is user-friendly and differs from the shared core's `origin, xEndpoint, yEndpoint, zEndpoint` order. Call `boxFromEdges(points[0], points[1], points[3], points[2])` to map width, height, and depth correctly. Room captures must remain at one floor level. The native capture rejects a set of floor points whose maximum minus minimum Y exceeds 0.02 m, and rechecks current anchor positions at finish; the shared core performs final geometry validation with the same default level tolerance. This threshold is a geometry gate, not an accuracy claim.

In distance mode the first successful Measure action returns immediately, so the camera and target describe the same instant. Box/room capture uses the current tracked anchor positions when finishing. Capture does not accept limited tracking. Backgrounding or interrupting an active session cancels it, requiring a new session.

Errors have the shape `{"error":{"code":"camera_denied","message":"..."}}`. Codes include `cancelled`, `ar_unavailable`, `camera_denied`, `camera_unavailable`, `session_interrupted`, `ar_failed`, `renderer_failed`, `invalid_mode`, and `busy`. An error must not be converted into zero distance or reused coordinates.

## Native export

### Spatial scan folder

The native shell opens on **3D scan** by default, with other measurement modes still accessible. Tap **Open 3D scan**, wait for normal tracking, then tap **Start scan**. The camera is opened only after that explicit launch action. Keep the objects still and move the phone around them. The recorder accepts up to 30 views over 15 seconds. Tap **Finish and save** to export a folder; its files are `manifest.json` and `frame_0000.jpg` entries. The complete folder is needed for reconstruction. iOS uses a document-picker folder export, while Android creates a subfolder inside a user-selected document tree.

The manifest schema is `diamond-spatial-capture/1`. Each view has its own intrinsics, exact byte hash, timestamp and OpenCV camera-to-world matrix. The saved pixel crop is at most 1280 by 1280 and is unrotated relative to the physical camera image. Export returns a separate UI confirmation with `schemaVersion="diamond-spatial-export/1"`, `mode="scan"`, `exported=true`, `frameCount`, `sessionId`, `filename`, and `accuracyValidated=false`. This confirmation is not a measurement or reconstruction result.

The companion `photo-measure-vision-integration/docs/SPATIAL_MOBILE.md` contains the manifest, pose conversion, SDK import call and Diamond host integration details. Native source is wired into the companion application, but native builds, export-provider behavior and physical accuracy still need device testing.

### Individual measurement exports

Browser blob-download navigation is not a dependable native WebView save path. Route user-initiated exports through:

```js
const file = {name: 'measurement.json', mimeType: 'application/json', base64: '...'};
// iOS
window.webkit.messageHandlers.photoMeasure.postMessage({action: 'saveFile', ...file});
// Android
window.PhotoMeasureNative.saveFile(JSON.stringify(file));
```

The payload must encode the bytes as Base64, not a data URL. Maximum decoded size is 16 MB. Names cannot contain path traversal. iOS opens the native share sheet and deletes its temporary export after the sheet finishes. Android opens a system Save dialog and writes only to the user-selected destination. Cancelling that dialog leaves no saved file. Exports are not acknowledged as successfully saved merely because a native dialog opened.

iOS rejects bridge calls from iframes. A trusted planar iframe must send a request to the trusted parent web UI, which invokes the bridge. Android's bridge is process-wide for this WebView; security depends on serving only bundled assets and blocking foreign navigations/resources. Do not add remote content or unsanitized HTML to this privileged view.

## Device acceptance checklist

1. Build both debug projects using the documented toolchains. Resolve compiler/lint errors before marking native capture operational.
2. Test physical devices with and without AR support. Photo mode must remain useful on unsupported devices; AR requests must return an explicit unavailable result.
3. Test first-run camera denial, denial with no prompt, permission restoration, ARCore install/update, camera in use, phone calls, backgrounding, and app rotation.
4. Capture known distances and box dimensions at multiple angles. Confirm metric axis ordering, camera-relative range, and all four box point labels.
5. Measure rooms at one floor level. Test nonlevel and crossed polygons; shared validation must reject invalid geometry.
6. Test native photo selection and JSON import, including cancellation, large files, and rejected formats. Android uses its system picker for the HTML capture input; it does not launch a dedicated still-camera intent.
7. Test annotated PNG/JSON save operations, including cancellation and tablet share-sheet presentation. Verify exported files contain the intended dimensions and units.
8. Test malicious external navigation and iframe content. No foreign page may reach privileged capture or export APIs.
9. Establish an empirical error distribution before reporting a numeric accuracy or statistical confidence interval. The tracking label is platform state, not metrology certification.
10. Review signing, bundle IDs, app icons, accessibility, privacy manifest, all dependency licenses, SDK privacy declarations, and current store submission requirements before release.

## Official API references

- Apple ARSession: https://developer.apple.com/documentation/arkit/arsession
- Apple ARSCNView: https://developer.apple.com/documentation/arkit/arscnview
- Apple raycast queries: https://developer.apple.com/documentation/arkit/arraycastquery
- Android ARCore optional support: https://developers.google.com/ar/develop/java/enable-arcore
- Android ARCore hit tests: https://developers.google.com/ar/develop/java/hit-test/developer-guide
- Android WebViewAssetLoader: https://developer.android.com/reference/androidx/webkit/WebViewAssetLoader
- Android Gradle plugin 8.13 compatibility: https://developer.android.com/build/releases/agp-8-13-0-release-notes

These are newly authored adapters and camera shaders; no SDK sample source is vendored. Platform SDKs and Gradle dependencies retain their own licenses and terms.
