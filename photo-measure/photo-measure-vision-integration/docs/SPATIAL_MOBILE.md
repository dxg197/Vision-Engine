# Mobile capture for spatial inspection

The spatial extension uses a moving camera to observe a static scene from several positions. The native recorders supplied here produce a bounded sequence of RGB images, camera intrinsics and AR camera poses for that workflow. A reachable **3D scan** tab in the companion native application launches the new capture screen, provides Start and Finish controls, outlines the saved crop, and exports a complete capture directory through the platform file picker. These sources have not been compiled or validated on an iPhone or Android phone in this workspace. Integration into Diamond's production application remains a separate host integration task.

Use a guided short video or sampled image sequence as the default for **3D scan and inspection**. Retain a still-image option for quick planar measurement and detailed surface inspection. Capture duration alone is not a quality metric. Translation, stable tracking, overlap, image sharpness and visibility of the relevant surfaces determine whether a scan can support a measurement.

The companion native shell now opens on its 3D scan tab. The camera starts only when the user taps Open 3D scan. Object size, Distance, 3D measure, Room and Saved remain available. In an ordinary browser the original companion still defaults to Object size; use the separate spatial inspection web application for reconstruction.

## Included files and supported paths

| File | Responsibility |
| --- | --- |
| `photo-measure-app/native/ios/PhotoMeasure/SpatialCaptureRecorder.swift` | Sample ARKit RGB images with matched camera intrinsics and camera poses |
| `photo-measure-app/native/ios/PhotoMeasure/SpatialCaptureViewController.swift` | Guide capture, handle lifecycle and export the scan folder to Files |
| `photo-measure-app/native/android/app/src/main/java/com/generativegeniuses/photomeasure/SpatialCaptureRecorder.kt` | Sample ARCore CPU images with matched intrinsics and physical camera poses |
| `photo-measure-app/native/android/app/src/main/java/com/generativegeniuses/photomeasure/SpatialCaptureActivity.kt` | Guide capture and export a complete scan subfolder to a selected document tree |
| `photo_measure_vision/spatial_capture.py` | Validate and load a capture directory before native-pose reconstruction |
| `schemas/spatial_capture.schema.json` | Describe the capture manifest structure |
| `tests/test_spatial_capture.py` | Verify import geometry, resource limits, evidence hashes and malformed inputs |

A conventional video plus matched camera calibration can use marker-based pose estimation. A native capture bundle already contains AR pose estimates in metres and can use the native-pose path. A verified marker can check native scale, but this recorder does not perform that check. A downloaded MP4 and an arbitrary JSON pose list must not be silently described as authenticated AR capture.

## Capture behavior

The recorders request at most one sampled image every 0.5 seconds, stop offering frames at 30 images or 15 seconds, and publish a manifest only after at least three usable images are saved. Encoding and disk writes run off the UI thread. Only one camera image is held for encoding at a time; frames are skipped when the writer is busy. These settings bound work but are not a claim about real-time performance on any phone.

The Android scan screen selects the back-camera ARCore configuration whose CPU image long side is 1280 to 1600 pixels (the largest such), else the largest at or below 1600 pixels, else ARCore's default, which is often 640 by 480. The per-frame check that the image size matches the reported intrinsics is unchanged. The current source performs an exact centered crop of up to 1280 by 1280 pixels. It does not resize or rotate the geometry raster. Thirty maximum-sized crops contain 49,152,000 pixels, below the importer's 50-megapixel aggregate budget. Each saved frame records its source dimensions and crop origin. The focal lengths remain unchanged, while `cx` and `cy` are reduced by the integer crop offset.

**The host must show the recorded crop in its preview.** The included scan screens outline it using platform image-to-display coordinate transformations. A user otherwise could place the reference or a target inside the full camera view but outside the saved crop. Crop support is an implementation choice for this starter; a production resize path may replace it if both image resampling and calibration transforms are validated together.

The saved raster is the unrotated camera pixel array, with origin at the center of the upper-left pixel. `orientation_normalized=true` means no EXIF or screen-orientation transformation remains to be applied to that array. It does **not** mean that the picture appears upright relative to the user's display. `display_rotation_degrees` is the clockwise rotation (0, 90, 180 or 270) that would make the saved raster appear upright on the display at capture time; both portrait-locked apps therefore record 90 for a normally held phone. iOS derives it from the interface orientation relative to the sensor's landscape-right orientation; Android derives it from ARCore's image-to-view mapping for the current display geometry. It is presentation metadata; the reconstruction ignores it. Never apply that rotation to pixels without transforming intrinsics and camera axes consistently.

The current recorder manifests use an empty OpenCV distortion coefficient array and explicitly declare the platform pinhole assumption. They do not estimate residual lens distortion. The Android RGB converter respects Y, U and V plane row and pixel strides but assumes a limited-range BT.601 color conversion. The range is not read from the device; it must be validated per device model (full-range camera output converted this way loses contrast and clips). Device color fidelity must be validated before using color differences as inspection criteria. Geometric reconstruction and color inspection have separate validation needs.

## Coordinate contract

Every `world_from_camera` matrix maps column vectors from an OpenCV camera frame to one native AR world frame:

```text
p_world = world_from_camera @ [x_camera, y_camera, z_camera, 1]
```

The camera axes are x right, y down and z forward. ARKit and ARCore physical camera poses use x right, y up and z backward. Both recorder implementations postmultiply the native camera-to-world matrix by `diag(1, -1, -1, 1)`. The world frame is left unchanged. JSON matrices are lists of **rows**, even though native SIMD/OpenGL storage is column-major.

All frame poses must belong to the same uninterrupted native session. The importer sets `world_id=session_id` and `pose_units="m"`. World origin and orientation are arbitrary. Do not assume that a model's object axes coincide with world axes, and do not combine scans just because their session identifiers look similar.

ARKit provides `ARCamera.intrinsics` for the captured raster and `ARCamera.transform` for its camera pose. ARCore provides CPU-image intrinsics through `Camera.getImageIntrinsics()` and the physical pose through `Camera.getPose()`. The ARCore display-oriented pose, view matrix and GPU texture intrinsics are different interfaces and are not used here. See the official sources at the end of this guide.

## Connect iOS capture

Keep one strong recorder reference in the new capture view controller. Its output directory must be a new child of a host-owned application directory. Set `onProgress` to update the scan progress indicator. The recorder uses complete file protection for saved files; it does not request microphone access or record audio.

```swift
// Create once after AR world tracking starts; store as a controller property.
recorder = try SpatialCaptureRecorder(directory: newCaptureDirectory)
recorder?.onProgress = { [weak self] count in
    self?.updateScanProgress(savedFrames: count)
}

// Forward from the controller's existing ARSessionDelegate callback.
func session(_ session: ARSession, didUpdate frame: ARFrame) {
    switch recorder?.offer(frame) {
    case .limitReached?: finishSpatialCapture()
    case .stopped?: showRetakeMessage()
    default: break
    }
}

// User Finish or the frame/time limit calls this once.
recorder?.finish { result in
    switch result {
    case .success(let directory): self.importCompletedCapture(directory)
    case .failure(let error): self.showCaptureError(error.localizedDescription)
    }
}
```

The host methods in that example are integration points, not existing application APIs. Deliver UI operations to the main thread; AR session callbacks may arrive on another queue. Call `invalidate` when the session is interrupted, tracking resets, the app backgrounds, the camera configuration changes, or the user cancels. After interruption, create a new session and recorder instead of appending to the previous bundle. Wait for pending writes to finish before transporting or deleting its directory. The recorder's `finish` callback is the completion boundary for pending writes.

The current XcodeGen source directory includes new Swift files automatically. The companion web bridge accepts `mode="scan"` and launches `SpatialCaptureViewController`. Its `UIDocumentPickerViewController` exports the capture directory as a copy, then the source temporary directory is removed. Build with the application's deployment target and signing configuration. When integrating into Diamond's separate app, connect equivalent navigation and host-owned capture storage.

## Connect Android capture

Create the recorder on the host's application-private capture directory. Call `offer(frame)` immediately after `session.update()` while that frame is current, on the same session/render thread. The recorder snapshots camera intrinsics and pose before returning and closes its acquired camera image when background encoding completes.

```kotlin
recorder = SpatialCaptureRecorder(newCaptureDirectory) { count ->
    updateScanProgress(count) // callback is posted to the main thread
}

// In the existing render/session-update thread:
val frame = session.update()
when (recorder.offer(frame)) {
    SpatialCaptureRecorder.OfferResult.LIMIT_REACHED -> requestFinishOnce()
    SpatialCaptureRecorder.OfferResult.STOPPED -> requestRetakeOnce()
    else -> Unit
}

// User Finish or limit; call once. Callback arrives on the main thread.
recorder.finish { result ->
    result.onSuccess { directory -> importCompletedCapture(directory) }
        .onFailure { error -> showCaptureError(error.message ?: "Capture failed") }
}
```

`requestFinishOnce`, `requestRetakeOnce`, and the import/UI methods are host integration points. Keep capture state synchronized with Activity lifecycle and GL thread state. Do not replace the existing session's camera texture or update ownership merely to attach this recorder. Use the physical camera pose and CPU image from the same update. The recorder checks that the acquired image's Android sensor timestamp matches the current frame's corresponding timestamp when available.

The included `SpatialCaptureActivity` supplies this flow in the companion native shell. `MainActivity` launches it for `mode="scan"`; the manifest registers it as an unexported Activity. At Finish it uses `ACTION_OPEN_DOCUMENT_TREE` and writes a new scan subfolder through `DocumentsContract`, preserving and verifying the exact filenames. Copying runs off the UI thread. The folder manifest is written last; a failed export attempts to remove only the new partial destination folder. The temporary source is removed after completion.

Call `invalidate` for interruption, reconfiguration or pause, then call `finish` if the host needs a callback after pending image writes have drained. `close()` cancels without publishing a manifest and shuts down its executor. The host owns deletion or retention of partial captures; it must not delete a directory while a write is still active. A cancelled capture is not a complete evidence bundle.

## Import and reconstruct

```python
from photo_measure_vision.spatial_capture import load_capture
from photo_measure_vision.spatial_reconstruction import reconstruct_frames

# The host has accepted this directory as its own native capture or an explicitly
# identified import. This assertion is not a claim of verified physical accuracy.
capture = load_capture(
    capture_directory,
    accept_host_asserted_poses=True,
)
report = reconstruct_frames(capture["frames"], pose_source="native")
report["capture_provenance"] = capture["metadata"]
```

The importer accepts only unique flat filenames of the form `frame_0000.jpg` or `frame_0000.png`, checks exact byte hashes, rejects symbolic links and path traversal, checks saved-image dimensions against calibration, rejects images requiring EXIF rotation, and rejects malformed, reflected or scaled camera rotation matrices. Frame indices and timestamps must increase. It enforces the frame, duration, image-byte and aggregate-pixel limits itself, independently of the manifest's declared limits.

Hashes verify that decoded frames match the manifest. They do not authenticate the manifest or prove that the poses came from ARKit/ARCore. The explicit function parameter communicates the host's provenance decision. It is not a new user-approval requirement and should not create a repetitive confirmation dialog for the host's own capture.

Pass the capture metadata through the Vision Engine result/evidence adapter. Retain source-image hashes, frame timestamps, session/world identity, calibration, reconstruction settings and the quality report. Do not label sparse triangulated points as a complete surface, or calculate a whole object's volume from an incomplete visible cloud. A point-supported extent is an observed extent. Complete object dimensions and dimensional acceptance require a defined surface/landmark recipe and validation.

## Diamond and Inspection Station boundaries

The already-inspected Diamond Mobile spatial capture operation requires depth evidence. A photo/video sequence must enter through a new host operation or supported file import. These recorder manifests do not implement the existing depth contract, and renaming their schema does not satisfy it.

Reuse host pairing, business authorization, capture ownership, cancellation and evidence-retention policies for the new operation. Keep the standalone free measurement feature available according to the product's intended licensing policy. Business inspection publication must still use the Inspection Station's supported review and result-binding workflow. Derived video frames and a reconstruction report must not be fabricated into signed original-still Station result slots. Preserve the existing inspection adapter's explicit per-item/job binding.

Native AR tracking already estimates metric motion. A known marker can test that scale or establish a common marker coordinate frame. If a future scale correction is approved, apply one consistent similarity transform to **all** camera poses, reconstructed points, distances and object measurements, and record the correction. Applying a scale to only the object dimensions breaks the relationship between geometry and camera poses.

## Device verification before release

The automated importer tests do not validate native camera behavior. The mobile handoff needs the following concrete checks:

1. Build both companion targets and exercise the reachable new scan screen. Confirm backgrounding and tracking loss invalidate the active scan, file exports preserve the folder structure, and the camera is released. Port the screen and recorder into Diamond's actual mobile host.
2. Capture a printed, measured marker with an asymmetric corner pattern. Overlay its projected corners on the saved raster to detect flips, transposes, crop-offset mistakes and timestamp mismatches in portrait and landscape device orientations.
3. Verify known reference dimensions, camera baselines and target distances against independent physical measurements across representative supported phones. Record lens, focus behavior, lighting and object distance.
4. Measure frame encoding latency, memory, energy use and sustained tracking. Confirm busy writers skip frames and that all camera images are released.
5. Evaluate actual inspection recipes with held-out acceptable and defective parts. Include glossy/transparent surfaces, repeated patterns, texture-poor objects, occlusion, moving objects and insufficient-parallax scans. Reject scans whose geometry cannot support the requested decision.

Do not infer accuracy from the number of recorded frames. The current recorders do not produce dense depth maps, watertight meshes, hidden surfaces, or validated automatic defect verdicts.

## Official implementation references

- Apple ARCamera intrinsics: https://developer.apple.com/documentation/arkit/arcamera/intrinsics
- Apple ARCamera transform and camera-axis convention: https://developer.apple.com/documentation/arkit/arcamera/transform
- Apple ARFrame capturedImage and camera pixel buffer: https://developer.apple.com/documentation/arkit/arframe/capturedimage
- Google ARCore Camera CPU-image intrinsics, physical pose and tracking state: https://developers.google.com/ar/reference/java/com/google/ar/core/Camera
- Google ARCore Frame image acquisition, timestamps and release behavior: https://developers.google.com/ar/reference/java/com/google/ar/core/Frame
- Google ARCore CameraIntrinsics: https://developers.google.com/ar/reference/java/com/google/ar/core/CameraIntrinsics

Source documentation was checked during preparation of this integration handoff. Native compilation and physical-device validation have not been performed here.
