# Diamond Spatial Measurement and Inspection Handoff

Version 0.2.0 for the Diamond development team and Claude Code

## Purpose and release decision

Make a short guided scan the default for three dimensional measurement and inspection. A moving camera observes the same stationary scene from different positions. The implementation matches visible features, estimates camera poses, reconstructs points, and expresses the connected scene in metres using a verified reference or explicitly accepted native AR poses. Several objects can share that coordinate system and scale.

The moving camera supplies separated viewpoints over time, which can support the same triangulation geometry used by stereo cameras. The temporal separation matters: this implementation requires the scene to remain stationary while the camera moves. It does not reproduce the complete visual understanding of a living observer or reconstruct arbitrary independently moving objects.

Keep Quick Photo available for planar dimensions, labels, close surface detail, and the existing comparison and approved reference inspection workflows. A high resolution still can complement a scan when a small scratch or printed feature needs more detail. Video is the preferred capture for depth and shape; it does not replace every still image task.

This release contains working local reconstruction code, a development interface, a Vision instance adapter, native capture screens and recorders, examples, and automated tests. The iOS and Android sources still require compilation and physical phone testing. This package has not been deployed into Diamond production or validated for a particular defect class.

## What is implemented

| Component | Behavior | Qualification |
| --- | --- | --- |
| Automatic reference detection | Detects an ArUco marker and uses its confirmed physical edge length | The marker is identified automatically; its actual size is supplied and checked by the operator |
| Camera pose and metric reconstruction | Uses calibrated views, matched image features, triangulation, and bounded joint refinement | Requires a stationary scene, sufficient translation, and suitable image detail |
| Tracking beyond the reference | Registers additional views against points already in the metric map | Unconnected views remain unregistered |
| Surface reconstruction | Optional stereo processing adds visible surface samples from a registered pair | Partial surface estimates; no watertight mesh or hidden geometry |
| Several objects in one scan | Associates frame masks through shared reconstructed tracks | Ambiguous instance relationships remain unassigned |
| Measurements | Point distances, camera ranges, and observed point extents | Extents are not automatically the complete dimensions of an object |
| Inspection support | Flags comparable observed geometry differences and evaluates named landmark limits | Requires review; no automatic defect certification |
| Native capture | Records calibrated RGB frames and AR poses, then exports a folder | Source integrated into the starter apps; device builds are pending |

Automatic reference detection currently supports printed ArUco markers. It does not recognize the exact dimensions of arbitrary doors, furniture, or product categories. An exact product or reference catalogue can be added through a verified geometry provider later. Never infer a precise physical size solely from a category label.

## Run the local application

The source archive contains the original Photo Measure application and the expanded photo-measure-vision-integration package. Open a terminal in the integration folder and use Python 3.10 or later. Create a virtual environment, activate it, and install requirements-spatial.txt. The ordinary video import path also needs FFmpeg and ffprobe on PATH. The production SDK can accept decoded frames directly and does not require the development decoder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-spatial.txt
python -m photo_measure_vision serve
```

On Windows Command Prompt, activate with .venv\Scripts\activate.bat instead of the source command. In PowerShell, use .\.venv\Scripts\Activate.ps1. Open http://127.0.0.1:8765 on the same computer. The opening screen is 3D Scan. Choose Try a generated 3D scene and then Build 3D scan. Rotate the cloud, open Source frames, select two tracked points, and export the report or point cloud. The generated clip has known geometry and is labeled synthetic throughout the workflow.

The generated scene uses a 200 mm reference, and the demo loads that dimension automatically. The separate printable marker is nominally 100 mm. The example camera profile and 200 mm reference configuration apply to the rendered clip only; they must not be reused as calibration for an ordinary phone video.

The Quick Photo and Compare link opens the existing still and two dimensional video workflows. Neither the development server nor its localhost address is the production Mobile pairing transport.

```bash
python -m photo_measure_vision scan examples/spatial/scene.mp4 \
  --config examples/spatial/config.json \
  --dense --output local-output/scan.json \
  --ply local-output/observed-surface.ply
```

All project runtime modules and imports are included in the archive. Third party dependencies are installed from the supplied requirements. Neural model weights, FFmpeg binaries, and mobile platform SDKs are not bundled.

## Capture with a phone

Use the native 3D Scan screen in the companion application for capture with platform camera calibration. It records up to 30 sampled frames over 15 seconds, along with timestamps, camera intrinsics, tracking state, and a camera pose for each frame. The recorders preserve the native image coordinate system and use an exact crop with the principal point shifted to match. The screen code includes an outline for the recorded crop; its display alignment still needs device verification. Display rotation is separate from measurement coordinates.

The recorders export platform pinhole intrinsics with an empty residual-distortion coefficient list. They do not fit a new lens calibration or prove that residual distortion is negligible. Device qualification must check that assumption before making an accuracy claim.

Place the marker rigidly in the scene and measure the outer black square, excluding the white margin. The printable SVG is nominally 100 mm across that square. Print at actual size and check it with a ruler; printer scaling changes the measurement scale. Keep the reference and all measured objects stationary. Move the camera sideways, then around the visible surfaces. Maintain overlap and steady lighting. Stop when enough useful viewpoints have been recorded; a longer clip alone does not establish better geometry.

On iOS, export the capture folder to Files. On Android, select an export folder. Keep manifest.json and its listed frame files together. Import the directory using the SDK or scan command with --native-capture. The importer verifies raster dimensions, file hashes, timing, calibration, and pose matrices before processing.

```bash
python -m photo_measure_vision scan /path/to/capture-folder \
  --native-capture --config examples/spatial_native_config.json \
  --output local-output/native-scan.json
```

The supplied spatial_native_config.json uses the recorded native metric AR poses and labels that scale source explicitly. To use the printed reference instead, add a reference object to a copy of that configuration after verifying its actual size:

```json
{
  "dictionary": "DICT_4X4_50",
  "marker_id": 0,
  "side_length_m": 0.1,
  "size_verified": true
}
```

Store that object under the configuration's reference key. With a reference present, the capture analysis uses the saved intrinsics but reconstructs poses and scale from the marker. The recorded native poses are still validated as capture metadata but are not fused into the marker reconstruction. Without a reference, the recorded native metric poses supply the camera geometry. The two paths remain explicit.

An ordinary uploaded video needs a camera profile for the exact orientation-normalized, resized working raster. Resolution alone cannot supply focal length or lens distortion. Cropping, electronic stabilization, changing lenses, and zoom can invalidate a profile. The native capture route avoids asking ordinary users to type camera matrices.

## Reconstruction and measurement logic

The marker path detects its four corners and estimates the camera pose from their known geometry. SIFT features are matched between overlapping frames with mutual matching and geometric checks. Tracks cannot contain two observations from one view. Triangulation checks parallax, reprojection residuals, positive depth, and finite geometry. Outlier removal requires enough remaining consistent views.

Additional frames may be positioned through PnP against the existing metric map. A bounded joint refinement improves camera and point consistency while preserving the reference constraints. An independent rotation explanation check helps distinguish useful translation from apparent translation caused by noisy marker poses. If the reconstruction does not meet its checks, the report requests a retake and withholds measurements. Diagnostic points may remain visible for investigation.

The optional denser surface path rectifies a registered camera pair, estimates disparity, and checks texture, left and right consistency, depth, and parallax. It adds surface samples with original image coordinates. It does not generate a complete model, fill hidden sides, or compute enclosed volume.

Point to point measurements use selected reconstructed feature points. The selected points must correspond to the physical endpoints intended by the measurement; a nearby texture point may lie inside an edge. A camera range is the straight line distance from a particular camera position to a reconstructed point or observed object centroid. Optical depth is reported separately in object range records. Observed extents use the scene axes and include only reconstructed samples. A rotated part or incomplete surface coverage can change those extents without changing the underlying product dimensions.

## Integrate with the Vision Engine

Use one instance detector or segmentation model to identify several objects in each frame. The adapter does not train a separate model for each item. Supply the actual host inference callable and the verified loaded model identity. The callback receives an RGB image and a context containing its exact dimensions, frame identity, timestamp, calibration, and pose.

```python
from photo_measure_vision.spatial import analyze_spatial_frames

report = analyze_spatial_frames(
    decoded_frames,
    intrinsics=camera_profile,
    reference=verified_marker,
    static_scene=True,
    mask_provider=infer_instances,
    provider_identity=loaded_model_identity,
    dense=True,
)
```

Each callback result is a list of dictionaries with instance_id, family, and mask. A mask must be a nonempty boolean array covering the exact full frame raster. Undo model resizing, padding, cropping, and rotation before returning it. Masks cannot overlap. Instance IDs may change between frames; shared reconstructed tracks provide cross-view association. Conflicting or weak associations remain unresolved.

The report retains image and calibration provenance, source implementation and runtime versions, and hashes of the actual masks used. The optional plain background detector is a development baseline for separated, contrasting items. It is not a general object recognition model. The example spatial_vision_bridge.py supplies the callable wrapper and a proposed review attachment builder.

For peer comparison, comparable_coverage must be explicitly asserted. This means the items share a family, orientation, and visible surface coverage. A unique consistent majority of at least three items can support a difference flag. A whole batch can share a defect, so agreement does not establish correctness. Named landmark limits evaluate the particular distance defined by the recipe. A validated inspection recipe and approved references remain necessary for production decisions.

## Connect Diamond Desktop and Inspection Station

Run the Python reconstruction inside a Diamond worker or approved local Desktop process. Reuse existing pairing, selected business, permissions, cancellation, evidence retention, and job identity handling when adding the new capture import. Reject stale results after a capture, profile, account, model, or job attempt changes.

The spatial report uses diamond-spatial/1. The native capture manifest uses diamond-spatial-capture/1. These are new contracts. The current depth capture operation must not be bypassed by labeling an ordinary video as a depth capture. Likewise, derived video frames and point clouds must not be inserted into original still image slots.

The included attachment builder binds a complete report to an explicit business, job, and attempt and suggests review or retake. It creates unsigned derived evidence. It does not create a signed Station result, authorize itself using client-supplied business identifiers, or change a product disposition. Implement and review a host attachment operation before connecting that sidecar to production Station storage. The earlier Station adapter and its existing two dimensional contract remain in the package.

## Source map

| File or folder | Responsibility |
| --- | --- |
| spatial_reference.py | Verified marker specification, image generation, detection, and pose |
| spatial_geometry.py | Calibration, camera transforms, robust triangulation, and measured extents |
| spatial_reconstruction.py | Feature tracks, reference poses, map extension, refinement, and capture quality |
| spatial_dense.py | Bounded stereo surface estimates |
| spatial.py and spatial_assessment.py | Public scan API, object association, geometry comparison, measurements, and evidence |
| spatial_capture.py | Strict native capture folder import |
| ui/spatial files | Scan interface, source frame review, measurements, and export |
| native iOS and Android folders | Reachable scan screens, recorders, and folder export |
| examples/spatial_vision_bridge.py | Vision callback and proposed Station review attachment |
| docs/SPATIAL_MOBILE.md | Platform APIs, coordinate conversion, integration steps, and remaining phone work |

## Verification and release work

The automated suite exercises metric geometry at different depths, rotation and distortion, outlier rejection, insufficient parallax, signed stereo disparity, camera coordinate conversion, malformed capture bundles, cross-view object association, and conservative inspection statuses. Generated images exercise actual reference detection and feature matching. HTTP integration tests exercise the analysis route and report payloads. See SPATIAL_VALIDATION.md for the final recorded run and remaining checks.

All 167 Python tests passed, including five companion and actual host conformance checks run with their source paths enabled. The companion app also passed 19 core checks, 15 integration checks, and asset parity checks. The packaged generated clip registered eight views, reconstructed 1,500 sparse points and 10,000 additional stereo samples, and associated three objects. Its recovered camera baseline was 0.3384 m against a synthetic truth of 0.3600 m, approximately 6 percent error. This illustrates why a small pixel residual does not establish physical measurement accuracy.

Browser interaction and visual layout checks remain to be run: Chromium could not launch in this execution environment. JavaScript syntax and actual HTTP behavior were checked, and the package includes a browser workflow script for the development team.

Synthetic results demonstrate implementation behavior. They do not establish accuracy on a phone. Before distribution, compile both native applications and verify permissions, lifecycle, orientation, autofocus, camera changes, export, and cancellation on representative devices. Measure known physical targets across distances and lighting conditions. Record absolute error, relative error, repeatability, scan failures, and false acceptance of invalid captures.

Validate each intended defect category separately. Missing components, visible shape differences, scratches, and material defects have different evidence requirements. Textureless, reflective, transparent, moving, or occluded surfaces can defeat reconstruction. An optional depth sensor can later supplement the pipeline, but this implementation does not require a LiDAR sensor and does not currently fuse hardware depth maps.

The next production priorities are mobile build validation, physical measurement qualification, the actual Vision instance model adapter, and the new authorized capture and attachment operations in Diamond. Dense fusion across many views, mesh construction, CAD registration, general product reference recognition, and automatic defect decisions are additional work beyond this release.

## Technical sources

- [OpenCV camera calibration and reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) documents the camera model, distortion, pose, and stereo operations used here.
- [OpenCV ArUco detection](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) describes marker identification and calibrated pose estimation.
- [COLMAP tutorial](https://colmap.github.io/tutorial.html) explains reconstruction from overlapping viewpoints and capture conditions that affect success. COLMAP is not a runtime dependency of this release.
- [ARCore Depth](https://developers.google.com/ar/develop/depth) describes depth from motion and hardware sensor support. Hardware depth fusion is not included here.
- Platform camera and image API references are listed in SPATIAL_MOBILE.md.
