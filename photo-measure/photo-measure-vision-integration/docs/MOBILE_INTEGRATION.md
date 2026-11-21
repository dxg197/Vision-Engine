> This document describes the preserved two dimensional integration. For the new 0.2.0 spatial scan, read [SPATIAL_HANDOFF.md](SPATIAL_HANDOFF.md), [SPATIAL_MOBILE.md](SPATIAL_MOBILE.md), and [SPATIAL_VALIDATION.md](SPATIAL_VALIDATION.md).

# Integrating with Diamond Mobile

This kit provides working local Python analysis and a Desktop inspection adapter. Diamond can expose the result through a free mobile feature with Measure, Compare, and Inspect screens. The Python, NumPy, Pillow, and SciPy runtime in this package has **not** been bundled into an iOS or Android app. Native builds, an actual Vision Engine model adapter, and any new mobile transport remain implementation work.

## Reuse the existing measurement application

Keep the companion Photo Measure 0.2.0 source as the starting mobile interface. Its photo measurement, Distance, Box, and Room workflows already have their own capture assumptions and result contract. Add Compare and Inspect alongside them. This kit's `mode="measure"` measures multiple planar silhouettes; it does not replace the companion app's camera distance or 3D capture calculations.

Map a new analysis report into an overlay with one selectable region per `objects[]` entry. Show the selected object's dimensions, `assessment.status`, reasons, and warnings. A report uses `schema_version="photo-measure-vision/1"`; the original measurement records use a separate contract. Preserve both contracts rather than silently converting a batch report into one scalar measurement. Display pixel dimensions when metric scale is absent, and preserve `review_required` and `validation_status` in exports.

## Choose the execution location

**Desktop first:** run this SDK inside Diamond Desktop's existing Python process and reuse its approved business file storage. Add a separately reviewed photo evidence transport or import operation from Mobile. Current Mobile spatial capture expects depth and rejects photo-only capture with `needs_depth`; it cannot carry an ordinary photograph merely by relabeling the request. Authentication, pairing, current business permissions, payload limits, and evidence retention belong in the host operation. The exact inspected boundary and source links are in [STATION_INTEGRATION.md](STATION_INTEGRATION.md).

**On the phone:** retain native camera capture and implement equivalent geometry, feature extraction, comparison, and reference persistence around an in-process mobile inference runtime. Preserve the contract and run the numerical conformance fixtures when porting. A compatible exported model could use an available mobile runtime; [ExecuTorch's Apple runtime documentation](https://docs.pytorch.org/executorch/stable/apple-runtime.html) is a possible starting point. This kit does not include that integration, an exported model, or tested mobile performance. Keep the standalone free feature independent of any existing paid Business entitlement; do not change existing permissions by routing around them.

## Connect an actual instance model

Use one shared detector or instance segmentation model to find several objects in a frame. The kit invokes the exact callback `mask_provider(image, context)`. `image` is a copy of the orientation-normalized RGB working raster. `context` includes its width and height, mode, and source metadata. The callback returns a **list** of dictionaries:

```python
{
    "instance_id": "part-17",       # unique within this frame
    "family": "bracket-a",         # compare only equivalent parts
    "mask": full_raster_bool_mask  # NumPy bool array, shape (height, width)
}
```

Masks must be nonempty, nonoverlapping, and aligned to that exact raster. Restore any model crop, padding, resize, or rotation before returning a mask. Do not send a model's bounding box as a pixel mask or assume its coordinate transform. Preserve the original encoded image bytes separately; EXIF normalization and downsampling change the working raster, not the original evidence hash.

This callable wrapper uses no assumed Vision Engine method name. Supply the inference callable and verified loaded-model identity from the actual host implementation:

```python
from photo_measure_vision.pipeline import analyze_image

def compare_with_vision(original_bytes, infer_instances,
                        loaded_model_identity, calibration=None):
    def mask_provider(image, context):
        # Host callable returns the exact list described above.
        return infer_instances(image, context)

    return analyze_image(
        original_bytes,
        mode="compare",
        mask_provider=mask_provider,
        provider_identity=loaded_model_identity,
        calibration=calibration,
        comparable_pose=True,
    )
```

`loaded_model_identity` contains `model_id`, `version`, and the lowercase SHA256 of the verified model artifact or manifest. Include inference-affecting provider configuration in that manifest. Setting `comparable_pose=True` records a real operator/host assertion about comparable family, pose, scale, and lighting; it must not be an unconditional UI default. Metric geometry does not rectify the appearance descriptor or establish scale for objects at another depth.

## Bridge the screen to the host

The following is a **proposed new bridge envelope**, not an existing Diamond command or endpoint:

```json
{
  "request_id": "capture-session-request-17",
  "action": "analyze_image",
  "mode": "compare",
  "evidence_ref": "host-owned-original-reference",
  "comparable_pose": true,
  "calibration": null
}
```

The native host validates the request, resolves its own evidence reference, checks current permissions, runs the selected executor, and returns the SDK report with the same request ID. Reject stale responses after capture, account, profile, or model changes. The UI must not supply an arbitrary local file path, authorize itself through a business ID, or fabricate a signed Station result. For production inspection, use the adapter's immutable job/attempt binding and explicit per-item check mapping described in the Station integration guide.

## Handle short video correctly

Native capture should decode bounded RGB frames in-process, with orientation already applied. This SDK accepts at most 30 frames over a 15-second span, at most 1600 pixels per side, and a 50-megapixel aggregate budget. Each frame supplies `image`, `frame_index`, `timestamp_s`, and `orientation_normalized=True`.

```python
from photo_measure_vision.pipeline import analyze_frames

def measure_clip(decoded_frames, calibrations_by_frame):
    return analyze_frames(
        decoded_frames,
        mode="measure",
        calibrations=calibrations_by_frame,
    )
```

Calibration keys are integer frame indices. Each value contains `corners_px`, physical `width_m` and `height_m`, exact `image_width` and `image_height`, and `coplanar_asserted=True`. Obtain calibration separately for each measured frame; a moving camera invalidates blind reuse of one photograph's homography. Uncalibrated frames stay in pixels. The FFmpeg wrapper is a development convenience, not the production mobile decoder.

Track IDs represent provisional continuity. Ambiguous crossings or missed observations can create new IDs, so the report does not claim a verified physical item count. Repeated frames are correlated and cannot become independent approved examples. Preserve clip hashes and frame timestamps. Sampled video frames are derived evidence and do not fit the existing Station original-still slots.

## Enroll a batch and inspect it

After review, an operator can approve several known-good physical instances from one scene or compatible scenes through `enroll_reference_bank`. Group equivalent product families and viewpoints. Keep one representative per video track. This is one shared reference bank, not an independently trained model for every physical item. The bank binds the selected instances, approving operator, feature source, detector settings, and optional dimensional limits. Changing the model or recipe requires rebuilding and approving the bank.

Peer comparison identifies differences within a group; a whole group can share a defect. Inspect compares against approved references and explicit limits, while keeping review mandatory. The included baseline uses engineered features. A future [PatchCore implementation](https://anomalib.readthedocs.io/en/stable/markdown/guides/reference/models/image/patchcore.html) could build a memory bank from normal image patches for richer anomaly localization. PatchCore, its weights, training, and validation are not included here.

Before release, build the actual mobile shell, verify camera permissions and lifecycle behavior, test encrypted evidence handling and cancellation, and benchmark representative phones. Validate dimensions against measured ground truth and evaluate each intended defect type on held-out production images. Keep operator review until those results support a defined acceptance policy.
