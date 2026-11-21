> This document describes the preserved two dimensional integration. For the new 0.2.0 spatial scan, read [SPATIAL_HANDOFF.md](SPATIAL_HANDOFF.md), [SPATIAL_MOBILE.md](SPATIAL_MOBILE.md), and [SPATIAL_VALIDATION.md](SPATIAL_VALIDATION.md).

# Photo Measure Vision Engine Integration Handoff

Version 0.1.0 · 20 November 2026 · Prepared for Diamond Mobile and Vision Engine development

This handoff provides the implemented source and instructions for a free local measurement and visual comparison feature. The new kit measures several objects in a still image, compares members of a group, and inspects objects against an explicitly approved reference bank. It also analyzes short videos with provisional tracking and includes an in-process adapter for Diamond's existing inspection job and review store. The complete download includes the earlier Photo Measure 0.2.0 app and native capture starters.

The development pipeline is runnable today. Its default detector expects separated objects on a plain background; a host callback can supply masks from the actual Vision Engine instance detector. Neural model weights, a production mobile inference runtime, and a signed Station inference implementation are not included. The software and synthetic geometry are tested; physical accuracy and defect detection performance on real parts have not been established.

## Product behavior

The application has three analysis modes. Measure reports dimensions for every included silhouette. Compare asks which comparable items differ within the same scene. Inspect compares each item with approved examples and optional dimensional limits. A user can capture several items together, approve several reference examples together, and then inspect a later group without training a separate model for each physical item.

| Mode | Required context | Result meaning |
|---|---|---|
| Measure | Visible, separated silhouettes; a known coplanar rectangle for physical scale | Pixel dimensions or estimated physical width, height, and silhouette area |
| Compare | Comparable family, viewpoint, scale, and lighting; a consistent strict majority of at least three | Peer-consistent, different, ambiguous, or unassessed |
| Inspect | An approved reference bank with matching pipeline provenance; optional specification bounds | Reference-consistent, suspected-difference, outside-spec-estimate, or unassessed |

A peer difference is not a defect verdict. Five identical good items and one damaged item may support a useful outlier finding, but five identically damaged items and one good item can reverse that interpretation. A balanced group of three items of each shape has no justified majority; this implementation returns ambiguous. A bank of independently reviewed good items or an explicit acceptance criterion provides the additional basis for an inspection decision. Even then, this development kit retains human review.

The comparison feature processes multiple instances from one scene. It shares the detector and feature extractor across the group, then compares the resulting object features. A batch may contain several families only when the detector or host provides the correct family labels; comparison takes place within each family. The simple UI applies one family label to the whole scene. The included baseline does not automatically determine SKU or serial identity.

## What is included in the download

The full archive contains the original photo-measure-app folder and the new photo-measure-vision-integration folder. The original app retains its Photo Size, Distance, Box, and Room workflows, native capture source, and earlier handoff. The new folder contains the Python SDK, local development UI, command line entry point, Station adapter, consumer-record converter, synthetic images and video, and executable tests.

The complete source is supplied. There is no paid inference service, account dependency, telemetry endpoint, or bundled neural weight download. NumPy, Pillow, and SciPy are installed through the requirements file. FFmpeg is an additional local development dependency for reading video files. The production decoded-frame API does not require an FFmpeg subprocess.

The free app can run core measurement and comparison locally once a suitable mobile runtime is integrated. Store distribution, support, model updates, and any optional hosted inference still have operational costs. This handoff does not change Diamond's existing business capabilities or grant permission to access business records. The authored application code and third-party dependencies should follow Diamond's normal distribution and license process.

## Start the development app

Use Python 3.10 or newer. From the photo-measure-vision-integration folder, create an isolated environment, install the dependencies, and launch the local server:

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m photo_measure_vision serve
```

On Windows, create the environment with py -m venv .venv, activate it with .venv\Scripts\activate, and use python for subsequent commands. Open http://127.0.0.1:8765 on the same computer. The server binds only to loopback and is a development harness, not a service for other devices. Installing dependencies may need an internet connection; analysis does not contact a cloud service.

Click Try sample scene and Compare items. The synthetic image contains five 100 by 60 pixel rectangles and one 80 by 60 pixel rectangle. Its explicit full-plane calibration maps one pixel to one millimeter, so the expected dimensions are 100 by 60 mm and 80 by 60 mm. This exact synthetic scale is not a promised accuracy on real photos.

For the inspection flow, load the known-good reference scene, run analysis, select at least three examples, enter the approving operator, and confirm independent approval. Build and download the reference bank. Load the comparison scene in Inspect mode. The smaller item should be a suspected difference. The command line example in README additionally loads width, height, and area limits, producing an outside-spec-estimate finding.

JPEG, PNG, and WebP stills are accepted. HEIC needs an explicit native conversion or export. Originals are limited to 25 MiB and 24 megapixels; the working raster is reduced to a maximum 1600-pixel edge. The UI permits video uploads up to 50 MiB; the standalone development decoder permits local files up to 100 MiB. Both enforce a clip duration of at most 15 seconds and at most 30 sampled frames. Video decoding requires ffmpeg and ffprobe on PATH.

## Image coordinates and physical measurements

The image reader hashes the retained original encoded bytes, applies EXIF orientation, converts to RGB, and bounds the working raster. It records the original dimensions, oriented dimensions, working dimensions, and a separate working-raster hash. Pixel boxes, masks, reference corners, and measurements refer to that exact working raster. The UI displays the server-normalized raster before a user selects calibration points, avoiding browser and decoder orientation disagreements.

A calibration names four corners of a known rectangle in top-left, top-right, bottom-right, bottom-left order, its true width and height in meters, the working image dimensions, and an explicit coplanar assertion. The homography maps those image coordinates to a physical plane. The code rejects degenerate or nonconvex corners, raster mismatch, missing coplanar assertion, and projective-horizon problems. Four golden-coordinate fixtures match the earlier JavaScript geometry implementation.

Width is the longer side and height is the shorter side of an oriented bounding rectangle around the silhouette. They are not product-axis dimensions unless the recipe establishes those axes. Area is the mapped silhouette area; pixel holes are excluded. It is not a surface area or volume of a three-dimensional part. A raised part, curved surface, lens distortion, motion blur, an inaccurate reference dimension, or an imprecisely placed corner can create measurement error that the synthetic tests do not quantify.

A visible calibration card is itself a foreground item to the simple detector. Exclude that detected item and rerun, or supply explicit masks from the Vision provider. If the known rectangle describes the entire measurement plane, do not exclude every item inside it. A single image without scale evidence reports pixels. Distance, Box, and Room remain in the companion app and do not become automatic 3D reconstruction through this integration.

## Vision Engine callback

The integration entry point is analyze_image. It takes the original image bytes, a mode, optional calibration, detector options, a comparable-pose assertion, and an approved bank for inspection. A production host can supply mask_provider together with provider_identity. The host loads and verifies the actual model; the callback runs in process.

```python
report = analyze_image(
    original_image_bytes,
    mode="compare",
    calibration=calibration,
    comparable_pose=True,
    mask_provider=host_instance_masks,
    provider_identity=verified_model_identity,
)
```

The callback receives an orientation-normalized RGB PIL image and context containing the exact raster dimensions, original hash, and mode. It returns a list of dictionaries. Each has a unique instance_id, a Boolean NumPy mask with the full working image height and width, and an optional family label. The SDK checks masks for shape, type, overlap, connectedness, clipping, and duplicate IDs. A detector that resized or padded its own input must transform its masks back to this exact raster before returning them.

The actual Station inference implementation was not available in the inspected vendored source, so the handoff does not invent a Station.inspect or segmentation signature. The callback is the verified boundary provided by this kit. Wire it to the actual local Vision model through its documented API in the sibling Vision Engine checkout. Keep the supplied model ID, version, and artifact SHA256 bound to the model actually loaded.

The included baseline uses connected foreground components, oriented geometry, mean color, fill and hole ratios, edge energy, and a normalized 8 by 8 grayscale crop. These features make the implementation inspectable and useful for controlled demonstrations. Small scratches, subtle texture defects, occlusions, reflection, viewpoint variation, and complex backgrounds require a better detector and defect-specific feature model. Metric geometry is rectified; the appearance patch is not perspective-rectified.

## Batch reference enrollment and inspection

Enroll reference examples only after independent review. The enrollment API requires explicit approved IDs, an approving operator, a family, and comparable pose/lighting/scale. It requires at least three usable selected examples, refuses duplicate track observations, and stores the selected features, approval, thresholds, optional dimensional limits, and a content digest.

Banks bind the algorithm version, feature schema, source implementation, provider identity, and detector settings. Changing the source, provider artifact, or foreground threshold invalidates the bank for the current pipeline. Re-enroll or explicitly migrate and validate the bank. The hash supports content integrity; it is not a signature, authentication mechanism, or evidence that the parts are actually good.

Reference inspection compares each item with approved exemplars and checks any width_m, height_m, or area_m2 limits. An estimated value inside a tolerance is labeled within-spec-estimate, while an outside value can produce outside-spec-estimate. Both remain unvalidated measurements. The pipeline never converts a distance score to a defect probability, automatic pass, or inventory disposition.

For a later learned model, a shared normal-feature memory bank is compatible with the batch workflow. PatchCore is one established approach: it stores normal patch features and uses nearest-neighbor feature distances for anomaly scoring and localization. It does not require a separate detector for each physical item. However, the current kit does not implement PatchCore, bundle its backbone weights, or claim its published benchmark performance. Train and validate any such extension on the user's real part families and capture conditions. [Anomalib PatchCore documentation](https://anomalib.readthedocs.io/en/stable/markdown/guides/reference/models/image/patchcore.html)

## Short video and tracking

The development decoder takes an immutable snapshot of the source clip, records its SHA256, samples at approximately two frames per second within the limits, and preserves selected decoded timestamps relative to the first frame. Frame indices are sample indices, not codec frame numbers. The report retains each normalized frame's pixel hash, dimensions, timestamp, observations, and optional calibration.

For the production in-process path, the host supplies decoded RGB frames to analyze_frames. Each frame must include image, timestamp_s, frame_index, and orientation_normalized set to true. Timestamps must increase. Supply a calibrations mapping keyed by exact frame index; a single photo homography is never implicitly reused for a moving camera. Frames without a calibration stay in pixels. The development UI does not expose metric video calibration.

Tracking links nearby, unambiguous observations. It retires ambiguous, crossed, missing, or stale associations and uses provisional IDs for new tracks. The track count is not a verified count of distinct physical items. The summary selects an actual representative observation and preserves every frame; it does not fabricate averaged dimensions. Repeated observations do not increase confidence or become independent specimens for training. The UI permits reference enrollment from stills only.

Video is useful for finding a clearer view and revealing additional visible sides, but this kit does not fuse views into a 3D object, reconstruct hidden geometry, or automatically register surfaces across viewpoints. Any later fusion needs its own camera-pose, scale, identity, occlusion, and uncertainty handling.

## Connect the existing inspection workflow

The inspected Diamond Desktop revision is 4065451ebe73ee2fc172cc3fba2191f5db579b2a. The Mobile revision is 08bce7923cfcc42587994ed6d2c9869ae405287f. Desktop's vendor manifest declares Vision revision cff400f77f2bff738c94d8804e848f67e3196490. These revisions and direct source links are recorded in STATION_INTEGRATION.md. Access to the private repositories is required to open them.

Current Desktop code consumes signed gg-inspection-result/1 records from Station and separately exposes an InspectionStore for durable jobs, attempts, results, and review. This kit targets that host store. It does not forge a signed Station record or replace the existing signing and verification path. The vendored subset did not expose the full Station inference module, so callable Station inference wiring still needs the sibling source checkout.

The shipped station_adapter.py verifies the authorized business/authority binding supplied by the host, job and profile digests, route and model identity, active attempt and revision, evidence hashes and lengths, original image type and dimensions, and explicit object-to-check bindings. It invokes the analysis callback in process, persists a content-addressed unsigned report attachment, rereads the active attempt, and submits the existing result shape. The store's transactional guard is the last defense against an attempt changing during analysis.

The host result contract prohibits floating-point values. Full metric values and feature scores remain in the unsigned attachment, while bounded result notes cite its digest and the selected object IDs. The adapter emits review or retake; findings are concern or unassessable. It does not emit a clear finding or automatic visual acceptance. A later authenticated operator action owns review and any subsequent workflow.

One existing inspection job has one subject. For six identified items in one scene, retain one scene report and create item-specific jobs as required. Each can reference the same original scene photo, but each binding selects its own object. A serial number or inventory identity must come from the operator or an independently verified host workflow, not a bounding-box position.

The existing evidence schema accepts original JPEG/PNG stills. Sampled video frames and crops are derived evidence and cannot be submitted as originals. Video comparison works in this kit, but durable Station video review needs a versioned derived-evidence extension containing the parent clip hash, timestamp, transform, and retention policy, or independently captured original stills. The current depth capture protocol also rejects photo-only captures without depth; do not route these reports through that protocol by fabricating depth.

The executable station_bridge_example.py freezes and hashes an executor manifest containing the pipeline, provider, bank, settings, calibrations, and check mappings. Build that evaluator before creating the job and pin its three-field model identity in the approved profile. Use the host's existing business_files layer for original evidence and report attachments. Permissions, pairing, capability checks, encryption, approval, and authentication remain host responsibilities.

## Mobile integration sequence

Keep the current Photo Measure app as the initial mobile measurement experience. Add Compare and Inspect views that share capture, evidence previews, item selection, review explanations, and report export. The Python SDK is directly usable in the Desktop/Vision process; it is not already installed in the iOS or Android shells.

Choose the mobile inference route explicitly. An on-device route needs a supported model runtime, native decoding, mask extraction, geometry and feature code ported or embedded through an approved mechanism, and conformance tests. A paired Desktop route needs an authorized photo-only request and evidence contract, cancellation and retry behavior, and clear offline status. This handoff does not add that transport or relax existing capabilities. MOBILE_INTEGRATION.md describes the boundaries and sample code.

Preserve the original image before orientation changes or HEIC conversion when the evidence policy requires it. Show the normalized working raster used by measurement. Run bounded inference away from the UI thread, handle app backgrounding and permission changes, and cancel stale work when the user changes item, image, profile, or model. Bind result display to the same capture session and item selection that launched it.

## Validation and release gates

Executable tests cover calibrated synthetic dimensions, perspective transforms, invalid calibration, masks and orientation, batch comparison, approved bank integrity, stale model/settings rejection, frame limits, tracking ambiguity, original evidence verification, wrong-item isolation, stale attempts, and result review. The host adapter was also exercised against the fetched actual InspectionStore source. The detailed counts and environment are in VALIDATION.md.

The UI has a local development server and an included Playwright workflow test. This workspace could not launch Chromium because browser socket creation was denied; browser interaction and layout checks are therefore a developer follow-up, not a claimed pass. Native iOS/Android compilation, camera integration, mobile frame rate and battery usage, physical measurement accuracy, and defect recall are not validated by the synthetic suite.

Before production, collect representative good items and defects by part family, capture them across intended phones and lighting conditions, and keep a held-out evaluation set. Evaluate missed defects, false alarms, abstentions, and measurements against traceable reference tools. Use repeated independent captures to estimate measurement uncertainty and establish a tolerance decision rule. Check the all-items-wrong case, legitimate mixed variants, overlapping parts, reflective surfaces, and model or camera updates.

The release decision should be based on those measured operating limits. A practical first release can expose local measurement and review candidates while retaining the existing operator decision. Automated pass/fail or inventory actions need their own validated criteria, authorization, and rollback behavior.

## Sources and implementation references

Repository evidence and exact call contracts are linked in STATION_INTEGRATION.md. The following primary documentation supports the implementation choices and extension paths; none supplies a field-accuracy claim for this app.

- [Pillow orientation normalization](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose)
- [SciPy connected component labeling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)
- [FFmpeg decoding and filtering](https://ffmpeg.org/ffmpeg.html)
- [Anomalib PatchCore model](https://anomalib.readthedocs.io/en/stable/markdown/guides/reference/models/image/patchcore.html)
- [ExecuTorch Apple runtime](https://docs.pytorch.org/executorch/stable/apple-runtime.html)
