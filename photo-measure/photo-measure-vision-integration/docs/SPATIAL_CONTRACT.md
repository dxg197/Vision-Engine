# Spatial capture and report contracts

## Capture

Use `schemas/spatial_capture.schema.json` and the stricter `spatial_capture.load_capture` validator. Input is one local capture directory with `manifest.json` and its exact JPEG or PNG frame filenames. Three to thirty frames may span no more than fifteen seconds. All frames belong to one uninterrupted native world. The frame SDK additionally accepts two to thirty bounded host-decoded RGB arrays or PIL images without files, over a maximum fifteen second span; its working raster limits are 1600 pixels per side and 50 megapixels across the sequence.

Camera coordinates are OpenCV x right, y down, z forward. A 4 by 4 `world_from_camera` matrix maps a camera column vector into the world. Its rotation must be orthonormal with determinant +1, and its last row must be `[0, 0, 0, 1]`. Translation units are metres. ARKit/ARCore camera axes are converted before export; display transforms never replace physical camera transforms.

Intrinsics `fx, fy, cx, cy, width, height, distortion` belong to the exact analyzed raster. Brown/rational distortion can be empty or have 4, 5, or 8 values. Fisheye images need an explicit conversion and new calibration before this API. A camera profile does not authorize arbitrary video resizes or stabilization. For an integer crop, subtract crop origin from principal point; for resizing, transform intrinsics using the same pixel mapping.

The supplied native recorders currently emit platform pinhole intrinsics and an empty distortion list. This is an explicit residual-distortion assumption, not a measured zero-distortion result. Native imports still require the host to accept the capture provenance through `accept_host_asserted_poses=True`, including when the analysis later selects the marker-based path.

Native hashes bind encoded image bytes, and working raster hashes bind the decoded RGB raster. They do not authenticate a user's manifest or prove physical calibration. Production hosts must retain capture identity and obtain native data through their authorized capture path.

## Reconstruction report

`schema_version` is `diamond-spatial/1`. `status` is `reconstructed` or `retake`. `quality.measurement_eligible` must be true before displaying measurements or applying an inspection recipe. A retake report may contain diagnostic camera positions and points; those are not released measurements.

`pose_source` is `reference` or `native`. Reference mode establishes a world with marker x right, y up, z out of its printed face. Native mode retains the host world. `scale_source` distinguishes a verified marker edge from native metric pose estimates. Reference world IDs bind the capture and calibration sequence, not just a marker dictionary and ID. Do not combine unrelated reports or world IDs by reusing point indices.

`analyze_spatial_capture` selects reference mode when its options contain a non-null reference, using the native capture's intrinsics and solving marker-based camera poses. With no reference it selects native mode. Calling `reconstruct_frames` directly with native mode and a non-null reference is an error; the reference is never silently ignored or treated as a completed native-scale verification.

Each `frames[]` entry has its exact frame ID, timestamp, dimensions, intrinsics, working raster hash, pose status, and `world_from_camera` or null. Each sparse `points[]` entry has a point ID, metric world coordinates, per-view observed pixels, reprojection residual, and parallax. Reprojection residual is in pixels and is not a physical uncertainty interval.

`dense.points[]` contains partial visible surface samples from one stereo pair. Its points retain camera/frame correspondence. A dense point cloud does not imply a complete mesh or enclosed volume. `objects[]` associates instance masks through shared sparse tracks; it retains family, per-view IDs, point IDs, observed extents, and distance to observed centroid at particular frames. The centroid of visible samples is not the unknown center of a whole object.

`measurements[]` contains named distances between specific reconstructed points. A limit result means the estimate is inside or outside the requested range for that named distance. It is not a global product pass/fail. `review_required` remains true and `uncertainty_m` remains null until physical uncertainty has been calibrated.

## Evidence and provenance

The `evidence.sha256` hashes canonical JSON for the evidence block with its own hash omitted. It binds original media metadata, per-frame working and available original image hashes, exact calibration and solved poses, reference specification, model/source/runtime identity, analysis configuration, and actual instance mask hashes when masks are used. Packed mask hashes use row-major numpy `packbits(..., bitorder='big')` plus explicit width and height. Preserve the whole evidence block.

The evidence hash is an input binding, not a digital signature. The interactive viewer may append a human point selection to measurements after reconstruction; an exported complete-report hash in the review attachment binds those output selections. A production host must verify the attachment's full report hash against the exact retained report, its immutable job/attempt binding, current authority, and expected model identity. It must not accept the sidecar as a signed Station result.

The public Vision callback receives a copied RGB image and context. Return up to sixty nonoverlapping full-raster boolean masks per frame. Across the scan, instance masks have a 150-megapixel aggregate budget. Detection can process several objects in one frame. Group agreement does not imply the objects are defect-free.

## Failure and quality behavior

Malformed calibration, inconsistent input units, invalid poses, oversized data, mismatched raster orientation, and missing original files are errors. A valid capture with insufficient reference detection, translation, image evidence, or triangulated points yields `retake`. Weak or ambiguous tracks and object associations are excluded. A rotation-only explanation test protects against some false apparent translation from marker pose noise. Moving-scene rejection is not guaranteed: the stationary scene assertion and physical validation remain necessary.

The built-in reconstruction, plain-background detector, and localhost development interface process images locally. An integrating host controls the behavior of any supplied model callable and its transport. Production transport and retention belong to Diamond's existing authorized host layer and the new capture import operation.
