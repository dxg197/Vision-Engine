> This document describes the preserved two dimensional integration. For the new 0.2.0 spatial scan, read [SPATIAL_HANDOFF.md](SPATIAL_HANDOFF.md), [SPATIAL_MOBILE.md](SPATIAL_MOBILE.md), and [SPATIAL_VALIDATION.md](SPATIAL_VALIDATION.md).

# Integration kit internal contract

Version 0.1.0. All pixel coordinates refer to the EXIF normalized working raster. Pixel cells have corners at integer coordinates; centers are x + 0.5, y + 0.5. Metric results require an explicit coplanar reference calibration. Values in reports are estimates and require human review.

## Observation

An observation is a JSON serializable dictionary with `instance_id`, `family` (default `default`), `bbox_px` ([x, y, width, height]), `centroid_px` ([x, y]), `metrics` (`width_px`, `height_px`, `area_px2`; optional `width_m`, `height_m`, `area_m2`), `features` (`aspect_ratio`, `fill_ratio`, `mean_rgb` in 0 to 1, `gray_grid` as 64 grayscale values in 0 to 1, `hole_ratio`, `edge_energy`), `quality` (`usable`, `reasons`), and `source` (`foreground-baseline` or `vision-mask`). Width means the longer side of the oriented bounding rectangle; height means its shorter side. Appearance comparison assumes consistent orientation and viewpoint.

## Image and geometry API

`load_image(data: bytes, max_edge=1600) -> (PIL.Image.Image, metadata)` reads an original still, normalizes EXIF orientation, and bounds the working size. Metadata includes original byte SHA256 and working image dimensions. `extract_observations(image, *, calibration=None, masks=None, options=None) -> dict` returns `objects`, `warnings`, and `quality`. Masks are full working raster bool arrays in dictionaries with `instance_id`, `mask`, and optional `family`. Caller provided masks have no inferred physical scale. Options include `family`, `background_threshold` (0 to 255 RGB distance), `min_area_px`, and `max_objects`. A calibration dictionary has `corners_px` in TL TR BR BL order, `width_m`, `height_m`, `image_width`, `image_height`, and `coplanar_asserted: true`. Reject shape mismatches and invalid calibration.

`decode_video(path, *, sample_fps=2, max_duration_s=15, max_frames=30, max_edge=1280) -> dict` returns `metadata` and a list of `frames`, each with `image` (PIL), `timestamp_s`, `frame_index`. This FFmpeg development helper is separate from the production decoded-frame API. Reject overlong videos and bound decoded pixels.

## Comparison API

`compare_objects(objects, *, comparable_pose=False, minimum_group=3, thresholds=None) -> dict` returns `by_id` (instance id to assessment), `summary`, `warnings`. Status values: `peer-consistent`, `different`, `ambiguous`, `unassessed`. Group by family. Require an explicit comparable pose and scale assertion. A dominant group requires at least three mutually comparable peers and strict majority; balanced groups abstain. No peer status means defective or approved.

`enroll_reference_bank(objects, *, approved_ids, approved_by, family='default', comparable_pose=False, limits=None) -> dict` produces an explicitly approved, versioned, content-hashed bank of known-good reference features. `inspect_objects(objects, bank, *, comparable_pose=False) -> dict` returns `by_id`, `summary`, `warnings`. Status values: `reference-consistent`, `suspected-difference`, `outside-spec-estimate`, `unassessed`. Numeric dimensions with no empirical uncertainty remain estimates. Do not convert these statuses to automatic pass or fail.

## Pipeline report

Top-level JSON: `schema_version: 'photo-measure-vision/1'`, `kit_version: '0.1.0'`, `analysis_id`, `created_at`, `mode` (`measure`, `compare`, `inspect`), `media` (`kind`, `sha256`, dimensions etc), `model` (`model_id`, `version`, `sha256`), `review_required: true`, `validation_status: 'unvalidated'` (or `synthetic` for explicitly synthetic examples), `objects` (observations augmented with `assessment`), `summary`, `quality`, `warnings`, `assumptions`. Optional video `frames` and `tracks` preserve each observation's exact frame and calibration. Scores are feature distances, not defect probabilities. Reports are unsigned attachments, never signed Station result envelopes.

## Station adapter boundary

Use the actual InspectionStore with an in-process callback and host-selected explicit object-to-check bindings. The callback can return full reports as opaque attachments alongside concern/unassessable findings and evidence quality. Request tokens bind active attempt, job, model, profile, evidence, and item. All automatic outcomes stay review or retake. Do not infer a callable signature for the unavailable Station inference implementation. Existing original-image evidence slots cannot receive sampled video frames or crops. One subject per job: batch scene results are mapped explicitly to separate item jobs.
