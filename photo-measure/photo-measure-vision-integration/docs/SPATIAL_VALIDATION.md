# Spatial measurement validation record

## Verification performed for version 0.2.0

The full Python run discovered 167 tests: 162 passed and five optional host/companion conformance checks were initially skipped because their source paths were not set. Those exact five checks were then run with the real InspectionStore snapshot and the included companion measurement validator and schema; all five passed. **All 167 tests have passed.** The full run took 65.8 seconds in this environment; the supplemental five checks took 0.3 seconds. Logs are included in docs/verification.

The original JavaScript application also passed its 19 core numerical checks, 15 integration checks, syntax checks, and asset-reference/native asset-parity checks. Its native web assets were synchronized after the new 3D scan mode and cache update.

The actual HTTP integration exercises an encoded MP4, camera/reference validation, scene assertions, reconstruction, exactly three plain-background objects, evidence hashes, source frame previews, and error responses. The public SDK integration also exercises NumPy RGB input, per-frame calibration, Vision instance masks, native metric pose input, dense stereo, and PLY export.

A wheel was built successfully and inspected for all seven spatial runtime modules, the three spatial UI files, and the required demo assets. The public scan result validates against schemas/spatial_report.schema.json. The Word handoff was rendered and all six pages were inspected.

## Recorded generated-scene result

The packaged report in examples/spatial/results/scan.json was produced by scripts/run_spatial_demo.py with the final source identity. It processed eight rendered views of three surfaces and one reference marker.

| Result | Observed value |
| --- | ---: |
| Registered views | 8 |
| Sparse reconstructed points | 1500 |
| Additional stereo surface samples | 10000 |
| Associated objects | 3 |
| Processing time on this execution host | 33.944 seconds |
| Recovered camera translation baseline | 0.338400 m |
| Synthetic true camera translation baseline | 0.360000 m |
| Median point reprojection error | 0.517564 pixels |

The baseline discrepancy is approximately 6.0 percent. This example demonstrates working image-based metric reconstruction and also shows that low pixel residuals are not a guarantee of accurate physical scale or camera motion. Do not advertise these values as phone accuracy, defect-detection accuracy, or mobile performance. Other synthetic unit tests use exact calibration/poses to isolate individual geometry operations.

## Important negative cases

The numerical tests cover positive depth, camera coordinate conventions, nonzero world origins, non-square focal lengths, several distortion models, noisy observations, outlier consensus, stationary cameras, pure rotation, insufficient parallax, reversed stereo camera order, negative and vertical disparities, textureless stereo, incorrect camera calibration, duplicate markers, and tracking/world resets.

Independent review found a low-resolution pure-pan sequence whose marker-pose jitter created a false 33 mm translation estimate. An image-only calibrated-ray rotation explanation check was added. The exact regression now returns retake with zero released points and no measurement eligibility. Its test is included. This protects the demonstrated failure case; it does not establish universal moving-scene or bad-capture detection.

Object-association tests cover changing frame-local IDs, shared tracks, family mismatch, ambiguous splits, overlapping masks, missing views, and invalid raster alignment. Comparison tests keep tied groups unassessed and require explicit comparable orientation and coverage. Review attachment tests reject contradictory model, media, calibration, poses, and duplicate-frame bindings. The attachments remain unsigned derived evidence.

## Checks still required

**Browser interaction and visual QA:** Chromium launch is blocked in this execution environment, so the new interactive UI was not run in a browser here. JavaScript syntax and HTTP behavior were checked, and stale-input handling was reviewed. Run scripts/test_spatial_ui.py with the local server and Playwright on a supported machine. Review the 390-pixel mobile layout, camera-profile errors, source frame selection, point picking, exports, and cancellation during processing.

**Native builds and phones:** Xcode/iOS and Android builds were not performed here. Compile the provided projects and test start/finish, saved-crop overlay alignment, frame orientation, autofocus/lens changes, permissions, interruption, tracking loss, relocalization, backgrounding, export, and storage failures. Verify that a native tracking/world reset cannot mix independent coordinates within a scan.

**Physical measurement:** Use independently measured targets at several distances, viewing angles, depths, and lighting conditions. Verify printed marker dimensions and residual lens distortion. Include repeated trials and held-out devices. Report median and 95th-percentile absolute and relative error, repeatability, retake rate, and false acceptance of invalid scans. Define product tolerances before any inspection disposition relies on measurements.

**Defect evaluation:** Collect representative approved and defective parts for every intended recipe. Measure missed defects and false alarms separately by defect type, severity, pose, and lighting. A peer-majority flag does not establish a known-good reference. Repeated frames of one item cannot be counted as independent training/reference items.

**Host integration:** The actual Vision model weights/callable, mobile-to-Desktop capture import, Station attachment operation, and on-phone reconstruction runtime are not integrated into production Diamond by this package. Preserve existing authority, business, job/attempt, original-evidence, and review semantics when implementing those operations.

## Reproduce checks

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python scripts/run_spatial_demo.py
```

Set PHOTO_MEASURE_RECORD_VALIDATOR to the included companion integrations/measurement-record.cjs and DIAMOND_INSPECTION_SOURCE to the authorized host InspectionStore source to enable the five optional conformance checks. The private host implementation is not redistributed in this archive. Run npm test in the companion photo-measure-app for its checks.
