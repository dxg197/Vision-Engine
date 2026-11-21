> This document describes the preserved two dimensional integration. For the new 0.2.0 spatial scan, read [SPATIAL_HANDOFF.md](SPATIAL_HANDOFF.md), [SPATIAL_MOBILE.md](SPATIAL_MOBILE.md), and [SPATIAL_VALIDATION.md](SPATIAL_VALIDATION.md).

# Validation record

Validated 20 November 2026 for integration kit 0.1.0. These checks establish software behavior on synthetic inputs and host contracts. They do not establish physical measurement accuracy or production defect recall.

## Executable checks

**90 tests passed with no skips** when both optional source-conformance inputs were supplied. The test environment used Python 3.12.14, NumPy 2.3.5, Pillow 13.0.0, SciPy 1.17.0, Node 24.22.3, and installed FFmpeg/ffprobe. Dependency ranges in requirements.txt describe supported installation targets; other combinations have not all been tested.

| Area | Tests | Result |
|---|---:|---|
| Peer comparison | 9 | Passed |
| Geometry and image ingestion | 12 | Passed |
| Earlier consumer record conversion | 9 | Passed, including actual prior JavaScript validator and JSON Schema |
| End-to-end pipeline and provenance | 11 | Passed |
| Approved reference banks | 7 | Passed |
| Real local HTTP handlers | 7 | Passed |
| Station adapter and host mapping | 27 | Passed, including 3 against the fetched real InspectionStore |
| Provisional tracking | 4 | Passed |
| Actual short-video decoding | 4 | Passed |

The optional source-conformance tests use the authorized Desktop InspectionStore source at revision `4065451ebe73ee2fc172cc3fba2191f5db579b2a` and the companion Photo Measure JavaScript validator. The fetched Desktop implementation is not bundled. A normal run without that source skips the three actual-host tests. The prior-validator test can be enabled with `PHOTO_MEASURE_RECORD_VALIDATOR`; JSON Schema checks require the optional jsonschema package. Tests report unavailable optional checks as skipped.

```sh
python3 -m unittest discover -s tests -v
```

For a full authorized conformance run:

```sh
DIAMOND_INSPECTION_SOURCE=/absolute/path/inspection.py \
PHOTO_MEASURE_RECORD_VALIDATOR=/absolute/path/measurement-record.cjs \
  python3 -m unittest discover -s tests -v
```

## Synthetic evidence

- Five 100 × 60 mm rectangles plus one 80 × 60 mm rectangle: five peer-consistent, one different.
- Six matching rectangles: all peer-consistent, with no automatic approval.
- Three of each shape: all ambiguous.
- Explicitly approved bank plus the supplied dimensional limits: five reference-consistent, one outside-spec-estimate.
- Three-second actual MP4: six sampled frames, six provisional tracks, six observations per track; no independent-confidence multiplication.
- Four homography vectors agree with the original Photo Measure 0.2.0 JavaScript implementation.
- Invalid/nonconvex calibration, wrong raster size, mask overlap, disconnected masks, clipped objects, duplicate IDs, bad timestamps, and stale reference provenance are rejected or abstained as appropriate.

HTTP tests exercised the actual server and pipeline for normalized previews, all three modes, bank enrollment, short video, and error paths. Host/Origin, content type, request length, and malformed payload checks passed. Node syntax checks passed for UI and optional browser-test JavaScript.

The Station adapter tests verify original bytes, dimensions, MIME, hashes, model and executor bindings, item/check isolation, stale work, attachment failures, report integrity, and human review. Actual InspectionStore tests verify persistence/reopen, retry invalidation, and rejection of automatic acceptance for this prototype's review-only result.

## Browser and native limitations

The browser workflow test is included as `scripts/test_ui.cjs`, but it could not execute in this workspace. Playwright's bundled browser was absent. Installed Chromium exited before opening a page because `socket()` was denied in `process_singleton_posix.cc`. No browser screenshots, desktop/mobile layout passes, or browser interaction passes are claimed.

Run that test on a development machine with Node, Playwright, and a permitted Chromium installation. It covers still upload, compare, measure, bank approval, inspect, JSON export, video slider, mobile viewport, JavaScript errors, and horizontal overflow. Set `PHOTO_MEASURE_CHROMIUM` only to the actual installed executable if needed.

The new kit has not been compiled into iOS or Android, tested on a physical phone, or merged into either Diamond repository. No real defect dataset, traceable physical calibration study, battery/performance study, or automated acceptance threshold validation was performed. The six-page Word handoff was rendered and every page visually inspected.

## Packaging checks

The final archive includes a SHA256 manifest for all packaged files, both application source folders, the developer Word handoff, examples, and instructions. Generated caches and the fetched private host source are excluded. The integration smoke workflow is rerun from a clean extraction before delivery. Example reports and banks are regenerated after the final source hash changes.
