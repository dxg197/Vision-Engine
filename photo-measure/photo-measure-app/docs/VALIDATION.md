# Validation record

**Handoff reviewed: 20 November 2026 (America/Chicago).** Example timestamps are fixed UTC fixture values where noted.

## Completed software checks

| Check | Result | What it establishes |
|---|---|---|
| JavaScript syntax checks | Passed | Main UI, planar UI, and service-worker scripts parse in the test runtime. |
| Shared geometry | **19 check groups passed** | Controlled numerical cases and rejection behavior for camera projection, height/angle range, 3D distance, box geometry, room polygons, capture metadata, homography, and browser/CommonJS exports. |
| Integration contract and bridge | **15 tests passed** | All measurement modes produce accepted records; finite quantities, raster/frame/session constraints, uncertainty behavior, synthetic provenance, scope checks, and detector-score separation are enforced. The actual CLI and Python-to-Node call execute. |
| Package checks | Passed | Local HTML asset references resolve and both native copies match the shared `web/` assets exactly. The checker also scans web JavaScript for specific credential-shaped strings; it is not a general security audit. |
| JSON Schema | Passed | The single-record schema is valid JSON Schema Draft 2020-12 and the generated synthetic example passes with format checking. The runtime semantic validator adds cross-field checks. |

The fixed Vision example measures a **0.05 m** segment from a synthetic 0.1 × 0.05 m reference. Box tests check width, depth, and height individually as well as volume, so a swapped axis cannot be hidden by an unchanged volume.

Run the reproducible check command from the package root:

```sh
python3 scripts/sync_native_assets.py
node scripts/test.mjs
```

Requirements: Node.js 18+ and Python 3.10+ for the bridge test. Windows can use `py -3` for the sync command. The integration test uses `py -3` on Windows and `python3` elsewhere; `PHOTO_MEASURE_PYTHON` can select a Python executable explicitly. No npm dependency installation is required.

## Observed browser QA

The browser workflow was exercised in **desktop Chrome**, using synthetic examples and manually entered test inputs across all four measurement modes. These observations supplement the automated checks; they are not smartphone UI, native AR, device, or physical-accuracy certification. Photo-file selection and capture-import UI flows were not exercised.

| Workflow | Observed result |
|---|---|
| Object size | Created a planar polygon area through coordinate inputs. Downloaded an annotated **1000 × 788 px PNG**; the file was valid and readable on visual inspection. |
| Known-target distance | The **2.5 m** example changed to **5 m** when the known edge length was doubled, and remained labeled **Example**. |
| Height/angle distance | A **1.5 m** camera height and **15°** depression produced approximately **5.6 m** ground distance. A horizon input was refused and the previous result was cleared. |
| Box | The **0.6 × 0.4 × 0.3 m** example produced **0.072 m³** volume. |
| Room | The example produced **18 m²** floor area and **18 m** perimeter. Entering **2.5 m** height produced **45 m³** volume. |
| Saved records and units | Saved **7 records**, confirmed they persisted after reload, and verified the **Feet** display-unit selection worked. |
| Actual browser export | Downloaded the batch JSON and checked all **7 records** with `validateRecord`; all passed. The downloaded evidence is retained in [browser-example-export.json](qa/browser-example-export.json). |

## What these results do not establish

These checks use mathematical fixtures and software-generated captures. They do not measure a real camera's intrinsics, lens distortion, endpoint selection error, plane detection, AR drift, scale bias, or physical accuracy. A `tracking: normal` label and a valid JSON record are not accuracy certifications. No universal centimeter tolerance or confidence percentage has been established.

The native projects are **source deliverables that have not been compiled or run on physical iOS/Android devices in this delivery environment**. No signed IPA/APK, provisioning setup, App Store/Play submission, production Diamond integration, or live Vision Engine deployment was verified. UI source and native bridge implementation are not substitutes for device testing.

The package implements detected-plane AR point capture. **Depth fusion, depth-image sampling, dense reconstruction, automatic room scanning, automatic object/edge detection, and curved-surface measurement are not implemented.** A photo measurement assumes a correctly sized reference on the same plane; camera range assumes matching intrinsics and a known frontoparallel edge. Ground distance assumes a level plane and correct camera height/viewing-ray angle.

## Evidence retained in records

Results retain their method, source, assumptions, warnings, and validation status. Available pixel points use the exact normalized measurement raster; native points use meters, right-handed Y-up coordinates, and one capture session. The photo-plane screen may resize the working raster, so its pixel dimensions need not match the original photograph. Original photos are not automatically included in saved numeric records.

Deterministic height/angle bounds propagate only the supplied input bounds. They do not automatically include ground slope, sensor misalignment, or other unknown errors. A statistical coverage value requires empirical validation. Detector confidence remains separate from dimension validity. The inspection helper always retains operator review and never returns an automated part disposition.

## Required next validation

1. **Build the native projects.** Follow the pinned platform instructions, resolve compile/lint problems, and confirm synchronized web assets in the resulting applications.
2. **Exercise actual device flows.** Test supported/unsupported AR devices, camera permission denial/restoration, ARCore installation, interruptions, rotation, file selection, cancellation, and exports. Android photo picking and live AR capture are distinct paths.
3. **Compare against physical references.** Use independently measured lengths, planes, boxes, and room dimensions across intended devices, distances, angles, lighting, textures, and operators. Record both successful measurements and refusals/failures.
4. **Define an operating envelope.** Report absolute and relative errors by method and condition. Establish calibration validity, repeatability, outlier handling, and uncertainty before advertising numerical accuracy or using defect thresholds.
5. **Validate integration trust.** Confirm real host business/workspace permissions, record retention, calibration registry, signatures where required, and review/disposition policy in the actual Diamond/Vision repositories.

The detailed native device checklist is in [native/README.md](../native/README.md); repository-specific boundaries are in [integration.md](integration.md).
