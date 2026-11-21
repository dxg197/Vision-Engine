# Diamond and Vision Engine integration

This is a development integration kit. It adds an in-process Python analysis and review adapter; it does not change Diamond's repositories, create a production link operation, or issue a signed Station result. The code can analyze a scene containing multiple items. An observation that one item differs from its peers remains a review finding until an applicable reference or acceptance criterion establishes what is wrong.

## Verified source boundary

The following private-repository snapshots were inspected while building this handoff. Opening the links requires access to the repositories.

| Component | Revision | Relevant source |
|---|---|---|
| Diamond Desktop | `4065451ebe73ee2fc172cc3fba2191f5db579b2a` | [`gg_llm/business/inspection.py`](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/business/inspection.py), [`gg_llm/core/inspection_results.py`](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/core/inspection_results.py) |
| Diamond Mobile | `08bce7923cfcc42587994ed6d2c9869ae405287f` | [`core/antfarm-ffi/src/capture.rs`](https://github.com/dxg197/GG-AntFarm-Mobile/blob/08bce7923cfcc42587994ed6d2c9869ae405287f/core/antfarm-ffi/src/capture.rs), [`apps/ios/Diamond/UI/CaptureSection.swift`](https://github.com/dxg197/GG-AntFarm-Mobile/blob/08bce7923cfcc42587994ed6d2c9869ae405287f/apps/ios/Diamond/UI/CaptureSection.swift) |
| Vendored Vision Engine | Manifest declares `cff400f77f2bff738c94d8804e848f67e3196490` | [`gg_llm/vendor/vision_engine/VENDORED.json`](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/vendor/vision_engine/VENDORED.json) |

The Vision revision is the revision declared by Desktop's manifest. A separate Vision Engine source checkout was not available to this handoff. The vendor manifest includes `evidence.py` and the spatial modules; it does **not** include `station.py`, its 2D models, or the Station HTTP server. Desktop's [vendor script](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/packaging/vendor_vision_engine.py) requires changes in the sibling Vision Engine repository followed by re-vendoring from a pinned commit. Do not edit the copied vendor files as the source of truth.

### Three existing paths must remain distinct

1. **Station's signed 2D observations.** Current `core/inspection_results.py` reads `results.jsonl` and `station.json`, verifies `gg-inspection-result/1`, pinned identity, signature, sequence and hash chain, and records operator reviews. Its own source says the Station now writes `inspect_2d` and `review` records. The older [17 November Station audit](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/docs/business/INSPECTION_STATION_AUDIT.md) describes an earlier unsigned state and must not be treated as a complete description of current signed-result support. This kit does not generate either signed contract.
2. **Host inspection orchestration.** `gg_llm/business/inspection.py` contains immutable jobs, attempts, validated results and human reviews. Its public Python methods are host-only library calls, not authenticated endpoints. The [package documentation](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/business/__init__.py) says the legacy Station adapter does not feed this store. This kit targets that callable contract with a conservative review adapter.
3. **Metric spatial capture.** Current Mobile capture sends JPEGs, intrinsics, poses, depth and confidence through the paired link; Desktop builds clouds and calls Vision Engine `compare_reference`. The existing [capture contract](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/docs/INSPECTION_CAPTURE.md) rejects a capture without depth at `capture_begin` using `needs_depth`. Ordinary photo measurements must have their own integration path. Bounding boxes, picked points and reference-card measurements are not dense depth clouds.

## Mapping a scene to inspection work

One scene can contain several objects. The analysis report retains a scene identity, image hash and stable object IDs. Peer comparison can use those objects together; the user does not have to train a separate detector for each item. For meaningful peer comparison, the operator must group objects expected to share the same appearance and geometry. A batch containing different legitimate product variants is not a set of interchangeable good examples.

The existing host job has exactly one `subject`: `item_id`, optional `lot_id` and `shipment_id`, `location_id`, and `product_family`. For a scene containing six identified parts, keep the full scene report and create one job per operator-identified part when item-specific review is required. Each job may cite the same retained original scene image; each job's explicit check binding must identify its own object. Do not infer a serial number or lot from image position. Do not assign a finding about one object to every item in the scene. The current store's single-subject and per-image constraints are defined in [`inspection.py`](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/business/inspection.py).

Peer comparison asks which items look different within this group. Golden-reference inspection asks how each item compares with approved examples. Dimensional inspection asks whether a calibrated measurement and its uncertainty satisfy a specified tolerance. These questions use different evidence; the user interface should preserve those meanings in its labels and review notes.

## Exact host contract

An `InspectionStore` is constructed with `InspectionBinding(business_id, authority_id)`. That binding comes from the authorized host. `authority_id` is part of the existing store contract; it is not a replacement name for a workspace ID. Every write still requires the host to check current operator/device permissions, approved profile/model artifacts and the chosen executor. A reviewer ID supplies attribution, not authentication.

The callable sequence is:

```python
store.create_job(job_id, profile=profile, subject=subject, evidence=evidence,
                 route=route, captured_at=captured_at)
store.start_attempt(job_id, attempt_id, expected_revision=0)
state = store.get(job_id)
# The adapter verifies evidence and computes a result for this exact attempt.
store.record_result(job_id, attempt_id, result)
# A later explicit operator action calls store.review(...).
```

Each profile has `schema_version`, `profile_id`, `version`, `product_family`, `required_views`, `checks`, `model`, and `allowed_routes`. A check is exactly `{check_id, description}`. The model is exactly `{model_id, version, sha256}`. Routes are `{kind, executor_id}` with `kind` equal to `station` or `on_device`. The host must approve the profile and verify the artifact represented by `model.sha256`; matching two untrusted strings does not establish model identity.

The existing result shape is exactly:

```text
schema_version, job_digest, profile_digest, attempt_revision,
model, route, outcome, quality, findings, summary, completed_at
```

It allows **no floating-point JSON values**. `quality` contains exactly one `{evidence_id, status, reason}` per evidence image. A status is `usable`, `retake`, or `unsupported`. `findings` contains exactly one `{check_id, status, evidence_ids, note}` per profile check. A finding status is `clear`, `concern`, or `unassessable`. The existing outcomes are `meets_visual_criteria`, `review`, `retake`, and `hold_recommended`. Full measurement values, peer scores, regions and model diagnostics therefore belong in a separately retained report attachment; bounded result notes can cite its content digest.

The prototype adapter never emits `meets_visual_criteria` or `hold_recommended`. A candidate difference becomes a review concern; missing evidence, unsupported checks and absence of a validated defect criterion remain unassessable. A result that identifies no candidate is still not a certified pass. The host's explicit operator review remains necessary. `InspectionStore.review` records a decision without executing any hold, release, stock movement or accounting entry. These are properties of the inspected store, not new transport operations.

## Evidence, frames and stale work

The current host accepts 1–12 original JPEG/PNG images, at most 8 MiB each and 48 MiB total, with dimensions at most 16,384 per side and 40 million pixels per image. Evidence metadata has exactly `evidence_id`, `view`, `sha256`, `mime_type`, `width`, `height`, `byte_count`, `captured_at`, and `kind`. `kind` must be `original`. Required views must be complete; repeated original hashes within one job are refused. The store validates metadata, so the adapter or host must verify and safely decode the actual bytes before admission. The adapter's own image decoder may impose a smaller limit. [Source](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/business/inspection.py)

Retain the original encoded image bytes separately from the orientation-normalized raster used by the analyzer. The source hash identifies the original bytes. Raster dimensions, transforms, object boxes, calibration points and any crop coordinates must name their actual working raster. A crop or resized export is derived evidence, even when it is encoded as JPEG.

**Short video works in the analysis layer, but it does not fit the existing original-image evidence contract.** Preserve the source clip hash, decoded frame hash, frame timestamp, normalized raster dimensions and any track association in the analysis report. A sampled frame is not an original still. To use sampled video frames in the durable inspection store, add and validate a new evidence schema that records the parent clip and decoding transform, or capture independent original stills for the existing path. This kit does not relabel derived frames to bypass that boundary. Do not count repeated observations of one tracked object as several independent specimens.

An attempt is bound to immutable job and profile digests, the exact model, route, attempt ID and attempt revision. A new capture/profile requires a new job. A retry or reanalysis starts a new attempt. The adapter must re-read the current state before recording; the store's own transactional `record_result` check remains the final guard against a result racing with a newer attempt. A review uses the current revision and exact `result_digest`, so a human decision cannot silently migrate to a different analysis.

## Storage and deployment

### Use the shipped in-process adapter

`photo_measure_vision/station_adapter.py` exports `run_review_attempt`, `CheckBinding`, `InspectionRequest`, `EvidenceQuality`, `ReviewFinding`, and `ReviewAssessment`. It does not import Diamond, so its contract can be checked without bundling private source. `examples/station_bridge_example.py` is actual host glue for the shipped `analyze_image` callable. Its `run_for_existing_attempt` imports Diamond's real `business_files` module only when run inside that host.

Build and approve the executor before creating the immutable job:

```python
from examples.station_bridge_example import build_evaluator, run_for_existing_attempt
from photo_measure_vision.station_adapter import CheckBinding

bundle = build_evaluator(
    mode="compare",
    check_kinds={"appearance": "peer_difference"},
    comparable_pose=True,  # Recorded operator assertion about this setup.
    options={"family": "bracket-a"},
)

# In the NEW host-approved profile, set model to bundle.model. It is exactly
# {model_id, version, sha256}, as InspectionStore requires. Do not change an
# existing job's profile: create a new job for changed inputs or criteria.
# Before this point the host has checked operator/device grants, approved the
# profile and artifacts, verified original capture metadata, and selected item.
store.create_job(job_id, profile=approved_profile, subject=identified_item,
                 evidence=original_evidence, route=authorized_executor,
                 captured_at=capture_time)
store.start_attempt(job_id, attempt_id, expected_revision=0)

receipt = run_for_existing_attempt(
    store, job_id, attempt_id,
    trusted_binding=authorized_business_and_authority,
    executor=authorized_executor,
    bundle=bundle,
    check_bindings=(CheckBinding("appearance", ("scene-original",), (selected_object_id,)),),
    evidence_paths=host_original_paths,   # evidence_id -> authorized local path
    attachment_dir=host_business_report_directory,
)
```

The named host variables in this snippet are application-owned selections, not new repository APIs. `scene-original` must be the actual evidence ID in the job. A `CheckBinding` names exactly which object in that evidence belongs to this job's item. For several items in a scene, repeat the job flow with the appropriate subject and object selection; keep the shared scene report. The example deliberately does not use free-text profile descriptions to decide what an implemented check means.

`build_evaluator` hashes an executor manifest containing the actual baseline source identity, adapter/mapping source hashes, external provider identity if supplied, full reference-bank content hash, analysis mode, options, explicit check mapping and per-evidence calibration policy. Consequently, changing a bank, provider, options or calibration changes the host model identity. The full manifest bytes are retained under that hash. A bare pipeline source hash alone would not bind those changing inputs. The host still verifies that the declared external provider artifact is the one actually loaded; a copied `sha256` string is not that verification.

For reference inspection, use `mode="inspect"`, an approved `bank`, and `check_kinds={"appearance": "reference_difference"}`. For dimensional estimates use `mode="measure"`, a calibration for each exact evidence image, and `dimension_estimate`. That mapping keeps conformity unassessable because this prototype has no validated uncertainty/acceptance rule. Label reading, barcode recognition, hidden-surface condition and other unimplemented checks also remain unassessable.

The generic callback receives immutable original bytes plus a request token bound to the job, subject, model, route, profile, attempt and explicit targets. It must echo that token. The bridge checks the original bytes' hash, length, MIME, dimensions and decoding; the example additionally checks each analysis report's original-image hash and pipeline identity. It records every required evidence-quality entry and profile check. Floating-point reports are retained in the attachment; only bounded string notes and the actual no-float result shape enter `InspectionStore`.

`run_review_attempt` checks that the attempt is still current before and after atomic attachment storage. `InspectionStore.record_result` performs the final transactional check. A racing retry can leave a content-addressed attachment that no result references; retain or garbage-collect it by host policy, and never attach it to the newer attempt. An attachment-storage failure prevents result recording. Human review is a separate call using fresh state:

```python
current = store.get(job_id)
store.review(job_id, review_id,
             expected_revision=current["revision"],
             result_digest=current["result_digest"],
             decision="request_manual_review",  # The operator's explicit choice.
             reviewer_id=authenticated_operator_id,
             reason=operator_reason)
```

For this review-only adapter, `accept_checked_criteria` is not available: the existing store permits that decision only for `meets_visual_criteria`, which this prototype never emits. A human can record a supported review/request, and any actual business action remains in Diamond's existing confirmed workflow.

The host owns scheduling, cancellation and failure recording. If inference raises, reload the state and call `record_failure(job_id, attempt_id, code)` only when that original attempt is still current and waiting. The existing bounded codes include `executor_failed`, `invalid_result`, `timeout`, `cancelled` and `unsupported_profile`; do not store a raw exception as a result. A retry calls `start_attempt` with the fresh revision. The pipeline's still decoder currently caps original images at 24 megapixels, which is narrower than the store's 40-megapixel metadata limit; check that supported capture size before creating work.

### Preserve the earlier Photo Measure record format

`examples/measurement_records.py` supplies `measurement_record(report, instance_id, context=...)` and `measurement_attachment(...)`. Both map one explicitly selected calibrated object; `measurement_attachment` also returns the provenance that does not fit the earlier strict schema.

```python
from examples.measurement_records import measurement_attachment

attachment = measurement_attachment(
    report, selected_object_id,
    context={"businessId": authorized_business_id,
             "workspaceId": authorized_workspace_id,
             "itemId": identified_item_id},
)
consumer_record = attachment["record"]  # Exact schemaVersion "1.0".
```

The record uses `mode: size`, `source: vision`, SI units, and the actual `widthM`, `heightM`, and `areaM2` estimates. Width is the longer oriented rectangle side; height is the shorter in-plane side. Area is the projected silhouette area. It does not invent depth, volume, camera distance, native capture points or an uncertainty interval. Unvalidated and synthetic status are preserved; calibration remains `verified: false`. Pixel-only or unusable objects are refused for metric export.

For video, specify `frame_index` and that frame's `instance_id`. The converter requires that exact frame's calibration and retains the clip/frame relationship in its sidecar. It does not infer a new independent object from each frame or borrow a global homography for a moving camera. `image.sha256` in the old record identifies an encoded working-raster file; the report contains original-byte and raw-RGB hashes instead, so the converter omits that optional record field and preserves those hashes with their correct meanings in the sidecar.

Pass the consumer record to the earlier handoff's `validateRecord` / `prepareLocalImport` path. The attachment is an unsigned development format, not a new Diamond wire operation. Use an empty context for a free local export; for a business import, the receiving host independently supplies and authorizes business/workspace scope. The Station binding's `authority_id` is not silently relabeled as `workspaceId`.

### Verification performed

The focused tests cover evidence substitution, dimensions/MIME mismatches, explicit object/check mapping, incorrect request tokens, duplicate or missing findings, finite-report validation, failed storage and stale attempts during inference or storage. Three conformance tests load the actual inspected `InspectionStore`: result/review/restart, superseded attempt rejection and refusal of automatic acceptance for a prototype review result. The real `analyze_image` pipeline is also invoked in process. Consumer conversion is checked against both the earlier handoff's real JavaScript semantic validator and JSON Schema, including exact-frame calibration and synthetic-status preservation.

Re-run the optional repository conformance checks from the kit root with developer-selected trusted source paths:

```sh
DIAMOND_INSPECTION_SOURCE=/path/to/GG-Desktop-Assistant/gg_llm/business/inspection.py \
  python -m unittest discover -s tests -p test_station_adapter.py -v
PHOTO_MEASURE_RECORD_VALIDATOR=/path/to/photo-measure-app/integrations/measurement-record.cjs \
  python -m unittest discover -s tests -p test_measurement_records.py -v
```

The second optional suite uses Node for cross-language conformance and `jsonschema` for declarative validation; neither is called by the production adapter. With those paths omitted, repository-specific tests are explicitly skipped. Private host source is not redistributed in this kit.

Use the host's existing business file layer for retained evidence and report attachments. Its callable operations are `business_files.read_bytes(path, max_bytes=...)` and `business_files.write_bytes(path, data, exclusive=True)`. They preserve the existing encryption, private-file and atomic-write behavior; a report should not be written as plaintext beside an encrypted business database. Resolve each path from an authorized host-owned map, never from an imported report. [Business file implementation](https://github.com/dxg197/GG-Desktop-Assistant/blob/4065451ebe73ee2fc172cc3fba2191f5db579b2a/gg_llm/core/business_files.py)

The production integration should run inside the existing Desktop Python process, then include required modules through the project's build and vendor process. The small numerical analysis code does not require a Node subprocess or the Station's unauthenticated legacy HTTP server. A free local Diamond Mobile feature can expose still-photo Measure, Compare and Inspection screens without changing the current Business-tier entitlement for existing desktop capture operations. This handoff does not change those entitlements or create a hidden upload.

Before a mobile release, the developer still needs the real shell integration, platform build checks, camera permission/lifecycle handling, original-evidence retention policy, a reviewed transport/import path if results leave the phone, and real-device performance and accuracy studies. Before automated manufacturing disposition, establish representative validation data and defect-specific operating thresholds. The current source and tests establish software behavior, not physical measurement accuracy or production defect recall.
