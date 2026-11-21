"""Host glue: run the shipped pipeline through Diamond's actual store contract.

Call build_evaluator with host-approved configuration BEFORE creating the job.
Pin its three-field model identity into the profile, then start an attempt and
call run_for_existing_attempt. The host still checks current permissions and
approved artifacts. This example does not create a network endpoint or load an
unverified model. See docs/STATION_INTEGRATION.md for the complete boundary.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Callable, Mapping

from photo_measure_vision.pipeline import analyze_image, canonical_bytes, model_identity
from photo_measure_vision import station_adapter as adapter_module
from photo_measure_vision.station_adapter import (
    CheckBinding, EvidenceQuality, InspectionRequest, ReviewAssessment,
    ReviewFinding, StationAdapterError, run_review_attempt,
)

_MODE_CHECK = {"compare": "peer_difference", "inspect": "reference_difference",
               "measure": "dimension_estimate"}
_CANDIDATES = {"different", "suspected-difference", "outside-spec-estimate"}


@dataclass(frozen=True)
class EvaluatorBundle:
    model: dict[str, str]
    manifest_bytes: bytes
    evaluate: Callable[[InspectionRequest], ReviewAssessment]


def build_evaluator(*, mode: str, check_kinds: Mapping[str, str], comparable_pose: bool = False,
                    options: dict | None = None, calibration_by_evidence: Mapping[str, dict] | None = None,
                    bank: dict | None = None, mask_provider: Callable | None = None,
                    provider_identity: dict | None = None) -> EvaluatorBundle:
    """Freeze/hash algorithm, provider, bank, options and calibration policy.

    check_kinds is selected by the host, never derived from a free-text profile
    description. Supported mappings are peer_difference (compare),
    reference_difference (inspect), and dimension_estimate (measure). Other
    checks remain unassessable. The provider's sha256 identifies the actual
    verified loaded artifact; the host must establish that fact independently.
    """
    if mode not in _MODE_CHECK or type(comparable_pose) is not bool:
        raise ValueError("Choose a supported mode and an explicit comparable-pose assertion")
    if mode == "inspect" and bank is None:
        raise ValueError("Inspection requires the approved reference bank")
    if (mask_provider is None) != (provider_identity is None):
        raise ValueError("Supply both the real provider and its verified identity, or neither")
    frozen_options = deepcopy(options or {})
    frozen_calibrations = deepcopy(dict(calibration_by_evidence or {}))
    frozen_bank = deepcopy(bank)
    frozen_provider = deepcopy(provider_identity)
    kinds = deepcopy(dict(check_kinds))
    pipeline_identity = model_identity(frozen_provider)
    # Hash the entire reference bank, including approval metadata, not only its
    # claimed sha256. inspect_objects additionally validates the bank's format.
    manifest = {"schema_version": "photo-measure-review-executor/1", "adapter_version": "0.1.0",
                "host_mapping_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "adapter_source_sha256": hashlib.sha256(Path(adapter_module.__file__).read_bytes()).hexdigest(),
                "pipeline": pipeline_identity, "mode": mode, "check_kinds": kinds,
                "comparable_pose": comparable_pose, "options": frozen_options,
                "calibration_policy": {"kind": "explicit-per-original-evidence",
                                       "by_evidence": frozen_calibrations},
                "reference_bank_sha256": (hashlib.sha256(canonical_bytes(frozen_bank)).hexdigest()
                                          if frozen_bank is not None else None),
                "reference_bank_identity": ({key: frozen_bank.get(key)
                                             for key in ("bank_id", "version", "sha256")}
                                            if frozen_bank is not None else None),
                "provider": frozen_provider,
                "result_policy": "review-or-retake-no-automatic-pass-or-disposition"}
    manifest_bytes = canonical_bytes(manifest)
    approved_model = {"model_id": "photo-measure-review-executor", "version": "0.1.0",
                      "sha256": hashlib.sha256(manifest_bytes).hexdigest()}

    def evaluate(request: InspectionRequest) -> ReviewAssessment:
        if request.job["profile"]["model"] != approved_model:
            raise StationAdapterError("The job does not pin this exact executor manifest")
        if model_identity(frozen_provider) != pipeline_identity:
            raise StationAdapterError("Pipeline implementation changed after manifest construction")
        evidence_ids = {image.evidence_id for image in request.images}
        if not set(frozen_calibrations) <= evidence_ids:
            raise StationAdapterError("Calibration names evidence outside this immutable job")
        reports, quality = {}, []
        for image in request.images:
            report = analyze_image(image.data, mode=mode, comparable_pose=comparable_pose,
                                   options=deepcopy(frozen_options),
                                   calibration=deepcopy(frozen_calibrations.get(image.evidence_id)),
                                   bank=deepcopy(frozen_bank), mask_provider=mask_provider,
                                   provider_identity=deepcopy(frozen_provider))
            if (report.get("schema_version") != "photo-measure-vision/1"
                    or report.get("review_required") is not True
                    or report.get("media", {}).get("kind") != "image"
                    or report.get("media", {}).get("sha256") != image.sha256
                    or report.get("model") != pipeline_identity or report.get("mode") != mode):
                raise StationAdapterError("Report media, model, mode, or review binding differs")
            reports[image.evidence_id] = report
            usable = report.get("quality", {}).get("usable")
            if usable is True:
                quality.append(EvidenceQuality(image.evidence_id, "usable",
                    "Original decoded and baseline scene checks passed; physical/defect accuracy remains unvalidated"))
            elif usable is False:
                quality.append(EvidenceQuality(image.evidence_id, "retake",
                    "Baseline scene or segmentation checks need a retake; inspect the attached report"))
            else:
                quality.append(EvidenceQuality(image.evidence_id, "unsupported",
                    "Evaluator did not supply a usable scene-quality assessment"))
        quality_by_id = {q.evidence_id: q.status for q in quality}
        findings = []
        for binding in request.check_bindings:
            status = "unassessable"
            note = "This check is not implemented by the selected pipeline mode."
            if kinds.get(binding.check_id) == _MODE_CHECK[mode] and binding.scope == "objects":
                selected, missing = [], []
                for eid in binding.evidence_ids:
                    objects = reports[eid].get("objects", [])
                    by_id = {obj["instance_id"]: obj for obj in objects}
                    if len(by_id) != len(objects):
                        raise StationAdapterError("A scene report repeats an object identity")
                    for oid in binding.object_ids:
                        if oid not in by_id:
                            missing.append((eid, oid))
                        else:
                            selected.append(by_id[oid])
                if missing:
                    note = "A host-selected object was absent from its exact evidence image; verify the item/object mapping."
                elif any(quality_by_id[eid] != "usable" for eid in binding.evidence_ids):
                    note = "The selected evidence needs a retake or is unsupported; this item was not assessed."
                elif any(obj.get("quality", {}).get("usable") is not True for obj in selected):
                    note = "A selected object failed its image/segmentation quality checks."
                elif any(obj.get("assessment", {}).get("status") in _CANDIDATES for obj in selected):
                    status = "concern"
                    note = ("The explicitly selected object has a difference or outside-spec estimate. "
                            "This is an unvalidated review candidate, not a confirmed defect. See the full report.")
                elif mode == "measure":
                    note = ("Measurements for the selected object are in the report. No validated uncertainty "
                            "and acceptance rule were supplied, so dimensional conformity is unassessed.")
                else:
                    note = ("The selected object has no supported difference candidate or the comparison abstained. "
                            "This unvalidated screen does not establish that the item meets its criteria.")
            findings.append(ReviewFinding(binding.check_id, status, binding.evidence_ids, note))
        return ReviewAssessment(request.request_token, reports, tuple(quality), tuple(findings),
                                "Photo Measure scene analysis completed for explicit host-selected objects; operator review required")

    return EvaluatorBundle(deepcopy(approved_model), manifest_bytes, evaluate)


def run_for_existing_attempt(store: Any, job_id: str, attempt_id: str, *,
                             trusted_binding: Mapping[str, str], executor: Mapping[str, str],
                             bundle: EvaluatorBundle, check_bindings: tuple[CheckBinding, ...],
                             evidence_paths: Mapping[str, Path], attachment_dir: Path,
                             clock=None) -> dict:
    """Call only after the host's real grant/profile/artifact checks.

    evidence_paths and attachment_dir come from an authorized host-owned business
    map. They are never constructed from filenames or URLs in imported reports.
    No new job is created here, and no human review is manufactured.
    """
    # Actual existing Desktop API, intentionally imported only inside the host.
    from gg_llm.core import business_files as BF

    paths = dict(evidence_paths)
    destination = Path(attachment_dir)

    def read(evidence_id: str, limit: int) -> bytes:
        if evidence_id not in paths:
            raise StationAdapterError("No authorized original exists for this evidence ID")
        return BF.read_bytes(paths[evidence_id], max_bytes=limit)

    def persist(sha256: str, raw: bytes) -> None:
        path = destination / (sha256 + ".json")
        try:
            BF.write_bytes(path, raw, exclusive=True)
        except FileExistsError:
            if BF.read_bytes(path, max_bytes=len(raw)) != raw:
                raise StationAdapterError("Existing attachment differs at the content-addressed location")

    def persist_report(sha256: str, raw: bytes) -> None:
        # This callback is reached only after the adapter verified the job and
        # active attempt. Preserve the manifest by its own hash as well.
        persist(bundle.model["sha256"], bundle.manifest_bytes)
        persist(sha256, raw)

    return run_review_attempt(store, job_id, attempt_id,
                              trusted_binding=trusted_binding, loaded_model=bundle.model,
                              executor=executor, check_bindings=check_bindings,
                              read_evidence=read, evaluate=bundle.evaluate,
                              persist_attachment=persist_report, clock=clock)
