"""In-process, review-only bridge to Diamond's existing InspectionStore.

This is a host library, not an authentication boundary or a signed Station
producer. The host supplies authorized scope, a verified loaded model identity,
an executor identity, evidence access, and an atomic attachment writer. No path,
network operation, reviewer decision, or inventory action is inferred here.

Target: GG-Desktop-Assistant 4065451ebe73ee2fc172cc3fba2191f5db579b2a,
gg_llm/business/inspection.py. See docs/STATION_INTEGRATION.md.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

from PIL import Image, UnidentifiedImageError

ADAPTER_VERSION = "0.1.0"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 48 * 1024 * 1024
MAX_PIXELS = 40_000_000
MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class StationAdapterError(ValueError):
    """Invalid evidence, unsupported result, or stale/mismatched host state."""


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise StationAdapterError(f"Invalid {name}")
    return value


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise StationAdapterError(f"Invalid {name}")
    return value


def _text(value: Any, name: str, maximum: int) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(ord(c) < 32 and c not in "\n\t" for c in value)):
        raise StationAdapterError(f"Invalid {name}")
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise StationAdapterError(f"Invalid {name}") from exc
    return value


def _exact(value: Any, keys: set[str], name: str) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        raise StationAdapterError(f"Unsupported {name} shape")


def _integer(value: Any, minimum: int, maximum: int, name: str) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise StationAdapterError(f"Invalid {name}")
    return value


def _stamp(value: Any) -> datetime:
    if not isinstance(value, str) or len(value) > 80:
        raise StationAdapterError("Invalid timestamp")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("naive timestamp")
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise StationAdapterError("Timestamp must be aware ISO-8601") from exc


def _json_bytes(value: Any, *, allow_floats: bool, maximum: int) -> bytes:
    def walk(item: Any, depth: int = 0) -> None:
        if depth > 32:
            raise StationAdapterError("JSON nesting exceeds 32 levels")
        if item is None or type(item) in (str, int, bool):
            return
        if allow_floats and type(item) is float:
            return  # json.dumps below rejects NaN and Infinity.
        if isinstance(item, (list, tuple)):
            for child in item:
                walk(child, depth + 1)
            return
        if isinstance(item, dict) and all(isinstance(k, str) for k in item):
            for child in item.values():
                walk(child, depth + 1)
            return
        raise StationAdapterError("Unsupported JSON value")
    walk(value)
    try:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise StationAdapterError("Invalid finite JSON") from exc
    if len(raw) > maximum:
        raise StationAdapterError("JSON exceeds its size limit")
    return raw


def _digest(value: Any) -> str:
    # Matches the inspected host's no-float sorted JSON, not RFC 8785 signing.
    return hashlib.sha256(_json_bytes(value, allow_floats=False, maximum=256 * 1024)).hexdigest()


def _copy(value: Any, *, allow_floats: bool = False, maximum: int = 256 * 1024) -> Any:
    return json.loads(_json_bytes(value, allow_floats=allow_floats, maximum=maximum))


@dataclass(frozen=True)
class CheckBinding:
    """Host-selected targets for one profile check.

    Object IDs are scoped to the cited evidence. When several images reuse the
    same IDs, the evaluator must resolve each (evidence_id, object_id) pair.
    scope='whole-evidence' is an explicit host choice for checks without object
    regions; it must carry no object IDs.
    """
    check_id: str
    evidence_ids: tuple[str, ...]
    object_ids: tuple[str, ...] = ()
    scope: str = "objects"

    def as_dict(self) -> dict[str, Any]:
        return {"check_id": self.check_id, "evidence_ids": list(self.evidence_ids),
                "object_ids": list(self.object_ids), "scope": self.scope}


@dataclass(frozen=True)
class VerifiedImage:
    evidence_id: str
    view: str
    sha256: str
    mime_type: str
    width: int
    height: int
    exif_orientation: int
    data: bytes


@dataclass(frozen=True)
class InspectionRequest:
    """Immutable identity plus verified source bytes, passed to a trusted evaluator."""
    request_token: str
    job_id: str
    attempt_id: str
    attempt_revision: int
    job_json: str
    check_bindings: tuple[CheckBinding, ...]
    images: tuple[VerifiedImage, ...]

    @property
    def job(self) -> dict[str, Any]:
        """Return a fresh copy; evaluator edits cannot rebind the stored request."""
        return json.loads(self.job_json)


@dataclass(frozen=True)
class EvidenceQuality:
    evidence_id: str
    status: str  # usable | retake | unsupported
    reason: str


@dataclass(frozen=True)
class ReviewFinding:
    check_id: str
    status: str  # concern | unassessable; this prototype cannot emit clear.
    evidence_ids: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class ReviewAssessment:
    request_token: str
    reports: Mapping[str, Mapping[str, Any]]
    quality: tuple[EvidenceQuality, ...]
    findings: tuple[ReviewFinding, ...]
    summary: str


def _identity(value: Mapping[str, Any], fields: set[str], name: str) -> dict[str, Any]:
    copied = _copy(dict(value))
    _exact(copied, fields, name)
    for key, item in copied.items():
        (_sha if key == "sha256" else _identifier)(item, name + " " + key)
    return copied


def _snapshot(store: Any, job_id: str, attempt_id: str, *, trusted_binding: dict,
              loaded_model: dict, executor: dict, bindings: tuple[CheckBinding, ...]) -> tuple[dict, dict]:
    state = store.get(job_id)  # Real InspectionStore.get validates persisted history.
    if (state.get("status") != "waiting" or not isinstance(state.get("attempt"), dict)
            or state["attempt"].get("attempt_id") != attempt_id):
        raise StationAdapterError("Attempt is superseded, finished, or not active")
    job = _copy(state.get("job"))
    _exact(job, {"schema_version", "job_id", "binding", "profile", "profile_digest",
                 "subject", "evidence", "route", "captured_at"}, "inspection job")
    if (type(job["schema_version"]) is not int or job["schema_version"] != 1
            or job["job_id"] != job_id or state.get("job_id") != job_id
            or job["binding"] != trusted_binding or job["route"] != executor):
        raise StationAdapterError("Job scope, identity, route, or schema differs")
    profile = job["profile"]
    if (not isinstance(profile, dict) or profile.get("model") != loaded_model
            or _digest(profile) != job["profile_digest"]
            or _digest(job) != state.get("job_digest")):
        raise StationAdapterError("Job/profile digest or loaded model differs")
    attempt = _copy(state["attempt"])
    _exact(attempt, {"attempt_id", "expected_revision", "attempt_revision", "started_at"}, "attempt")
    revision = _integer(attempt["attempt_revision"], 1, 1000, "attempt revision")
    if (type(state.get("revision")) is not int or state["revision"] != revision
            or type(attempt["expected_revision"]) is not int
            or attempt["expected_revision"] != revision - 1):
        raise StationAdapterError("Active attempt revision differs")
    if _stamp(attempt["started_at"]) < _stamp(job["captured_at"]):
        raise StationAdapterError("Attempt predates the capture")
    evidence = job["evidence"]
    if not isinstance(evidence, list) or not 1 <= len(evidence) <= 12:
        raise StationAdapterError("Expected 1 to 12 original image evidence records")
    evidence_ids, hashes, total = set(), set(), 0
    for item in evidence:
        _exact(item, {"evidence_id", "view", "sha256", "mime_type", "width", "height",
                      "byte_count", "captured_at", "kind"}, "image evidence")
        eid = _identifier(item["evidence_id"], "evidence ID")
        _identifier(item["view"], "evidence view")
        _sha(item["sha256"], "image hash")
        width = _integer(item["width"], 1, 16384, "image width")
        height = _integer(item["height"], 1, 16384, "image height")
        total += _integer(item["byte_count"], 1, MAX_IMAGE_BYTES, "image byte count")
        if (item["kind"] != "original" or item["mime_type"] not in {"image/jpeg", "image/png"}
                or width * height > MAX_PIXELS or eid in evidence_ids or item["sha256"] in hashes
                or _stamp(item["captured_at"]) > _stamp(job["captured_at"])):
            raise StationAdapterError("Invalid, repeated, or derived image evidence")
        evidence_ids.add(eid)
        hashes.add(item["sha256"])
    if total > MAX_TOTAL_BYTES:
        raise StationAdapterError("Evidence exceeds 48 MiB")
    checks = profile.get("checks")
    if not isinstance(checks, list) or not 1 <= len(checks) <= 32:
        raise StationAdapterError("Invalid profile checks")
    check_ids = {c["check_id"] for c in checks}
    if len(check_ids) != len(checks) or {b.check_id for b in bindings} != check_ids or len(bindings) != len(checks):
        raise StationAdapterError("Supply exactly one host binding for every profile check")
    for b in bindings:
        _identifier(b.check_id, "check ID")
        if (not b.evidence_ids or len(set(b.evidence_ids)) != len(b.evidence_ids)
                or not set(b.evidence_ids) <= evidence_ids or len(b.object_ids) > 128
                or len(set(b.object_ids)) != len(b.object_ids)):
            raise StationAdapterError("Invalid check evidence/object binding")
        for oid in b.object_ids:
            _identifier(oid, "object ID")
        if (b.scope not in {"objects", "whole-evidence"}
                or (b.scope == "objects" and not b.object_ids)
                or (b.scope == "whole-evidence" and b.object_ids)):
            raise StationAdapterError("Choose explicit object targets or whole-evidence scope")
    identity = {"adapter_version": ADAPTER_VERSION, "job_id": job_id, "job_digest": state["job_digest"],
                "profile_digest": job["profile_digest"], "attempt": attempt,
                "binding": trusted_binding, "model": loaded_model, "route": executor,
                "subject": job["subject"], "evidence": evidence,
                "check_bindings": [b.as_dict() for b in bindings]}
    return job, identity


def _verify_image(meta: dict, data: bytes) -> VerifiedImage:
    if not isinstance(data, bytes) or len(data) != meta["byte_count"]:
        raise StationAdapterError("Evidence bytes do not match the declared byte count")
    if hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise StationAdapterError("Evidence hash differs from the immutable job")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                expected_format = {"image/jpeg": "JPEG", "image/png": "PNG"}[meta["mime_type"]]
                if (image.format != expected_format or image.size != (meta["width"], meta["height"])
                        or getattr(image, "n_frames", 1) != 1):
                    raise StationAdapterError("Decoded MIME, size, or still-image shape differs")
                orientation = image.getexif().get(274, 1)
                if type(orientation) is not int or orientation not in range(1, 9):
                    raise StationAdapterError("Invalid original EXIF orientation")
                image.load()  # Verify that the full bounded original decodes.
    except (OSError, UnidentifiedImageError, Image.DecompressionBombWarning,
            Image.DecompressionBombError, SyntaxError) as exc:
        raise StationAdapterError("Original image cannot be safely decoded") from exc
    return VerifiedImage(meta["evidence_id"], meta["view"], meta["sha256"], meta["mime_type"],
                         meta["width"], meta["height"], orientation, data)


def _validate_assessment(assessment: ReviewAssessment, request: InspectionRequest) -> dict:
    if not isinstance(assessment, ReviewAssessment) or assessment.request_token != request.request_token:
        raise StationAdapterError("Evaluator response belongs to a different request")
    reports = _copy(dict(assessment.reports), allow_floats=True, maximum=MAX_ATTACHMENT_BYTES)
    if not 1 <= len(reports) <= 12:
        raise StationAdapterError("Supply 1 to 12 full analysis reports")
    for report_id, report in reports.items():
        _identifier(report_id, "report ID")
        if not isinstance(report, dict):
            raise StationAdapterError("Each report must be a JSON object")
        if report.get("schema") in {"gg-inspection-result/1", "gg-spatial-result/1"}:
            raise StationAdapterError("Use the existing signed-result verifier for Station records")
    quality = []
    for q in assessment.quality:
        if not isinstance(q, EvidenceQuality) or q.status not in {"usable", "retake", "unsupported"}:
            raise StationAdapterError("Invalid evidence quality")
        quality.append({"evidence_id": q.evidence_id, "status": q.status,
                        "reason": _text(q.reason, "quality reason", 500)})
    expected_images = {i.evidence_id for i in request.images}
    if {q["evidence_id"] for q in quality} != expected_images or len(quality) != len(expected_images):
        raise StationAdapterError("Supply exactly one quality assessment for every image")
    bound = {b.check_id: b for b in request.check_bindings}
    findings = []
    for f in assessment.findings:
        if not isinstance(f, ReviewFinding) or f.status not in {"concern", "unassessable"} or f.check_id not in bound:
            raise StationAdapterError("Only bound concern/unassessable findings are supported")
        if (set(f.evidence_ids) != set(bound[f.check_id].evidence_ids)
                or len(set(f.evidence_ids)) != len(f.evidence_ids)):
            raise StationAdapterError("Finding evidence differs from its host binding")
        findings.append({"check_id": f.check_id, "status": f.status, "evidence_ids": list(f.evidence_ids),
                         "note": _text(f.note, "finding note", 850)})
    if {f["check_id"] for f in findings} != set(bound) or len(findings) != len(bound):
        raise StationAdapterError("Supply exactly one finding for every profile check")
    return {"reports": reports, "quality": quality, "findings": findings,
            "summary": _text(assessment.summary, "assessment summary", 800)}


def run_review_attempt(
    store: Any, job_id: str, attempt_id: str, *,
    trusted_binding: Mapping[str, str], loaded_model: Mapping[str, str],
    executor: Mapping[str, str], check_bindings: Sequence[CheckBinding],
    read_evidence: Callable[[str, int], bytes],
    evaluate: Callable[[InspectionRequest], ReviewAssessment],
    persist_attachment: Callable[[str, bytes], Any],
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Verify originals, call an in-process evaluator, and record review/retake.

    Start the attempt with InspectionStore.start_attempt before this call.
    read_evidence(id, byte_limit) must resolve an authorized host-owned mapping.
    persist_attachment(sha256, exact_bytes) must return only after durable atomic
    storage; no result is recorded if it raises. It can retain an unreferenced
    attachment if a concurrent retry wins after storage. The host may garbage
    collect such objects later; never attach them to a newer attempt.

    The supplied model describes the actual verified loaded evaluator/artifacts.
    Comparing its identity is not a substitute for that host verification.
    Store errors (including its final transactional stale guard) propagate.
    """
    _identifier(job_id, "job ID")
    _identifier(attempt_id, "attempt ID")
    binding = _identity(trusted_binding, {"business_id", "authority_id"}, "trusted binding")
    model = _identity(loaded_model, {"model_id", "version", "sha256"}, "loaded model")
    route = _identity(executor, {"kind", "executor_id"}, "executor")
    if route["kind"] not in {"station", "on_device"}:
        raise StationAdapterError("Unsupported executor route")
    bindings = tuple(CheckBinding(b.check_id, tuple(b.evidence_ids), tuple(b.object_ids), b.scope)
                     for b in check_bindings if isinstance(b, CheckBinding))
    if len(bindings) != len(check_bindings):
        raise StationAdapterError("Expected explicit CheckBinding objects")
    args = dict(trusted_binding=binding, loaded_model=model, executor=route, bindings=bindings)
    job, identity = _snapshot(store, job_id, attempt_id, **args)
    token = _digest(identity)
    images = tuple(_verify_image(meta, read_evidence(meta["evidence_id"], meta["byte_count"]))
                   for meta in job["evidence"])
    request = InspectionRequest(token, job_id, attempt_id, identity["attempt"]["attempt_revision"],
                                _json_bytes(job, allow_floats=False, maximum=256 * 1024).decode("utf-8"),
                                bindings, images)
    assessment = _validate_assessment(evaluate(request), request)
    now = (clock or (lambda: datetime.now(timezone.utc)))()
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise StationAdapterError("Trusted clock must return an aware datetime")
    if now.astimezone(timezone.utc) < _stamp(identity["attempt"]["started_at"]):
        raise StationAdapterError("Completion predates the active attempt")
    completed_at = now.astimezone(timezone.utc).isoformat(timespec="microseconds")
    attachment = {"schema_version": "photo-measure-station-attachment/1", "adapter_version": ADAPTER_VERSION,
                  "request_token": token, "bound_to": identity, "completed_at": completed_at,
                  "original_bytes_verified": True, "review_required": True, "inspection_disposition": None,
                  "hash_meaning": "local-sorted-json-sha256-not-a-signature", **assessment}
    raw = _json_bytes(attachment, allow_floats=True, maximum=MAX_ATTACHMENT_BYTES)
    attachment_sha = hashlib.sha256(raw).hexdigest()
    result = {"schema_version": 1, "job_digest": identity["job_digest"],
              "profile_digest": identity["profile_digest"], "attempt_revision": request.attempt_revision,
              "model": model, "route": route,
              "outcome": "retake" if any(q["status"] == "retake" for q in assessment["quality"]) else "review",
              "quality": assessment["quality"],
              "findings": [{**f, "note": f["note"] + "\nAttachment SHA256: " + attachment_sha}
                           for f in assessment["findings"]],
              "summary": assessment["summary"] + "\nHuman review required. Attachment SHA256: " + attachment_sha,
              "completed_at": completed_at}
    _json_bytes(result, allow_floats=False, maximum=256 * 1024)
    _, current = _snapshot(store, job_id, attempt_id, **args)
    if _digest(current) != token:
        raise StationAdapterError("Analysis is stale; current attempt binding differs")
    persist_attachment(attachment_sha, raw)
    _, current = _snapshot(store, job_id, attempt_id, **args)
    if _digest(current) != token:
        raise StationAdapterError("Analysis is stale after attachment storage")
    receipt = store.record_result(job_id, attempt_id, result)
    return {"receipt": receipt, "attachment_sha256": attachment_sha,
            "request_token": token, "review_required": True, "inspection_disposition": None}
