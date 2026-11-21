"""Explicit batch reference approval and conservative reference inspection."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any

from .comparison import (
    ALGORITHM_VERSION, FEATURE_SCHEMA, _finite_number, _summary,
    feature_distance, has_metric_dimensions, resolve_thresholds, validate_observations,
)

BANK_SCHEMA = "photo-measure-reference-bank/1"
ALLOWED_LIMIT_METRICS = frozenset(("width_m", "height_m", "area_m2"))


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Reference bank must contain finite JSON values") from exc


def _bank_digest(bank: dict) -> str:
    return hashlib.sha256(_canonical_bytes({key: value for key, value in bank.items() if key != "bank_sha256"})).hexdigest()


def _validate_feature_provenance(provenance: dict | None) -> bytes:
    """Use None only for low-level feature fixtures, never production enrollment."""
    if provenance is None:
        return b"null"
    if not isinstance(provenance, dict) or not isinstance(provenance.get("model"), dict) or not isinstance(provenance.get("detector_options"), dict):
        raise ValueError("feature_provenance requires model and detector_options objects")
    identities = [provenance["model"]]
    if "instance_provider" in provenance["model"]:
        identities.append(provenance["model"]["instance_provider"])
    for identity in identities:
        if (not isinstance(identity, dict)
                or any(not isinstance(identity.get(key), str) or not identity[key] for key in ("model_id", "version", "sha256"))
                or not re.fullmatch(r"[0-9a-f]{64}", identity["sha256"])):
            raise ValueError("feature_provenance model identity must contain a valid SHA256, model_id and version")
    return _canonical_bytes(provenance)


def _validate_limits(limits: dict | None) -> dict:
    if limits is None:
        return {}
    if not isinstance(limits, dict) or set(limits) - ALLOWED_LIMIT_METRICS:
        raise ValueError("Limits may contain only width_m, height_m or area_m2")
    checked = {}
    for metric, bounds in limits.items():
        if not isinstance(bounds, dict) or not bounds or set(bounds) - {"min", "max"}:
            raise ValueError(f"{metric} requires min and/or max bounds")
        checked[metric] = {}
        for key, value in bounds.items():
            number = _finite_number(value, f"{metric}.{key}")
            if number < 0:
                raise ValueError("Dimension limits cannot be negative")
            checked[metric][key] = number
        if checked[metric].get("min", 0) > checked[metric].get("max", float("inf")):
            raise ValueError(f"{metric}.min exceeds max")
    return checked


def enroll_reference_bank(objects: list[dict], *, approved_ids: list[str], approved_by: str, family: str = "default", comparable_pose: bool = False, limits: dict | None = None) -> dict:
    """Enroll a batch of explicitly selected good instances, never an unknown batch.

    At least three selected observations are required for the baseline. Multiple
    frames of the same track may not be enrolled as independent references.
    """
    validate_observations(objects)
    if comparable_pose is not True:
        raise ValueError("Reference enrollment requires an explicit comparable pose, scale and lighting assertion")
    if not isinstance(approved_by, str) or not approved_by.strip() or len(approved_by) > 256:
        raise ValueError("approved_by must identify the approving operator")
    if not isinstance(family, str) or not family.strip():
        raise ValueError("family must be a nonempty string")
    if not isinstance(approved_ids, list) or any(not isinstance(x, str) for x in approved_ids):
        raise ValueError("approved_ids must be an explicit list of instance IDs")
    if len(set(approved_ids)) != len(approved_ids):
        raise ValueError("approved_ids contains duplicate instances")
    if len(approved_ids) < 3:
        raise ValueError("Select at least three approved physical instances for this baseline")
    indexed = {obj["instance_id"]: obj for obj in objects}
    missing = set(approved_ids) - set(indexed)
    if missing:
        raise ValueError(f"Unknown approved IDs: {', '.join(sorted(missing))}")
    selected = [deepcopy(indexed[identity]) for identity in sorted(approved_ids)]
    tracks: set[str] = set()
    provenance = selected[0].get("feature_provenance")
    provenance_key = _validate_feature_provenance(provenance)
    for obj in selected:
        if _validate_feature_provenance(obj.get("feature_provenance")) != provenance_key:
            raise ValueError("Approved instances use different feature provenance; rebuild a bank with one model and detector configuration")
        if obj.get("family", "default") != family:
            raise ValueError("All approved instances must belong to the requested family")
        if not obj["quality"]["usable"]:
            raise ValueError(f"Cannot enroll unusable observation {obj['instance_id']}")
        track = obj.get("track_id")
        if track is not None:
            if not isinstance(track, str) or not track:
                raise ValueError("Invalid reference track_id")
            if track in tracks:
                raise ValueError("Repeated frames of the same track are not independent reference instances")
            tracks.add(track)
    dimension_space = "metric" if all(has_metric_dimensions(obj) for obj in selected) else "pixel"
    bank = {
        "schema_version": BANK_SCHEMA,
        "algorithm_version": ALGORITHM_VERSION,
        "feature_schema": FEATURE_SCHEMA,
        "feature_provenance": deepcopy(provenance),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "family": family,
        "dimension_space": dimension_space,
        "reference_count": len(selected),
        "approval": {"status": "explicitly-approved", "approved_by": approved_by.strip(), "approved_ids": sorted(approved_ids), "comparable_pose": True},
        "thresholds": resolve_thresholds(),
        "limits": _validate_limits(limits),
        "references": selected,
        "validation_status": "unvalidated",
        "warnings": [
            "Approval records an operator assertion; this hash is content integrity, not a signature or proof of part quality.",
            "Only use this bank for the same family, pose, image scale or calibrated scale, lighting and feature pipeline.",
            "Appearance thresholds and dimensional accuracy require field validation before production decisions.",
        ],
    }
    bank["bank_sha256"] = _bank_digest(bank)
    return bank


def validate_reference_bank(bank: dict) -> dict:
    if not isinstance(bank, dict) or bank.get("schema_version") != BANK_SCHEMA:
        raise ValueError("Unsupported reference bank schema")
    if bank.get("algorithm_version") != ALGORITHM_VERSION or bank.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("Reference bank belongs to a different feature pipeline; rebuild or migrate it explicitly")
    if bank.get("bank_sha256") != _bank_digest(bank):
        raise ValueError("Reference bank content hash mismatch")
    if not isinstance(bank.get("thresholds"), dict) or not isinstance(bank.get("limits"), dict):
        raise ValueError("Reference bank thresholds and limits must be explicit objects")
    references = bank.get("references")
    validate_observations(references)
    if len(references) < 3 or bank.get("reference_count") != len(references):
        raise ValueError("Reference bank requires at least three consistent reference records")
    provenance_key = _validate_feature_provenance(bank.get("feature_provenance"))
    if any(_validate_feature_provenance(obj.get("feature_provenance")) != provenance_key for obj in references):
        raise ValueError("Reference bank feature provenance does not match every approved reference")
    approval = bank.get("approval", {})
    expected_ids = sorted(obj["instance_id"] for obj in references)
    if (not isinstance(approval, dict) or approval.get("status") != "explicitly-approved"
            or approval.get("comparable_pose") is not True
            or approval.get("approved_ids") != expected_ids
            or not isinstance(approval.get("approved_by"), str) or not approval["approved_by"].strip()):
        raise ValueError("Reference bank has no valid explicit batch approval")
    family = bank.get("family")
    if not isinstance(family, str) or not family or any(obj.get("family", "default") != family or not obj["quality"]["usable"] for obj in references):
        raise ValueError("Reference bank contains an unusable or different-family observation")
    tracks = [obj["track_id"] for obj in references if obj.get("track_id") is not None]
    if any(not isinstance(track, str) or not track for track in tracks) or len(set(tracks)) != len(tracks):
        raise ValueError("Reference bank contains duplicate or invalid physical track records")
    space = bank.get("dimension_space")
    if space not in ("pixel", "metric") or (space == "metric" and not all(has_metric_dimensions(obj) for obj in references)):
        raise ValueError("Invalid reference dimension space")
    resolve_thresholds(bank.get("thresholds"))
    _validate_limits(bank.get("limits"))
    return bank


def inspect_objects(objects: list[dict], bank: dict, *, comparable_pose: bool = False) -> dict:
    """Compare to approved references and optional explicit dimension limits.

    Within limits means within estimates only; no acceptance decision is made.
    """
    validate_observations(objects)
    validate_reference_bank(bank)
    expected_provenance = _validate_feature_provenance(bank.get("feature_provenance"))
    if any(_validate_feature_provenance(obj.get("feature_provenance")) != expected_provenance for obj in objects):
        raise ValueError("Inspection feature provenance differs from the approved bank; rebuild and approve references for this model and detector configuration")
    if not isinstance(comparable_pose, bool):
        raise ValueError("comparable_pose must be a boolean")
    by_id: dict[str, dict] = {}
    warnings = [
        "Inspection findings require operator review and do not authorize automatic pass, reject or disposition.",
        "Dimension comparisons are estimates without empirical measurement uncertainty or a production guard-band rule.",
        "Reference scores are unvalidated feature distances, not defect probabilities.",
    ]
    for obj in objects:
        identity = obj["instance_id"]
        base = {"review_required": True, "reference_bank_sha256": bank["bank_sha256"], "family": obj.get("family", "default")}
        reasons = []
        if not comparable_pose:
            reasons.append("Comparable pose, scale and lighting were not asserted.")
        if obj.get("family", "default") != bank["family"]:
            reasons.append("Item family does not match the approved reference bank.")
        if not obj["quality"]["usable"]:
            reasons.append("Observation did not pass image or mask quality gates.")
        if reasons:
            by_id[identity] = {**base, "status": "unassessed", "reasons": reasons, "specifications": []}
            continue
        specifications = []
        for metric, bounds in bank["limits"].items():
            value = obj["metrics"].get(metric)
            entry = {"metric": metric, **bounds, "value": value, "review_required": True}
            if value is None:
                entry.update(status="unassessed", reason="Metric measurement requires a valid coplanar calibration.")
            elif value < bounds.get("min", 0) or value > bounds.get("max", float("inf")):
                entry.update(status="outside-spec-estimate", reason="Estimated value is outside the configured bounds.")
            else:
                entry.update(status="within-spec-estimate", reason="Estimated value is inside bounds; measurement uncertainty is not validated.")
            specifications.append(entry)
        reference_result = None
        if bank["dimension_space"] == "metric" and not has_metric_dimensions(obj):
            reasons.append("The approved bank uses metric dimensions; the item has no matching metric calibration.")
        else:
            comparisons = [(feature_distance(obj, reference, dimension_space=bank["dimension_space"], thresholds=bank["thresholds"]), reference) for reference in bank["references"]]
            comparison, nearest = min(comparisons, key=lambda pair: pair[0]["score"])
            reference_result = {"nearest_reference_id": nearest["instance_id"], "distance_score": comparison["score"], "exceeded_features": comparison["exceeded_features"], "feature_deviations": comparison["deviations"], "dimension_space": bank["dimension_space"]}
        if any(item["status"] == "outside-spec-estimate" for item in specifications):
            status = "outside-spec-estimate"
            reasons.append("At least one estimated dimension is outside the explicit specification.")
        elif reference_result is not None and reference_result["distance_score"] > 1:
            status = "suspected-difference"
            reasons.append("Features differ from every approved reference beyond configured thresholds.")
        elif reference_result is None or any(item["status"] == "unassessed" for item in specifications):
            status = "unassessed"
            reasons.append("At least one required comparison could not be evaluated.")
        else:
            status = "reference-consistent"
            reasons.append("Features match at least one approved reference within configured thresholds; operator acceptance remains required.")
        by_id[identity] = {**base, "status": status, "reasons": reasons, "specifications": specifications, "reference_comparison": reference_result}
    return {"by_id": by_id, "summary": _summary(by_id, reference_bank_sha256=bank["bank_sha256"]), "warnings": warnings}
