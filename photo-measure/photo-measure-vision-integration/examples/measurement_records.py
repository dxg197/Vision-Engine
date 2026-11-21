"""Map one calibrated observation to Photo Measure's consumer record v1.0.

The returned record is an estimate, never a signed inspection result. Retain
the accompanying provenance attachment because the strict old record does not
have fields for object IDs, report hashes, video parents, or frame timestamps.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import math
from typing import Any, Mapping

from photo_measure_vision.geometry import calibrate_rectangle
from photo_measure_vision.pipeline import canonical_bytes

_CONTEXT = {"businessId", "workspaceId", "itemId", "inspectionId", "sessionId", "deviceId"}


def _text(value: Any, name: str, maximum: int = 128) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(ord(c) < 32 for c in value)):
        raise ValueError(f"Invalid {name}")
    value.encode("utf-8")
    return value


def _quantity(value: Any, name: str) -> float:
    if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a finite positive metric estimate")
    return float(value)


def _notes(values, name):
    if not isinstance(values, list) or len(values) > 90:
        raise ValueError(f"Invalid {name}")
    return [_text(value, name, 2000) for value in values]


def measurement_attachment(report: dict, instance_id: str, *, context: Mapping[str, str],
                           frame_index: int | None = None) -> dict:
    """Convert an explicit object's width, height and silhouette area estimates.

    context is provided by the authorized host for this particular object. Empty
    context is valid for a local/free consumer export. It does not authorize a
    business import. For video, require an explicit frame_index and that frame's
    instance_id; never reuse a single calibration across a moving video.

    The schema v1.0 image hash refers to encoded working-raster bytes. This
    helper has no such file, so it omits that optional field. The original media
    hash and raw RGB raster hash remain correctly named in the sidecar.
    """
    report = deepcopy(report)
    if (not isinstance(report, dict) or report.get("schema_version") != "photo-measure-vision/1"
            or report.get("review_required") is not True
            or report.get("validation_status") not in {"unvalidated", "synthetic"}):
        raise ValueError("Expected an unvalidated or synthetic Photo Measure analysis report")
    raw_report = canonical_bytes(report)  # Reject nonfinite/non-JSON data.
    if len(raw_report) > 4 * 1024 * 1024:
        raise ValueError("Analysis report exceeds the 4 MiB conversion bound")
    _text(instance_id, "instance ID")
    _text(report.get("analysis_id"), "analysis ID")
    host_context = deepcopy(dict(context))
    if not set(host_context) <= _CONTEXT:
        raise ValueError("Unknown consumer scope label; use only schema v1.0 context fields")
    for key, value in host_context.items():
        _text(value, key)
    media = report.get("media", {})
    if media.get("kind") == "image":
        if frame_index is not None:
            raise ValueError("A still image has no frame_index")
        scene, raster = report, media
        rgb_sha = media.get("working_raster_sha256")
        evidence_role = "original-media-with-derived-working-raster"
    else:
        if type(frame_index) is not int or frame_index < 0:
            raise ValueError("Video conversion requires an explicit nonnegative frame_index")
        matches = [f for f in report.get("frames", []) if f.get("frame_index") == frame_index]
        if len(matches) != 1:
            raise ValueError("Selected frame is absent or ambiguous")
        scene = raster = matches[0]
        rgb_sha = raster.get("rgb_sha256")
        evidence_role = "derived-video-frame"
    width, height = raster.get("width"), raster.get("height")
    if (type(width) is not int or type(height) is not int or not 1 <= width <= 100000
            or not 1 <= height <= 100000 or raster.get("orientation_normalized") is not True):
        raise ValueError("Require the exact orientation-normalized working-raster dimensions")
    objects = [obj for obj in scene.get("objects", []) if obj.get("instance_id") == instance_id]
    if len(objects) != 1:
        raise ValueError("Selected object is absent or ambiguous in the exact scene")
    obj = objects[0]
    if obj.get("quality", {}).get("usable") is not True:
        raise ValueError("Selected object did not pass the baseline's image/segmentation checks")
    calibration = scene.get("calibration")
    calibrate_rectangle(calibration, (width, height))  # Includes exact-raster and coplanarity checks.
    metrics = obj.get("metrics", {})
    values = {"widthM": _quantity(metrics.get("width_m"), "width_m"),
              "heightM": _quantity(metrics.get("height_m"), "height_m"),
              "areaM2": _quantity(metrics.get("area_m2"), "area_m2")}
    if values["heightM"] > values["widthM"] * (1 + 1e-9):
        raise ValueError("Expected width to name the longer oriented rectangle side")
    # Preserve field meaning: silhouette area is not rectangle area; no depth,
    # volume, camera range or native capture is synthesized.
    try:
        stamp = report["created_at"]
        created = datetime.fromisoformat(stamp[:-1] + "+00:00" if stamp.endswith("Z") else stamp)
        if created.tzinfo is None or created.utcoffset() is None:
            raise ValueError("naive timestamp")
        created_at = created.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except (KeyError, ValueError, AttributeError, OverflowError) as exc:
        raise ValueError("Report needs an aware ISO creation time") from exc
    report_sha = hashlib.sha256(raw_report).hexdigest()
    identity = {"analysis_id": report["analysis_id"], "report_sha256": report_sha,
                "instance_id": instance_id, "frame_index": frame_index, "context": host_context}
    record_id = "measure-" + hashlib.sha256(canonical_bytes(identity)).hexdigest()[:32]
    calibration_spec = {key: deepcopy(calibration[key]) for key in
                        ("corners_px", "width_m", "height_m", "image_width", "image_height", "coplanar_asserted")}
    calibration_id = "planar-" + hashlib.sha256(canonical_bytes(calibration_spec)).hexdigest()[:32]
    image = {"width": width, "height": height, "orientationNormalized": True,
             "referenceCorners": [{"x": float(p[0]), "y": float(p[1])}
                                  for p in calibration_spec["corners_px"]]}
    assumptions = _notes(report.get("assumptions", []), "assumptions") + [
        "Reference and measured silhouette lie in one plane.",
        "widthM is the longer oriented bounding-rectangle side; heightM is its shorter in-plane side.",
        "areaM2 is the projected silhouette area, not box volume or an automatic rectangle area."]
    warnings = _notes(report.get("warnings", []), "warnings") + [
        "This consumer record is an unvalidated estimate and requires human review.",
        "Retain the source report/provenance attachment; no encoded working-raster file hash is claimed."]
    if frame_index is not None:
        warnings.append("Derived video-frame measurement; it cannot fill an original-image inspection evidence slot.")
    record = {"schemaVersion": "1.0", "id": record_id, "createdAt": created_at,
              "mode": "size", "method": "vision-coplanar-silhouette", "source": "vision", "units": "m",
              "values": values, "assumptions": list(dict.fromkeys(assumptions)),
              "warnings": list(dict.fromkeys(warnings)),
              "validationStatus": "synthetic" if report["validation_status"] == "synthetic" else "unvalidated",
              "context": host_context, "image": image,
              "calibration": {"id": calibration_id, "kind": "planar-reference", "verified": False,
                              "image": {"width": width, "height": height, "orientationNormalized": True}},
              "inputs": {"referenceWidthM": float(calibration_spec["width_m"]),
                         "referenceHeightM": float(calibration_spec["height_m"]),
                         "imageWidth": width, "imageHeight": height}}
    return {"schema_version": "photo-measure-record-attachment/1", "record": record,
            "provenance": {**identity, "source_media_sha256": media.get("sha256"),
                           "working_rgb_sha256": rgb_sha, "evidence_role": evidence_role,
                           "frame_timestamp_s": raster.get("timestamp_s") if frame_index is not None else None,
                           "provisional_track_id": obj.get("track_id"),
                           "hash_meaning": "source-report-local-sorted-json-sha256-not-a-signature"},
            "review_required": True, "inspection_disposition": None}


def measurement_record(report: dict, instance_id: str, *, context: Mapping[str, str],
                       frame_index: int | None = None) -> dict:
    """Return only the strict v1.0 record; retain measurement_attachment separately."""
    return measurement_attachment(report, instance_id, context=context, frame_index=frame_index)["record"]
