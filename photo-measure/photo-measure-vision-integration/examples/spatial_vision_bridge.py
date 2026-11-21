"""In-process spatial scan integration with actual host-provided Vision inference.

This adapter introduces no assumed Vision Engine API name. The production host
passes its loaded instance model callable and verified identity. Several object
masks may be returned in one frame. A returned attachment is unsigned derived
evidence and cannot substitute for the existing signed Station result contract.
"""
from copy import deepcopy
import hashlib

from photo_measure_vision.pipeline import canonical_bytes
from photo_measure_vision.spatial import analyze_spatial_frames


def scan_with_vision(frames, *, infer_instances, loaded_model_identity,
                     reference=None, intrinsics=None, pose_source="reference",
                     static_scene=False, dense=True, comparable_coverage=False):
    """Call from an authorized Diamond worker with bounded decoded frames.

    infer_instances(image, context) -> list of {instance_id, family, mask}.
    mask is an exact full-raster numpy.bool_ image with no padding or crop.
    IDs are frame-local; shared reconstructed tracks establish associations.
    """
    return analyze_spatial_frames(
        frames, intrinsics=intrinsics, reference=reference,
        pose_source=pose_source, static_scene=static_scene,
        mask_provider=infer_instances, provider_identity=loaded_model_identity,
        dense=dense, comparable_coverage=comparable_coverage,
    )


def build_review_attachment(report, *, business_id, job_id, attempt_id, object_ids=None):
    """Build a proposed sidecar after the host validates current authority/job.

    These identifiers are binding data, never authorization. The caller must
    resolve them from the current paired business and immutable job attempt.
    A new host attachment operation is required; there is no implicit upload.
    """
    if report.get("schema_version") != "diamond-spatial/1":
        raise ValueError("Expected a diamond-spatial/1 report")
    for value in (business_id, job_id, attempt_id):
        if not isinstance(value, str) or not 1 <= len(value) <= 256:
            raise ValueError("Host-resolved business, job, and attempt identifiers are required")
    selected = object_ids if object_ids is not None else [o["object_id"] for o in report.get("objects", [])]
    if not isinstance(selected, list) or any(not isinstance(v, str) for v in selected) or len(selected) != len(set(selected)):
        raise ValueError("object_ids must be a list of unique object identifiers")
    known = {o["object_id"] for o in report.get("objects", [])}
    if not set(selected) <= known:
        raise ValueError("An object identifier is absent from this exact scan")
    evidence = deepcopy(report["evidence"])
    digest = evidence.pop("sha256", None)
    if digest != hashlib.sha256(canonical_bytes(evidence)).hexdigest():
        raise ValueError("Spatial evidence binding does not match its inputs")
    if report.get("model") != evidence.get("model"):
        raise ValueError("Report model identity differs from the bound evidence")
    if report.get("media") != evidence.get("media"):
        raise ValueError("Report media differs from the bound evidence")
    bound_frames = {frame["frame_id"]: frame for frame in evidence.get("frames", [])}
    frame_ids = [frame.get("frame_id") for frame in report.get("frames", [])]
    if len(frame_ids) != len(bound_frames) or len(set(frame_ids)) != len(frame_ids) or set(frame_ids) != set(bound_frames):
        raise ValueError("Report frame count differs from the bound evidence")
    for frame in report.get("frames", []):
        bound = bound_frames.get(frame.get("frame_id"))
        keys = ("timestamp_s", "intrinsics", "world_from_camera", "width", "height", "working_raster_sha256")
        if bound is None or any(frame.get(key) != bound.get(key) for key in keys):
            raise ValueError("Report frame calibration or pose differs from the bound evidence")
    ready = report.get("status") == "reconstructed" and report.get("quality", {}).get("measurement_eligible") is True
    return {"schema_version": "diamond-spatial-review/1",
            "attachment_role": "unsigned-derived-evidence",
            "binding": {"business_id": business_id, "job_id": job_id, "attempt_id": attempt_id},
            "analysis_id": report["analysis_id"], "evidence_sha256": digest,
            "report_sha256": hashlib.sha256(canonical_bytes(report)).hexdigest(),
            "model": deepcopy(report["model"]), "object_ids": list(selected),
            "suggested_action": "review" if ready else "retake",
            "review_required": True, "defect_decision": None,
            "signed_station_result": None,
            "note": "Preserve original capture bytes and the complete report. Host authorization and human disposition remain separate."}
