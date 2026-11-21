"""In-process multi-object measurement, peer comparison, and reference inspection.

The included detector is a controlled-scene baseline. A host can provide actual
Vision Engine instance masks through a callable without changing result semantics.
Nothing in this module signs a Station result or authorizes a disposition.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Callable, Iterable, Mapping
import uuid

from PIL import Image

from .comparison import compare_objects
from .images import load_image, extract_observations
from .references import inspect_objects
from .tracking import TrackManager

VERSION = "0.1.0"
SCHEMA = "photo-measure-vision/1"
MODES = {"measure", "compare", "inspect"}
MAX_FRAMES = 30
MAX_DURATION_S = 15.0
RISK_ORDER = {"measured": 0, "pixel-measured": 0, "peer-consistent": 1,
              "reference-consistent": 1, "unassessed": 2, "ambiguous": 3,
              "different": 4, "suspected-difference": 4, "outside-spec-estimate": 5}


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def model_identity(provider_identity=None):
    """Bind reports to this source implementation, not an invented trained model."""
    names = ("geometry.py", "images.py", "comparison.py", "references.py",
             "tracking.py", "pipeline.py")
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode() + b"\0")
        digest.update(Path(__file__).with_name(name).read_bytes())
    result = {"model_id": "photo-measure-controlled-scene-baseline", "version": VERSION,
              "sha256": digest.hexdigest(), "kind": "source-implementation"}
    if provider_identity is not None:
        if not isinstance(provider_identity, dict):
            raise ValueError("provider_identity must be a dictionary")
        for key in ("model_id", "version", "sha256"):
            if not isinstance(provider_identity.get(key), str) or not provider_identity[key]:
                raise ValueError("Vision provider identity requires model_id, version, sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", provider_identity["sha256"]):
            raise ValueError("Vision provider sha256 must be a lowercase SHA256")
        result["instance_provider"] = deepcopy(provider_identity)
    return result


def _validate_mode(mode, bank):
    if mode not in MODES:
        raise ValueError("mode must be measure, compare, or inspect")
    if mode == "inspect" and bank is None:
        raise ValueError("Inspect requires an explicitly approved reference bank")


def _finish(report):
    report["warnings"] = list(dict.fromkeys(report.get("warnings", [])))
    # Ensure a provider or dependency cannot accidentally emit NaN in a JSON report.
    canonical_bytes(report)
    return report


def _base(mode, media, provider_identity, synthetic):
    if type(synthetic) is not bool:
        raise ValueError("synthetic must be a boolean")
    return {"schema_version": SCHEMA, "kit_version": VERSION,
            "analysis_id": str(uuid.uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "mode": mode, "media": media,
            "model": model_identity(provider_identity),
            "review_required": True,
            "validation_status": "synthetic" if synthetic else "unvalidated",
            "warnings": ["Physical accuracy and detection thresholds have not been field validated.",
                         "A visual difference is a review candidate, not a defect decision."],
            "assumptions": [], "objects": [], "summary": {}, "quality": {}}


def _provenance(provider_identity, options):
    options = options or {}
    if not isinstance(options, dict):
        raise ValueError("options must be a dictionary")
    return {"model": model_identity(provider_identity),
            "detector_options": ({"provider_masks": True} if provider_identity is not None else
                {"background_threshold": float(options.get("background_threshold", 45)),
                 "min_area_px": int(options.get("min_area_px", 100)),
                 "max_objects": int(options.get("max_objects", 30))})}


def _scene(image, *, mode, calibration, masks, options, comparable_pose, bank, provenance):
    extracted = extract_observations(image, calibration=calibration, masks=masks, options=options)
    objects = deepcopy(extracted["objects"])
    exclude_ids = (options or {}).get("exclude_ids", [])
    if not isinstance(exclude_ids, list) or any(not isinstance(v, str) for v in exclude_ids):
        raise ValueError("exclude_ids must be a list of instance IDs from this exact scene")
    excluded = set(exclude_ids)
    unknown = excluded - {o["instance_id"] for o in objects}
    if unknown:
        raise ValueError("exclude_ids includes IDs absent from this exact scene")
    objects = [o for o in objects if o["instance_id"] not in excluded]
    for obj in objects:
        obj["feature_provenance"] = deepcopy(provenance)
    if mode == "compare":
        assessed = compare_objects(objects, comparable_pose=comparable_pose)
    elif mode == "inspect":
        if not bank.get("feature_provenance"):
            raise ValueError("Pipeline inspection requires a bank bound to its feature source and detector settings; enroll from a current report")
        assessed = inspect_objects(objects, bank, comparable_pose=comparable_pose)
    else:
        by_id = {}
        for obj in objects:
            usable = obj.get("quality", {}).get("usable", False)
            metric = "width_m" in obj.get("metrics", {})
            by_id[obj["instance_id"]] = {
                "status": ("measured" if metric else "pixel-measured") if usable else "unassessed",
                "review_required": True,
                "reasons": list(obj.get("quality", {}).get("reasons", []))}
        assessed = {"by_id": by_id, "summary": {}, "warnings": []}
    for obj in objects:
        obj["assessment"] = assessed["by_id"][obj["instance_id"]]
    counts = {}
    for obj in objects:
        status = obj["assessment"]["status"]
        counts[status] = counts.get(status, 0) + 1
    quality = deepcopy(extracted.get("quality", {}))
    quality["detected_objects"] = len(extracted["objects"])
    quality["usable_objects"] = sum(bool(o.get("quality", {}).get("usable")) for o in objects)
    quality["total_objects"] = len(objects)
    quality["usable"] = quality["usable_objects"] > 0
    if not objects:
        quality["reasons"] = list(quality.get("reasons", [])) + ["No included objects remain for analysis."]
    return {"objects": objects,
            "summary": {"object_count": len(objects), "status_counts": counts,
                        "review_required": True},
            "quality": quality,
            "warnings": extracted.get("warnings", []) + assessed.get("warnings", [])}


def analyze_image(data: bytes, *, mode="compare", calibration=None, mask_provider: Callable | None=None,
                  provider_identity=None, options=None, comparable_pose=False, bank=None, synthetic=False):
    """Analyze retained original bytes. A provider receives an oriented RGB PIL copy.

    `mask_provider(image, context)` returns a list of full-raster bool instance
    masks. Context contains media metadata, exact working size, mode, and source
    hash. The caller owns model loading, permissions, and inference scheduling.
    """
    _validate_mode(mode, bank)
    if mask_provider is not None and provider_identity is None:
        raise ValueError("A mask provider requires its actual model identity")
    if provider_identity is not None and mask_provider is None:
        raise ValueError("provider_identity requires an actual mask provider")
    if type(comparable_pose) is not bool:
        raise ValueError("comparable_pose must be a boolean")
    image, metadata = load_image(data)
    media = {**metadata, "kind": "image", "sha256": hashlib.sha256(data).hexdigest(),
             "width": image.width, "height": image.height, "orientation_normalized": True,
             "evidence_role": "original-bytes-retained-by-caller"}
    masks = mask_provider(image.copy(), {**deepcopy(media), "mode": mode}) if mask_provider else None
    if mask_provider is not None and not isinstance(masks, list):
        raise ValueError("Mask provider must return a list of full-raster instance masks")
    scene = _scene(image, mode=mode, calibration=calibration, masks=masks, options=options,
                   comparable_pose=comparable_pose, bank=bank, provenance=_provenance(provider_identity, options))
    # Reference enrollment retains exact source evidence independently of the
    # shared feature-pipeline provenance. New images must match the pipeline,
    # not the original reference image's hash.
    source_evidence = {"kind": "original-still-with-derived-working-raster",
                       "original_sha256": media["sha256"],
                       "working_raster_sha256": media["working_raster_sha256"],
                       "width": image.width, "height": image.height,
                       "orientation_normalized": True}
    if calibration is not None:
        source_evidence["calibration"] = {**deepcopy(calibration), "verified": False}
    for obj in scene["objects"]:
        obj["evidence"] = deepcopy(source_evidence)
    report = _base(mode, media, provider_identity, synthetic)
    report.update({key: scene[key] for key in ("objects", "summary", "quality")})
    report["warnings"] += scene["warnings"]
    report["assumptions"] = ["Objects are separated and visible in the selected view."]
    if comparable_pose:
        report["assumptions"].append("Operator asserted comparable part family, scale, pose, and lighting.")
    if calibration is not None:
        report["calibration"] = {**deepcopy(calibration), "verified": False}
        report["assumptions"].append("Reference and measured silhouette lie on the same physical plane.")
    else:
        report["warnings"].append("No metric calibration: dimensions are pixels, not millimeters.")
    if bank is not None:
        report["reference_bank"] = {k: bank[k] for k in ("bank_id", "bank_sha256", "version", "schema_version") if k in bank}
    return _finish(report)


def analyze_frames(frames: Iterable[dict], *, mode="compare", calibrations: Mapping | None=None,
                   mask_provider=None, provider_identity=None, options=None, comparable_pose=False,
                   bank=None, media=None, synthetic=False):
    """Production entry point for bounded, host-decoded, orientation-normalized frames.

    Each frame has image (RGB PIL), timestamp_s, frame_index, and
    orientation_normalized=True. Calibrations are keyed by exact frame_index;
    a photo homography is NEVER implicitly reused on a moving-camera video.
    Repeated observations do not increase confidence or enroll duplicate parts.
    """
    _validate_mode(mode, bank)
    if mask_provider is not None and provider_identity is None:
        raise ValueError("A mask provider requires its actual model identity")
    if provider_identity is not None and mask_provider is None:
        raise ValueError("provider_identity requires an actual mask provider")
    if type(comparable_pose) is not bool:
        raise ValueError("comparable_pose must be a boolean")
    if calibrations is not None and not isinstance(calibrations, Mapping):
        raise ValueError("calibrations must map frame_index to that frame's calibration")
    calibrations = dict(calibrations or {})
    if any(type(k) is not int or k < 0 for k in calibrations):
        raise ValueError("calibration keys must be nonnegative integer frame indices")
    tracker = TrackManager()
    report = _base(mode, deepcopy(media or {"kind": "decoded-frames"}), provider_identity, synthetic)
    report["media"]["evidence_role"] = "derived-video-frames"
    report["frames"] = []
    report["tracks"] = []
    representatives = {}
    frame_indices = set()
    previous_time = -1.0
    first_time = None
    missing_calibration = 0
    untracked_observations = 0
    total_pixels = 0
    digest = hashlib.sha256()
    for count, frame in enumerate(frames):
        if count >= MAX_FRAMES:
            raise ValueError("At most 30 sampled frames are accepted")
        if not isinstance(frame, dict) or frame.get("orientation_normalized") is not True:
            raise ValueError("Each decoded frame must assert orientation_normalized=True")
        image = frame.get("image")
        index = frame.get("frame_index")
        timestamp = frame.get("timestamp_s")
        if not isinstance(image, Image.Image) or image.mode != "RGB":
            raise ValueError("Each decoded frame must contain an RGB PIL image")
        if max(image.size) > 1600 or min(image.size) < 8:
            raise ValueError("Decoded frames must be 8 to 1600 pixels on each side")
        total_pixels += image.width * image.height
        if total_pixels > 50_000_000:
            raise ValueError("Decoded frame batch exceeds 50 megapixels")
        if type(index) is not int or index < 0 or index in frame_indices:
            raise ValueError("frame_index must be a unique nonnegative integer")
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        if timestamp < 0 or timestamp <= previous_time:
            raise ValueError("Frame timestamps must be nonnegative and strictly increasing")
        if first_time is None:
            first_time = float(timestamp)
        if timestamp - first_time > MAX_DURATION_S:
            raise ValueError("Decoded frame span must be at most 15 seconds")
        previous_time = float(timestamp)
        frame_indices.add(index)
        pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
        source = {"frame_index": index, "timestamp_s": float(timestamp), "width": image.width,
                  "height": image.height, "orientation_normalized": True,
                  "rgb_sha256": pixel_sha, "evidence_role": "derived-video-frame"}
        digest.update(canonical_bytes(source))
        masks = mask_provider(image.copy(), {**deepcopy(source), "mode": mode}) if mask_provider else None
        if mask_provider is not None and not isinstance(masks, list):
            raise ValueError("Mask provider must return a list of full-raster instance masks")
        calibration = calibrations.get(index)
        if calibration is None:
            missing_calibration += 1
        scene = _scene(image, mode=mode, calibration=calibration, masks=masks, options=options,
                       comparable_pose=comparable_pose, bank=bank, provenance=_provenance(provider_identity, options))
        source_evidence = {"kind": "derived-video-frame", "frame_index": index,
                           "timestamp_s": float(timestamp), "working_raster_sha256": pixel_sha,
                           "width": image.width, "height": image.height, "orientation_normalized": True}
        if report["media"].get("sha256"):
            source_evidence["parent_media_sha256"] = report["media"]["sha256"]
        if calibration is not None:
            source_evidence["calibration"] = {**deepcopy(calibration), "verified": False}
        for obj in scene["objects"]:
            obj["evidence"] = deepcopy(source_evidence)
        tracked = tracker.update(scene["objects"], timestamp)
        scene["objects"] = tracked["objects"]
        report["warnings"] += scene["warnings"] + tracked["warnings"]
        entry = {**source, **scene}
        if calibration is not None:
            entry["calibration"] = {**deepcopy(calibration), "verified": False}
        report["frames"].append(entry)
        for obj in tracked["objects"]:
            tid = obj["track_id"]
            if tid is None:
                # Preserve unusable observations in their exact frame, without
                # merging them into a fictitious shared physical identity.
                untracked_observations += 1
                continue
            observation = {**deepcopy(obj), "source_instance_id": obj["instance_id"],
                           "instance_id": tid, "frame_index": index, "timestamp_s": float(timestamp)}
            prior = representatives.get(tid)
            if prior is None:
                representatives[tid] = {"object": observation, "observations": 1,
                                        "first_seen_s": float(timestamp), "last_seen_s": float(timestamp)}
            else:
                prior["observations"] += 1
                prior["last_seen_s"] = float(timestamp)
                # Select an actual observed frame, never an averaged/fabricated measurement.
                new_risk = RISK_ORDER.get(observation["assessment"]["status"], 9)
                old_risk = RISK_ORDER.get(prior["object"]["assessment"]["status"], 9)
                prefer_metric = (new_risk == old_risk and "width_m" in observation["metrics"]
                                 and "width_m" not in prior["object"]["metrics"])
                if new_risk > old_risk or prefer_metric:
                    prior["object"] = observation
    if not frame_indices:
        raise ValueError("At least one decoded frame is required")
    if set(calibrations) - frame_indices:
        raise ValueError("Calibration supplied for a frame not present in this batch")
    for tid, value in representatives.items():
        report["objects"].append(value["object"])
        report["tracks"].append({"track_id": tid, "observations": value["observations"],
                                 "first_seen_s": value["first_seen_s"], "last_seen_s": value["last_seen_s"],
                                 "identity_status": "provisional", "independent_evidence_count": 1})
    counts = {}
    for obj in report["objects"]:
        status = obj["assessment"]["status"]
        counts[status] = counts.get(status, 0) + 1
    report["summary"] = {"frame_count": len(frame_indices), "provisional_track_count": len(representatives),
                         "untracked_observation_count": untracked_observations,
                         "status_counts": counts, "review_required": True,
                         "physical_item_count_verified": False}
    report["quality"] = {"usable": any(o.get("quality", {}).get("usable") for o in report["objects"]),
                         "reasons": [], "identity_verified": False}
    report["media"]["sample_batch_sha256"] = digest.hexdigest()
    report["warnings"] += ["Track IDs are provisional visual continuity, not verified physical identities.",
                            "Repeated video frames are correlated; no confidence gain is inferred.",
                            "Sampled frames are derived evidence and cannot fill Station original-image evidence slots."]
    if missing_calibration:
        report["warnings"].append(f"{missing_calibration} sampled frame(s) have no per-frame metric calibration; their dimensions remain pixels.")
    report["assumptions"] = ["Host supplied correctly oriented decoded frames in time order."]
    if comparable_pose:
        report["assumptions"].append("Operator asserted comparable part family, scale, pose, and lighting in each frame.")
    return _finish(report)


def analyze_video(path, **kwargs):
    """Development convenience wrapper. Desktop production should call analyze_frames."""
    from .video import decode_video
    decoded = decode_video(path)
    return analyze_frames(decoded["frames"], media={**decoded["metadata"], "kind": "video"}, **kwargs)
