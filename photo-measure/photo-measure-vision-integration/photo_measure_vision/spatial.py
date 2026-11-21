"""Public local 3D scan API and evidence-preserving Vision Engine integration.

Ordinary video uses a verified marker plus image-matched camera calibration.
Native capture bundles may instead supply explicitly accepted metric AR poses.
Processing runs locally; no network, model download, or product disposition is
performed here. See docs/SPATIAL_HANDOFF.md for the capture and result contracts.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid
import platform

import numpy as np
from PIL import Image

from .pipeline import canonical_bytes, model_identity
from .spatial_assessment import associate_instances, measure_landmarks, compare_visible_geometry

SPATIAL_VERSION = "0.2.0"


def spatial_identity(provider_identity=None):
    import cv2
    import scipy
    import PIL
    if provider_identity is not None:
        model_identity(provider_identity)  # Validate the actual host identity.
    digest = hashlib.sha256()
    for name in ("spatial.py", "spatial_geometry.py", "spatial_reference.py",
                 "spatial_reconstruction.py", "spatial_assessment.py", "spatial_dense.py",
                 "spatial_capture.py", "images.py"):
        path = Path(__file__).with_name(name)
        if path.exists():
            digest.update(name.encode() + b"\0" + path.read_bytes())
    value = {"model_id": "diamond-calibrated-multiview", "version": SPATIAL_VERSION,
             "sha256": digest.hexdigest(), "kind": "source-implementation",
             "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "opencv": cv2.__version__,
                         "pillow": PIL.__version__}}
    if provider_identity is not None:
        value["instance_provider"] = deepcopy(provider_identity)
    return value


def _bounded_frames(frames):
    result = []
    for frame in frames:
        if len(result) == 30:
            raise ValueError("A spatial scan accepts at most 30 sampled frames")
        result.append(frame)
    return result


def _rgb(image):
    return image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image, "RGB")


def analyze_spatial_frames(frames, *, intrinsics=None, reference=None,
                           pose_source="reference", static_scene=False,
                           mask_provider=None, provider_identity=None,
                           foreground_baseline=False, detector_options=None,
                           comparable_coverage=False, relative_tolerance=.12,
                           landmark_recipes=None, dense=False,
                           media=None, synthetic=False):
    """Reconstruct a static scene, associate instances, and measure visible geometry.

    `mask_provider(PIL_RGB, context)` returns the same full-raster boolean mask
    list used by the companion 2D SDK. It may detect many objects in one call.
    Cross-frame IDs are inferred only from shared reconstructed feature tracks.
    `foreground_baseline` is an explicit, limited plain-background alternative.
    """
    for name, value in {"static_scene": static_scene, "dense": dense,
                        "synthetic": synthetic, "foreground_baseline": foreground_baseline,
                        "comparable_coverage": comparable_coverage}.items():
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if not static_scene:
        raise ValueError("Confirm a stationary scene with a moving camera before reconstructing")
    if (mask_provider is None) != (provider_identity is None):
        raise ValueError("A Vision mask provider and its verified model identity must be supplied together")
    if mask_provider is not None and foreground_baseline:
        raise ValueError("Choose the Vision provider or the foreground baseline")
    if pose_source not in {"reference", "native"}:
        raise ValueError("pose_source must be reference or native")
    if media is not None and not isinstance(media, dict):
        raise ValueError("media must be a source metadata object")
    started = time.monotonic()
    frames = _bounded_frames(frames)
    from .spatial_reconstruction import reconstruct_frames
    report = reconstruct_frames(frames, intrinsics, reference, pose_source=pose_source)
    report.update({"schema_version": "diamond-spatial/1", "kit_version": SPATIAL_VERSION,
                   "analysis_id": str(uuid.uuid4()),
                   "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                   "model": spatial_identity(provider_identity), "review_required": True,
                   "validation_status": "synthetic" if synthetic else "unvalidated",
                   "media": deepcopy(media or {"kind": "host-decoded-frame-sequence"}),
                   "objects": [], "measurements": [],
                   "assumptions": ["The scene and reference stay stationary while the camera moves.",
                                   "Intrinsics and distortion match each exact analyzed raster.",
                                   "Tracked points represent the same physical surface across views."],
                   "uncertainty_m": None})
    report.setdefault("warnings", []).extend([
        "Physical accuracy has not been established on representative phones or inspection parts.",
        "A point cloud represents observed surfaces. Hidden geometry, complete dimensions, and volume are not inferred.",
        "Small reprojection error alone does not establish physical measurement accuracy.",
    ])
    source_frames = {f["frame_index"]: f for f in frames}
    # The scene hash binds all calibration, pose, and image inputs, not just the
    # original clip. Native hashes are provenance assertions, not signatures.
    evidence_frames = []
    for output in report["frames"]:
        source = source_frames[output["frame_id"]]
        evidence_frames.append({"frame_id": output["frame_id"], "timestamp_s": source["timestamp_s"],
            "working_raster_sha256": output.get("working_raster_sha256") or hashlib.sha256(_rgb(source["image"]).tobytes()).hexdigest(),
            "source_sha256": source.get("source_sha256", source.get("sha256")), "intrinsics": output.get("intrinsics"),
            "world_from_camera": output.get("world_from_camera"),
            "width": output["width"], "height": output["height"]})
    evidence = {"media": report["media"], "frames": evidence_frames,
                "reference": deepcopy(reference), "pose_source": pose_source,
                "model": report["model"], "derived_evidence": True,
                "static_scene_asserted": True,
                "assessment_configuration": {"foreground_baseline": foreground_baseline,
                    "detector_options": detector_options, "comparable_coverage": comparable_coverage,
                    "relative_tolerance": relative_tolerance, "dense": dense,
                    "landmark_recipes": deepcopy(landmark_recipes)}}
    evidence["sha256"] = hashlib.sha256(canonical_bytes(evidence)).hexdigest()
    report["evidence"] = evidence
    masks_by_frame = {}
    eligible = report.get("status") == "reconstructed" and report.get("quality", {}).get("measurement_eligible") is True
    if eligible and (mask_provider is not None or foreground_baseline):
        from .images import _foreground_masks
        from .spatial_assessment import _validated_masks
        mask_budget = 0
        mask_evidence = []
        for frame_info in report["frames"]:
            if frame_info.get("world_from_camera") is None:
                continue
            frame = source_frames[frame_info["frame_id"]]
            image = _rgb(frame["image"])
            if mask_provider:
                context = {"mode": "spatial", "frame_id": frame_info["frame_id"],
                           "timestamp_s": frame_info["timestamp_s"],
                           "width": image.width, "height": image.height,
                           "working_raster_sha256": frame_info.get("working_raster_sha256"),
                           "world_from_camera": deepcopy(frame_info["world_from_camera"]),
                           "intrinsics": deepcopy(frame_info["intrinsics"])}
                masks_by_frame[frame_info["frame_id"]] = mask_provider(image.copy(), context)
            else:
                rgb = np.asarray(image).copy()
                corners = frame_info.get("reference_detection", {}).get("corners_px")
                if corners is not None:
                    import cv2
                    background = np.median(np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])), axis=0)
                    region = np.zeros(rgb.shape[:2], dtype=np.uint8)
                    cv2.fillConvexPoly(region, np.rint(corners).astype(np.int32), 255)
                    region = cv2.dilate(region, np.ones((5, 5), dtype=np.uint8))
                    rgb[region > 0] = background.astype(np.uint8)
                masks, warnings, usable = _foreground_masks(rgb, detector_options or {})
                report["warnings"].extend(warnings)
                if usable:
                    masks_by_frame[frame_info["frame_id"]] = masks
            if frame_info["frame_id"] in masks_by_frame:
                entries = _validated_masks(masks_by_frame[frame_info["frame_id"]], image.size)
                mask_budget += sum(entry["mask"].size for entry in entries)
                if mask_budget > 150_000_000:
                    raise ValueError("Instance masks exceed the 150-megapixel aggregate mask budget; sample fewer views or narrow the scene")
                masks_by_frame[frame_info["frame_id"]] = entries
                for entry in entries:
                    mask_evidence.append({"frame_id": frame_info["frame_id"],
                        "instance_id": entry["instance_id"], "family": entry["family"],
                        "width": image.width, "height": image.height,
                        "packed_mask_sha256": hashlib.sha256(np.packbits(entry["mask"], bitorder="big").tobytes()).hexdigest()})
        evidence["instance_masks"] = mask_evidence
        associated = associate_instances(report, masks_by_frame)
        report["objects"] = compare_visible_geometry(associated["objects"],
            comparable_coverage=comparable_coverage, relative_tolerance=relative_tolerance)
        report["instance_quality"] = associated["quality"]
        report["warnings"].extend(associated["warnings"])
    if eligible and landmark_recipes:
        report["measurements"] = measure_landmarks(report, landmark_recipes)
    elif landmark_recipes:
        report["warnings"].append("Landmark measurements withheld because reconstruction quality requires a retake.")
    if dense:
        from .spatial_dense import reconstruct_dense_pair
        posed = [f for f in report["frames"] if f.get("world_from_camera") is not None]
        report["dense"] = {"accepted": False, "reason": "insufficient_registered_views", "points": []}
        # Prefer a pair with a moderate baseline among already registered frames.
        # Dense stereo supplements the sparse scene; it cannot rescue invalid pose.
        if eligible and len(posed) >= 2:
            pairs = []
            for i, a in enumerate(posed):
                for b in posed[i+1:]:
                    baseline = float(np.linalg.norm(np.asarray(a["world_from_camera"])[:3, 3] - np.asarray(b["world_from_camera"])[:3, 3]))
                    if baseline > .01:
                        pairs.append((abs(baseline - .10), a, b))
            for _, a, b in sorted(pairs, key=lambda p: p[0])[:3]:
                first = {**a, "image": source_frames[a["frame_id"]]["image"]}
                second = {**b, "image": source_frames[b["frame_id"]]["image"]}
                candidate = reconstruct_dense_pair(first, second)
                report["dense"] = candidate
                if candidate.get("accepted"):
                    break
        report["warnings"].append("Dense stereo is a partial surface estimate from one pair; it is not a watertight mesh or a defect decision.")
    report["processing_seconds"] = round(time.monotonic() - started, 3)
    report["warnings"] = list(dict.fromkeys(report["warnings"]))
    evidence.pop("sha256", None)
    evidence["sha256"] = hashlib.sha256(canonical_bytes(evidence)).hexdigest()
    canonical_bytes(report)
    return report


def analyze_spatial_video(path, *, intrinsics, reference, **options):
    """Development import of an ordinary calibrated clip; FFmpeg is required.

    Intrinsics must match the orientation-normalized decoded working raster.
    The wrapper never guesses focal length from video size or a generic phone.
    """
    from .video import decode_video
    decoded = decode_video(path)
    return analyze_spatial_frames(decoded["frames"], intrinsics=intrinsics,
        reference=reference, media=decoded["metadata"], **options)


def analyze_spatial_capture(directory, *, accept_host_asserted_poses=False, **options):
    """Import an exact native capture bundle through its bounded validator.

    With a reference supplied, recover poses/scale from that marker and the
    captured intrinsics. Without one, use the host-asserted metric AR poses.
    The two scale sources are reported explicitly rather than silently fused.
    """
    from .spatial_capture import load_capture
    bundle = load_capture(directory, accept_host_asserted_poses=accept_host_asserted_poses)
    source = "reference" if options.get("reference") is not None else "native"
    return analyze_spatial_frames(bundle["frames"], pose_source=source,
        media=bundle["metadata"], **options)


def point_cloud_ply(report, *, include_dense=True):
    """Return a portable, plain ASCII PLY containing observed 3D samples."""
    points = list(report.get("points", []))
    if include_dense and report.get("dense", {}).get("accepted"):
        points += report["dense"]["points"]
    if len(points) > 40000:
        raise ValueError("Point cloud exceeds export budget")
    rows = []
    for point in points:
        xyz = np.asarray(point["point_world_m"], dtype=float)
        color = np.asarray(point.get("color_rgb", [102, 178, 158]), dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or color.shape != (3,) or not np.isfinite(color).all():
            raise ValueError("Point cloud contains invalid coordinates or color")
        color = np.clip(np.rint(color), 0, 255).astype(int)
        rows.append(" ".join([*(f"{v:.9g}" for v in xyz), *(str(v) for v in color)]))
    header = ["ply", "format ascii 1.0", "comment Diamond observed surface points in metres",
              f"element vertex {len(rows)}", "property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue", "end_header"]
    return ("\n".join(header + rows) + "\n").encode("ascii")
