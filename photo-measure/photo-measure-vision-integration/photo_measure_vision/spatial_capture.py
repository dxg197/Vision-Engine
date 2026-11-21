"""Strict import of a bounded native AR camera capture directory.

The manifest binds image bytes and preserves calibration/pose provenance. It is
not a signature and cannot prove that poses came from a phone. A caller must
explicitly accept that provenance before requesting the native metric path.
No ZIP extraction, file URL resolution, or arbitrary path access is performed.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any

import numpy as np
from PIL import Image

SCHEMA_VERSION = "diamond-spatial-capture/1"
MAX_FRAMES = 30
MAX_DURATION_S = 15.0
MAX_SIDE = 1600
MAX_PIXELS = 50_000_000
MAX_IMAGE_BYTES = 12_000_000
MAX_TOTAL_BYTES = 240_000_000
MAX_MANIFEST_BYTES = 512_000
_IMAGE_NAME = re.compile(r"frame_[0-9]{4}\.(?:jpg|png)\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_SESSION = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _read_regular(path: Path, limit: int) -> bytes:
    """Reject links/devices and bind inspection and reads to the opened file."""
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode):
        raise ValueError(f"Capture entry must be a regular file: {path.name}")
    if before.st_size <= 0 or before.st_size > limit:
        raise ValueError(f"Capture entry exceeds byte limit: {path.name}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ValueError("Capture entry changed during import")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(limit + 1)
        after = os.fstat(fd)
        if len(data) > limit or len(data) != opened.st_size or after.st_size != opened.st_size:
            raise ValueError("Capture entry changed size during import")
        return data
    finally:
        os.close(fd)


def _intrinsics(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ValueError("intrinsics must be an object")
    width = _integer(value.get("width"), "intrinsics.width", 1, MAX_SIDE)
    height = _integer(value.get("height"), "intrinsics.height", 1, MAX_SIDE)
    result = {key: _number(value.get(key), f"intrinsics.{key}") for key in ("fx", "fy", "cx", "cy")}
    if result["fx"] <= 0 or result["fy"] <= 0:
        raise ValueError("Focal lengths must be positive")
    # A crop can legitimately place the principal point outside its raster.
    if max(abs(result["cx"]), abs(result["cy"]), result["fx"], result["fy"]) > 100_000:
        raise ValueError("Camera intrinsics exceed supported bounds")
    distortion = value.get("distortion")
    if not isinstance(distortion, list) or len(distortion) not in (0, 4, 5, 8):
        raise ValueError("distortion must contain 0, 4, 5, or 8 OpenCV coefficients")
    result.update(width=width, height=height, distortion=[_number(x, "distortion") for x in distortion])
    return result


def _pose(value: Any) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != 4 or any(not isinstance(row, list) or len(row) != 4 for row in value):
        raise ValueError("world_from_camera must be a 4 by 4 matrix")
    matrix = np.asarray([[_number(x, "pose") for x in row] for row in value], dtype=np.float64)
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7, rtol=0):
        raise ValueError("Pose homogeneous row is invalid")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0) or abs(np.linalg.det(rotation) - 1) > 1e-5:
        raise ValueError("Pose rotation must be a proper orthonormal rotation")
    if np.linalg.norm(matrix[:3, 3]) > 10_000:
        raise ValueError("Pose translation exceeds supported local-world bounds")
    return matrix.tolist()


def load_capture(directory: str | os.PathLike, *, accept_host_asserted_poses: bool = False) -> dict:
    """Load ``manifest.json`` and its listed JPEG/PNG frames.

    ``accept_host_asserted_poses=True`` is an explicit caller assertion about
    the source of the native pose metadata. It is not an accuracy certification.
    The returned frames are ready for ``reconstruct_frames(...,
    pose_source='native')`` and retain a single session/world identifier.
    A validated image hash does not authenticate or validate the manifest.
    """
    if accept_host_asserted_poses is not True:
        raise ValueError("Native camera poses are host-asserted. Set accept_host_asserted_poses=True only after the host accepts this capture's provenance.")
    root = Path(directory).absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Capture directory must be a real directory")
    # The capture directory itself must not be a link (checked above) and its
    # files are opened without following links (_read_regular). Ancestors are
    # resolved instead of refused: system folders such as macOS/iOS /var and
    # /tmp are links to /private/..., so refusing them rejected every capture
    # in a temporary or app-container directory.
    root = root.resolve(strict=True)
    raw = _read_regular(root / "manifest.json", MAX_MANIFEST_BYTES)
    manifest = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid JSON number: {value}")))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported spatial capture schema")
    session = manifest.get("session_id")
    if not isinstance(session, str) or not _SESSION.fullmatch(session):
        raise ValueError("Invalid capture session_id")
    if manifest.get("pose_source") not in ("arkit", "arcore"):
        raise ValueError("Capture pose_source must be arkit or arcore")
    if manifest.get("units") != "m" or manifest.get("coordinate_convention") != "opencv_camera_to_world":
        raise ValueError("Expected metre units and OpenCV camera-to-world poses")
    if manifest.get("raster_orientation") != "native_camera_pixels":
        raise ValueError("Native camera raster orientation must be explicit")
    if manifest.get("accuracy_validated") is not False:
        raise ValueError("This capture contract cannot certify physical accuracy")
    entries = manifest.get("frames")
    if not isinstance(entries, list) or not 3 <= len(entries) <= MAX_FRAMES:
        raise ValueError("A spatial capture must contain between 3 and 30 frames")
    frames = []
    names: set[str] = set()
    indices: set[int] = set()
    total_bytes = 0
    total_pixels = 0
    first_timestamp = None
    last_timestamp = -math.inf
    last_index = -1
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Frame entries must be objects")
        name = entry.get("file")
        if not isinstance(name, str) or not _IMAGE_NAME.fullmatch(name) or name in names:
            raise ValueError("Frame filenames must be unique frame_0000.jpg/png basenames")
        names.add(name)
        index = _integer(entry.get("frame_index"), "frame_index", 0, 1_000_000)
        if index in indices or index <= last_index:
            raise ValueError("Frame indices must be unique and strictly increasing")
        indices.add(index)
        last_index = index
        timestamp = _number(entry.get("timestamp_s"), "timestamp_s")
        if timestamp < 0 or timestamp <= last_timestamp:
            raise ValueError("Frame timestamps must be nonnegative and strictly increasing")
        if first_timestamp is None:
            first_timestamp = timestamp
        if timestamp - first_timestamp > MAX_DURATION_S + 1e-6:
            raise ValueError("Capture duration exceeds 15 seconds")
        last_timestamp = timestamp
        if entry.get("orientation_normalized") is not True or entry.get("tracking_state") != "normal":
            raise ValueError("Every frame must have normal tracking and an explicit normalized raster")
        expected_hash = entry.get("sha256")
        if not isinstance(expected_hash, str) or not _SHA256.fullmatch(expected_hash):
            raise ValueError("Frame sha256 must be a lowercase SHA256 hex digest")
        intrinsics = _intrinsics(entry.get("intrinsics"))
        pose = _pose(entry.get("world_from_camera"))
        data = _read_regular(root / name, MAX_IMAGE_BYTES)
        total_bytes += len(data)
        if total_bytes > MAX_TOTAL_BYTES:
            raise ValueError("Capture exceeds aggregate byte budget")
        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise ValueError(f"Frame byte hash mismatch: {name}")
        with Image.open(io.BytesIO(data)) as image:
            expected_format = "JPEG" if name.endswith(".jpg") else "PNG"
            if image.format != expected_format or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Frame extension/format mismatch or animated image")
            if image.size != (intrinsics["width"], intrinsics["height"]):
                raise ValueError("Intrinsics dimensions must match the exact saved image raster")
            if image.getexif().get(274, 1) != 1:
                raise ValueError("Native capture frames cannot require an EXIF orientation transform")
            if image.mode not in ("RGB", "L"):
                raise ValueError("Native capture frames must contain opaque RGB or grayscale pixels")
            total_pixels += image.width * image.height
            if total_pixels > MAX_PIXELS:
                raise ValueError("Capture exceeds aggregate pixel budget")
            rgb = image.convert("RGB").copy()
        frames.append({
            "image": rgb, "frame_index": index, "timestamp_s": timestamp,
            "orientation_normalized": True, "intrinsics": intrinsics,
            "world_from_camera": pose, "pose_units": "m", "world_id": session,
            "tracking_state": "normal", "pose_source": manifest["pose_source"],
            "source_sha256": expected_hash,
            "working_raster_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        })
    return {"frames": frames, "metadata": {
        "schema_version": SCHEMA_VERSION, "session_id": session,
        "pose_source": manifest["pose_source"], "pose_units": "m",
        "coordinate_convention": "opencv_camera_to_world",
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "frame_count": len(frames), "total_pixels": total_pixels,
        "duration_s": last_timestamp - first_timestamp,
        "accuracy_validated": False,
        "provenance": "host_asserted_native_camera_poses",
        "reference_scale_checked": False,
        "warnings": [
            "Image hashes bind bytes but do not authenticate camera poses or the manifest.",
            "Native metric scale and residual distortion require device validation; a known reference can check scale.",
            "A normal tracking state does not establish full scene coverage or defect detection accuracy.",
        ],
    }}
