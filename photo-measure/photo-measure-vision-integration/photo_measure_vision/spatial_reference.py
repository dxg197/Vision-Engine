"""Automatic metric reference detection for calibrated image sequences.

A marker is not a ruler until its printed black square has been measured. The
caller must explicitly verify that dimension. Marker coordinates use x right,
y up and z out of the printed face; camera coordinates use OpenCV x right,
y down and z forward. All returned transforms map camera points into the
fixed marker coordinate system, in metres.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from .spatial_geometry import camera_matrix, validate_intrinsics


DICTIONARIES = ("DICT_4X4_50", "DICT_4X4_100", "DICT_5X5_100",
                "DICT_6X6_250", "DICT_APRILTAG_36h11")


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("3D capture requires opencv-contrib-python-headless") from exc
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("3D reference detection requires an OpenCV build with aruco")
    return cv2


def validate_reference(reference: dict) -> dict:
    """Validate a reference whose physical side length was independently checked."""
    if not isinstance(reference, dict):
        raise ValueError("reference must be a dictionary")
    dictionary = reference.get("dictionary", "DICT_4X4_50")
    if dictionary not in DICTIONARIES:
        raise ValueError("unsupported reference dictionary")
    marker_id = reference.get("marker_id", 0)
    if type(marker_id) is not int or marker_id < 0:
        raise ValueError("marker_id must be a nonnegative integer")
    cv2 = _cv2()
    dictionary_object = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    if marker_id >= dictionary_object.bytesList.shape[0]:
        raise ValueError("marker_id is outside the selected dictionary")
    side = reference.get("side_length_m")
    if (isinstance(side, bool) or not isinstance(side, (int, float))
            or not math.isfinite(side) or not 0.005 <= side <= 10):
        raise ValueError("side_length_m must be a finite verified length from 0.005 to 10 metres")
    if reference.get("size_verified") is not True:
        raise ValueError("reference size_verified must be true after checking the printed black square")
    return {"dictionary": dictionary, "marker_id": marker_id,
            "side_length_m": float(side), "size_verified": True,
            "dimension_basis": "outer_edge_of_black_marker_square"}


def reference_object_points(side_length_m: float) -> np.ndarray:
    """Corner ordering required by OpenCV SOLVEPNP_IPPE_SQUARE."""
    half = float(side_length_m) / 2
    return np.array([[-half, half, 0], [half, half, 0],
                     [half, -half, 0], [-half, -half, 0]], dtype=np.float64)


def generate_marker(reference: dict, *, pixels: int = 800, margin: int = 100) -> Image.Image:
    """Make a printable raster; the caller must verify its physical printed size.

    ``pixels`` is the black marker square, excluding its white margin. File
    pixel size or printer DPI is deliberately not treated as verified scale.
    """
    spec = validate_reference(reference)
    if type(pixels) is not int or not 80 <= pixels <= 4000:
        raise ValueError("pixels must be an integer from 80 to 4000")
    if type(margin) is not int or not 10 <= margin <= 1000:
        raise ValueError("margin must be an integer from 10 to 1000")
    cv2 = _cv2()
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    square = cv2.aruco.generateImageMarker(dictionary, spec["marker_id"], pixels)
    output = np.full((pixels + 2 * margin, pixels + 2 * margin), 255, np.uint8)
    output[margin:margin + pixels, margin:margin + pixels] = square
    return Image.fromarray(output).convert("RGB")


def _rgb(image: Any) -> np.ndarray:
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    else:
        array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("reference image must be an RGB uint8 raster")
    if array.shape[0] < 32 or array.shape[1] < 32:
        raise ValueError("reference image is too small")
    return np.ascontiguousarray(array)


def detect_reference(image, intrinsics: dict, reference: dict, *,
                     max_reprojection_px: float = 2.0,
                     minimum_edge_px: float = 16.0) -> dict:
    """Find one verified marker and estimate its metric camera pose.

    A missing, duplicated, too small or substantially ambiguous reference does
    not produce a pose. ``status='found'`` is a geometric estimate, not proof
    that the physical marker size or the scene's rigidity was verified by the
    software. Distortion belongs to this exact raster and is applied by PnP.
    """
    cv2 = _cv2()
    spec = validate_reference(reference)
    rgb = _rgb(image)
    intrinsic = validate_intrinsics(intrinsics, (rgb.shape[1], rgb.shape[0]))
    if not math.isfinite(max_reprojection_px) or not 0 < max_reprojection_px <= 10:
        raise ValueError("max_reprojection_px must be from greater than zero to 10")
    if not math.isfinite(minimum_edge_px) or minimum_edge_px < 8:
        raise ValueError("minimum_edge_px must be at least 8")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    observed_ids = [] if ids is None else [int(value) for value in ids.reshape(-1)]
    result = {"status": "not_detected", "reason": "reference_not_visible",
              "reference": spec, "detected_ids": observed_ids,
              "world_from_camera": None, "corners_px": None,
              "reprojection_rmse_px": None,
              "coordinate_convention": "marker_x_right_y_up_z_out_camera_x_right_y_down_z_forward"}
    indices = [i for i, value in enumerate(observed_ids) if value == spec["marker_id"]]
    if not indices:
        return result
    if len(indices) > 1:
        result.update(status="rejected", reason="duplicate_reference_id")
        return result
    observed = np.asarray(corners[indices[0]], np.float64).reshape(4, 2)
    result["corners_px"] = observed.tolist()
    edge_lengths = np.linalg.norm(np.roll(observed, -1, axis=0) - observed, axis=1)
    result["minimum_edge_px"] = float(edge_lengths.min())
    if edge_lengths.min() < minimum_edge_px:
        result.update(status="rejected", reason="reference_too_small")
        return result
    matrix = camera_matrix(intrinsic)
    distortion = np.asarray(intrinsic.get("distortion", []), np.float64)
    distortion = distortion if distortion.size else None
    points = reference_object_points(spec["side_length_m"])
    candidates = cv2.solvePnPGeneric(points, observed, matrix, distortion,
                                     flags=cv2.SOLVEPNP_IPPE_SQUARE)
    poses = []
    if candidates[0]:
        for rvec, tvec in zip(candidates[1], candidates[2]):
            rotation, _ = cv2.Rodrigues(rvec)
            translated = (rotation @ points.T).T + tvec.reshape(3)
            if not np.isfinite(translated).all() or np.any(translated[:, 2] <= 0):
                continue
            # The printed face normal must point toward the viewing camera.
            if float(rotation[:, 2] @ tvec.reshape(3)) >= 0:
                continue
            projected, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
            error = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - observed) ** 2, axis=1))))
            transform = np.eye(4)
            transform[:3, :3] = rotation.T
            transform[:3, 3] = -rotation.T @ tvec.reshape(3)
            poses.append((error, rotation, transform))
    if not poses:
        result.update(status="rejected", reason="reference_pose_failed")
        return result
    poses.sort(key=lambda entry: entry[0])
    best_error, best_rotation, best_transform = poses[0]
    result["reprojection_rmse_px"] = best_error
    if best_error > max_reprojection_px:
        result.update(status="rejected", reason="reference_reprojection_error")
        return result
    ambiguous = False
    if len(poses) > 1:
        alternative_error, alternative_rotation, _ = poses[1]
        cosine = np.clip((np.trace(best_rotation.T @ alternative_rotation) - 1) / 2, -1, 1)
        difference_deg = float(np.degrees(np.arccos(cosine)))
        result["alternative_pose_rotation_difference_deg"] = difference_deg
        result["alternative_pose_reprojection_rmse_px"] = alternative_error
        ambiguous = difference_deg > 5 and alternative_error - best_error < 0.15
    if ambiguous:
        result.update(status="rejected", reason="reference_pose_ambiguous")
        return result
    result.update(status="found", reason="verified_size_marker_pose",
                  world_from_camera=best_transform.tolist(),
                  reference_range_m=float(np.linalg.norm(best_transform[:3, 3])),
                  scale_source="verified_marker_dimension")
    return result
