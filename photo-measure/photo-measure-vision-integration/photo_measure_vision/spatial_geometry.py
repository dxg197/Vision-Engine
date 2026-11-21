"""Calibrated multi-view geometry in metres, with explicit rejection outcomes.

Coordinates use column vectors and the OpenCV camera convention: x right,
y down, z forward. ``world_from_camera`` maps a camera-coordinate point into
one shared, metric world frame. It must come from calibrated reference pose
estimation or a separately validated pose provider; this module cannot infer
metric scale from arbitrary camera translations.

Lens coefficients follow OpenCV Brown/rational order ``k1,k2,p1,p2[,k3,
k4,k5,k6]``. Fisheye calibration is a different model and is rejected. Camera
parameters must describe the exact working raster; resize/rotation/cropping
cannot silently reuse an earlier calibration.

An accepted point passed geometric consistency checks. It has no claimed
physical accuracy or calibrated confidence interval. Sparse observed extents
do not establish an object's complete dimensions, surface area, or volume.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be a finite {'positive ' if positive else ''}number")
    return value


def validate_intrinsics(spec: dict, image_size: tuple[int, int] | None = None) -> dict:
    """Return validated intrinsics for the exact ``(width, height)`` raster.

    Unknown lens models and skew are rejected rather than interpreted as a
    different camera model. Additional descriptive/provenance fields are not
    copied into the numerical camera specification.
    """
    if not isinstance(spec, dict):
        raise ValueError("intrinsics must be an object")
    width, height = spec.get("width"), spec.get("height")
    if type(width) is not int or type(height) is not int or min(width, height) < 2:
        raise ValueError("intrinsics width and height must be integers >= 2")
    if max(width, height) > 100_000:
        raise ValueError("intrinsics raster dimensions are too large")
    if image_size is not None:
        try:
            matches = tuple(image_size) == (width, height)
        except TypeError:
            matches = False
        if not matches:
            raise ValueError("intrinsics dimensions must match the exact working raster")
    model = spec.get("distortion_model", "opencv")
    if model not in ("opencv", "brown-conrady", "pinhole"):
        raise ValueError("unsupported distortion model; expected OpenCV Brown/rational coefficients")
    if _number(spec.get("skew", 0.0), "skew") != 0.0:
        raise ValueError("nonzero camera skew is not supported")
    fx = _number(spec.get("fx"), "fx", positive=True)
    fy = _number(spec.get("fy"), "fy", positive=True)
    cx = _number(spec.get("cx"), "cx")
    cy = _number(spec.get("cy"), "cy")
    raw = spec.get("distortion", [])
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise ValueError("distortion must contain 0, 4, 5, or 8 coefficients")
    try:
        if len(raw) not in (0, 4, 5, 8):
            raise ValueError("distortion must contain 0, 4, 5, or 8 coefficients")
        distortion = [_number(value, "distortion coefficient") for value in raw]
    except TypeError as exc:
        raise ValueError("distortion must be a one-dimensional coefficient list") from exc
    if model == "pinhole" and any(value != 0 for value in distortion):
        raise ValueError("pinhole distortion model requires zero coefficients")
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "width": width, "height": height, "distortion": distortion}


def camera_matrix(spec: dict) -> np.ndarray:
    """Return the calibrated 3 by 3 camera matrix."""
    s = validate_intrinsics(spec)
    return np.array([[s["fx"], 0.0, s["cx"]],
                     [0.0, s["fy"], s["cy"]], [0.0, 0.0, 1.0]], dtype=float)


def validate_pose(T_world_from_camera: Any) -> np.ndarray:
    """Return a finite rigid 4 by 4 pose, rejecting scale, reflection and shear."""
    try:
        pose = np.asarray(T_world_from_camera, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("world_from_camera must be a finite 4 by 4 rigid transform") from exc
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("world_from_camera must be a finite 4 by 4 rigid transform")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError("world_from_camera must have homogeneous row [0,0,0,1]")
    rotation = pose[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or abs(np.linalg.det(rotation) - 1.0) > 1e-5):
        raise ValueError("world_from_camera rotation must be orthonormal and right handed")
    return pose.copy()


def _point(value: Any, name: str) -> np.ndarray:
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite xyz point") from exc
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"{name} must be a finite xyz point")
    return point


def _distort(normalized: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    x, y = normalized[..., 0], normalized[..., 1]
    k1, k2, p1, p2, k3, k4, k5, k6 = coefficients
    r2 = x * x + y * y
    r4, r6 = r2 * r2, r2 * r2 * r2
    denominator = 1 + k4*r2 + k5*r4 + k6*r6
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        radial = (1 + k1*r2 + k2*r4 + k3*r6) / denominator
        dx = x * radial + 2*p1*x*y + p2*(r2 + 2*x*x)
        dy = y * radial + p1*(r2 + 2*y*y) + 2*p2*x*y
    return np.stack([dx, dy], axis=-1)


def _prepare_observations(observations: list[dict]) -> list[dict]:
    if not isinstance(observations, (list, tuple)) or not 2 <= len(observations) <= 64:
        raise ValueError("a track needs between 2 and 64 observations")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Spatial reconstruction requires opencv-contrib-python-headless") from exc
    prepared, ids = [], set()
    for observation in observations:
        if not isinstance(observation, dict):
            raise ValueError("each observation must be an object")
        frame_id = observation.get("frame_id")
        if isinstance(frame_id, bool) or not isinstance(frame_id, (str, int)):
            raise ValueError("each observation needs a string or integer frame_id")
        if frame_id in ids:
            raise ValueError("a track may contain only one observation per frame")
        ids.add(frame_id)
        intrinsics = validate_intrinsics(observation.get("intrinsics"))
        pose = validate_pose(observation.get("world_from_camera"))
        try:
            pixel = np.asarray(observation.get("pixel"), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("pixel must be a finite xy point") from exc
        if pixel.shape != (2,) or not np.isfinite(pixel).all():
            raise ValueError("pixel must be a finite xy point")
        if not (0 <= pixel[0] < intrinsics["width"] and 0 <= pixel[1] < intrinsics["height"]):
            raise ValueError("observation pixel lies outside its calibrated raster")
        coefficients = np.zeros(8)
        coefficients[:len(intrinsics["distortion"])] = intrinsics["distortion"]
        matrix = camera_matrix(intrinsics)
        # Iterative inversion and a forward check reject a lens inverse that
        # did not converge. The ordinary five-iteration default is insufficient
        # for some otherwise valid radial calibrations.
        normalized = cv2.undistortPointsIter(
            pixel.reshape(1, 1, 2), matrix, coefficients, None, None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)
        ).reshape(2)
        roundtrip = _distort(normalized, coefficients)
        roundtrip = roundtrip * [intrinsics["fx"], intrinsics["fy"]] + [intrinsics["cx"], intrinsics["cy"]]
        if not np.isfinite(normalized).all() or np.linalg.norm(roundtrip-pixel) > 0.05:
            raise ValueError("lens undistortion did not converge at observation")
        ray_camera = np.r_[normalized, 1.0]
        ray_camera /= np.linalg.norm(ray_camera)
        ray_world = pose[:3, :3] @ ray_camera
        ray_world /= np.linalg.norm(ray_world)
        prepared.append({"frame_id": frame_id, "pixel": pixel,
                         "intrinsics": intrinsics, "coefficients": coefficients,
                         "rotation_cw": pose[:3, :3].T,
                         "center": pose[:3, 3], "ray": ray_world})
    return prepared


def _project(point: np.ndarray, observations: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pixels, depths, ranges = [], [], []
    for observation in observations:
        relative = point - observation["center"]
        camera = observation["rotation_cw"] @ relative
        depths.append(camera[2])
        ranges.append(np.linalg.norm(relative))
        if abs(camera[2]) < 1e-12:
            pixels.append([float("nan"), float("nan")])
            continue
        normalized = camera[:2] / camera[2]
        distorted = _distort(normalized, observation["coefficients"])
        intrinsics = observation["intrinsics"]
        pixels.append(distorted * [intrinsics["fx"], intrinsics["fy"]] +
                      [intrinsics["cx"], intrinsics["cy"]])
    return np.asarray(pixels), np.asarray(depths), np.asarray(ranges)


def _ray_intersection(observations: list[dict]) -> tuple[np.ndarray | None, float]:
    matrix, rhs = np.zeros((3, 3)), np.zeros(3)
    for observation in observations:
        normal = np.eye(3) - np.outer(observation["ray"], observation["ray"])
        matrix += normal
        rhs += normal @ observation["center"]
    condition = float(np.linalg.cond(matrix))
    if not math.isfinite(condition) or condition > 1e9:
        return None, condition
    try:
        point = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        return None, condition
    return point if np.isfinite(point).all() else None, condition


def _parallax(observations: list[dict], point: np.ndarray | None = None) -> float:
    rays = np.array([observation["ray"] if point is None else
                     point - observation["center"] for observation in observations])
    lengths = np.linalg.norm(rays, axis=1)
    if np.any(lengths <= 1e-12):
        return 0.0
    rays = rays / lengths[:, None]
    cosine = np.clip(rays @ rays.T, -1, 1)
    return float(np.degrees(np.arccos(np.min(cosine))))


def triangulate_track(observations: list[dict], min_parallax_deg: float = 1.0,
                      max_reprojection_px: float = 2.5, min_views: int = 2,
                      max_range_m: float = 1000.0) -> dict:
    """Triangulate a tracked point with a robust pixel-space refinement.

    Rejection is an ordinary outcome: ``accepted=False`` and a stable ``reason``
    are returned for invalid tracks and weak geometry. Numerical configuration
    errors raise ``ValueError``. Distinct frame IDs at the same camera centre do
    not provide a stereo baseline. Outlier pruning requires at least three
    retained views and a strict majority, avoiding a claim based on an arbitrary
    two-view subset of a conflicting longer track.

    ``observations`` in the result is the number of retained observations; their
    IDs are explicit. Reprojection error is a consistency statistic, not a
    calibrated bound on physical measurement error.
    """
    min_parallax_deg = _number(min_parallax_deg, "min_parallax_deg", positive=True)
    max_reprojection_px = _number(max_reprojection_px, "max_reprojection_px", positive=True)
    max_range_m = _number(max_range_m, "max_range_m", positive=True)
    if min_parallax_deg >= 90:
        raise ValueError("min_parallax_deg must be smaller than 90")
    if type(min_views) is not int or not 2 <= min_views <= 64:
        raise ValueError("min_views must be an integer between 2 and 64")
    count = len(observations) if isinstance(observations, (list, tuple)) else 0
    base = {"accepted": False, "point_world_m": None, "reason": None,
            "input_observations": count, "observations": 0,
            "observation_frame_ids": [], "rejected_frame_ids": [],
            "max_parallax_deg": None, "reprojection_rmse_px": None,
            "validation_status": "unvalidated", "uncertainty": "not_estimated"}

    def reject(reason: str, **details: Any) -> dict:
        return {**base, "reason": reason, **details}

    try:
        prepared = _prepare_observations(observations)
    except ValueError as exc:
        return reject("invalid_observations", detail=str(exc))
    if len(prepared) < min_views:
        return reject("insufficient_views")
    centers = np.array([o["center"] for o in prepared])
    baseline = float(np.max(np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)))
    if baseline <= 1e-6:
        return reject("no_translation", max_baseline_m=baseline)
    measured_parallax = _parallax(prepared)
    if measured_parallax < min_parallax_deg:
        return reject("insufficient_parallax", max_parallax_deg=measured_parallax,
                      max_baseline_m=baseline)
    observed_pixels = np.array([o["pixel"] for o in prepared])

    def assess(point: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        projected, depths, ranges = _project(point, prepared)
        errors = np.linalg.norm(projected - observed_pixels, axis=1)
        keep = (np.isfinite(errors) & (errors <= max_reprojection_px) &
                (depths > 1e-6) & (ranges <= max_range_m))
        return keep, errors, depths, ranges

    # The all-view solution is fast for ordinary clean tracks. Deterministic
    # two-view hypotheses are considered only when it lacks full consensus.
    point, condition = _ray_intersection(prepared)
    best = None
    if point is not None:
        keep, errors, _, _ = assess(point)
        best = (int(keep.sum()), float(np.median(errors[keep])) if keep.any() else math.inf,
                point, keep)
    if best is None or best[0] < len(prepared):
        pairs = list(itertools.combinations(range(len(prepared)), 2))
        # Wide view separation helps avoid unstable pair hypotheses. The cap
        # bounds per-track work even for a 64-frame imported track.
        pairs.sort(key=lambda ij: float(np.dot(prepared[ij[0]]["ray"], prepared[ij[1]]["ray"])))
        if len(pairs) > 128:
            positions = np.linspace(0, len(pairs)-1, 128, dtype=int)
            pairs = [pairs[position] for position in positions]
        for first, second in pairs:
            candidate, _ = _ray_intersection([prepared[first], prepared[second]])
            if candidate is None:
                continue
            keep, errors, _, _ = assess(candidate)
            score = (int(keep.sum()), float(np.median(errors[keep])) if keep.any() else math.inf)
            if best is None or score[0] > best[0] or (score[0] == best[0] and score[1] < best[1]):
                best = (*score, candidate, keep)
    if best is None:
        return reject("ill_conditioned_geometry", max_baseline_m=baseline)
    _, _, point, retained = best
    needed = min_views if retained.all() else max(min_views, 3, len(prepared)//2 + 1)
    if int(retained.sum()) < needed:
        _, errors, depths, ranges = assess(point)
        reason = "insufficient_consensus"
        if np.all(depths <= 1e-6):
            reason = "behind_camera"
        elif np.all(ranges > max_range_m):
            reason = "range_exceeded"
        return reject(reason, max_baseline_m=baseline,
                      candidate_inlier_count=int(retained.sum()))
    # Refine twice at most, in case a marginal view becomes an outlier after
    # optimizing the other views. Inliers are never manufactured by clipping
    # their residuals or changing their camera calibration.
    for _ in range(2):
        selected = [p for p, accepted in zip(prepared, retained) if accepted]
        target = np.array([o["pixel"] for o in selected])

        def residual(value: np.ndarray) -> np.ndarray:
            projected, _, _ = _project(value, selected)
            return np.nan_to_num((projected-target).ravel(), nan=1e9, posinf=1e9, neginf=-1e9)

        try:
            optimized = least_squares(residual, point, loss="soft_l1",
                                      f_scale=max_reprojection_px/2,
                                      x_scale="jac", max_nfev=80,
                                      ftol=1e-10, xtol=1e-10, gtol=1e-10)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return reject("optimization_failed")
        if not optimized.success or not np.isfinite(optimized.x).all():
            return reject("optimization_failed")
        point = optimized.x
        keep, errors, depths, ranges = assess(point)
        new_retained = retained & keep
        if np.array_equal(new_retained, retained):
            break
        retained = new_retained
        needed = max(min_views, 3, len(prepared)//2 + 1)
        if int(retained.sum()) < needed:
            return reject("insufficient_consensus", candidate_inlier_count=int(retained.sum()))
    selected = [p for p, accepted in zip(prepared, retained) if accepted]
    _, condition = _ray_intersection(selected)
    if not math.isfinite(condition) or condition > 1e9:
        return reject("ill_conditioned_geometry")
    parallax = _parallax(selected, point)
    if parallax < min_parallax_deg:
        return reject("insufficient_parallax", max_parallax_deg=parallax,
                      max_baseline_m=baseline)
    _, errors, depths, ranges = assess(point)
    kept_errors = errors[retained]
    if not np.isfinite(kept_errors).all() or np.any(kept_errors > max_reprojection_px):
        return reject("reprojection_error")
    kept_centers = np.array([o["center"] for o in selected])
    kept_baseline = float(np.max(np.linalg.norm(kept_centers[:, None, :] - kept_centers[None, :, :], axis=2)))
    return {**base, "accepted": True, "reason": "accepted",
            "point_world_m": point.tolist(), "observations": int(retained.sum()),
            "observation_frame_ids": [o["frame_id"] for o in selected],
            "rejected_frame_ids": [o["frame_id"] for o, keep in zip(prepared, retained) if not keep],
            "max_parallax_deg": parallax,
            "reprojection_rmse_px": float(np.sqrt(np.mean(kept_errors**2))),
            "max_reprojection_px": float(np.max(kept_errors)),
            "max_baseline_m": kept_baseline,
            "min_depth_m": float(np.min(depths[retained])),
            "max_range_m": float(np.max(ranges[retained])),
            "ray_condition_number": condition}


def measure_segment(a: Any, b: Any) -> float:
    """Return the distance in metres between two explicit metric landmarks."""
    distance = float(np.linalg.norm(_point(b, "b") - _point(a, "a")))
    if not math.isfinite(distance):
        raise ValueError("segment distance is nonfinite")
    return distance


def observed_extents(points: Any, axes_world: Any | None = None) -> dict:
    """Report sparse observed bounds in chosen axes, never full object size.

    ``axes_world`` columns are orthonormal axis directions in the world frame.
    The default uses world axes so independently reconstructed objects are not
    silently compared in inconsistent PCA coordinate systems. Points must be
    assigned to the intended physical object before this function is called.
    """
    try:
        cloud = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("points must be a finite N by 3 array") from exc
    if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 2 or not np.isfinite(cloud).all():
        raise ValueError("points must be a finite N by 3 array with at least two points")
    axes = np.eye(3) if axes_world is None else np.asarray(axes_world, dtype=float)
    if (axes.shape != (3, 3) or not np.isfinite(axes).all() or
            not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6, rtol=0) or
            abs(np.linalg.det(axes)-1) > 1e-6):
        raise ValueError("axes_world must contain orthonormal right-handed axis columns")
    coordinates = cloud @ axes
    minimum, maximum = coordinates.min(axis=0), coordinates.max(axis=0)
    extent = maximum-minimum
    if not np.isfinite(extent).all():
        raise ValueError("observed extent is nonfinite")
    return {"point_count": len(cloud), "axes_world": axes.tolist(),
            "observed_bounds": {"min_m": minimum.tolist(), "max_m": maximum.tolist()},
            "observed_extent_m": extent.tolist(),
            "centroid_world_m": cloud.mean(axis=0).tolist(),
            "observed_diagonal_m": float(np.linalg.norm(extent)),
            "extent_semantics": "observed_surface_extent", "coverage": "partial_unknown",
            "validation_status": "unvalidated", "review_required": True,
            "warnings": ["Sparse visible points do not establish complete object dimensions or volume.",
                         "Occluded, untextured, and untracked surfaces may extend beyond these bounds."]}
