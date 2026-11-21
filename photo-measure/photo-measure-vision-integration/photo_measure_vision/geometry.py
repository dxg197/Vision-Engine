"""Planar measurements in the exact, orientation-normalized working raster.

This is metrology geometry, not a learned estimate of scale. All measurements
are unvalidated until the host establishes a calibration and uncertainty budget.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, QhullError


@dataclass(frozen=True)
class PlanarCalibration:
    homography: np.ndarray
    image_width: int
    image_height: int
    reference_area_px2: float


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def calibrate_rectangle(spec: dict, image_size: tuple[int, int]) -> PlanarCalibration:
    """Validate a known planar rectangle and solve a pixel-to-meter homography.

    Corners follow the physical rectangle perimeter TL, TR, BR, BL. The caller
    must assert that all measured silhouettes lie on the reference plane.
    """
    if not isinstance(spec, dict):
        raise ValueError("calibration must be an object")
    width, height = image_size
    if (type(spec.get("image_width")) is not int or
            type(spec.get("image_height")) is not int or
            (spec["image_width"], spec["image_height"]) != image_size):
        raise ValueError("calibration dimensions must match the exact working raster")
    if spec.get("coplanar_asserted") is not True:
        raise ValueError("metric measurement requires coplanar_asserted=true")
    width_m = _positive_number(spec.get("width_m"), "width_m")
    height_m = _positive_number(spec.get("height_m"), "height_m")
    try:
        points = np.asarray(spec.get("corners_px"), dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("corners_px must contain four finite xy points") from exc
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("corners_px must contain four finite xy points")
    if np.any(points < 0) or np.any(points[:, 0] > width) or np.any(points[:, 1] > height):
        raise ValueError("reference corners are outside the working raster")
    edges = np.roll(points, -1, axis=0) - points
    next_edges = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    if not np.all(cross > 1e-5):
        raise ValueError("reference must be a convex TL TR BR BL quadrilateral")
    area = float(abs(np.sum(points[:, 0] * np.roll(points[:, 1], -1) -
                            points[:, 1] * np.roll(points[:, 0], -1))) / 2)
    if area < 16 or np.min(np.linalg.norm(edges, axis=1)) < 2:
        raise ValueError("reference is too small or degenerate")
    source = points / np.array([width, height], dtype=float)
    target = np.array([[0, 0], [width_m, 0], [width_m, height_m], [0, height_m]])
    rows, rhs = [], []
    for (x, y), (u, v) in zip(source, target):
        rows.extend(([x, y, 1, 0, 0, 0, -u*x, -u*y],
                     [0, 0, 0, x, y, 1, -v*x, -v*y]))
        rhs.extend((u, v))
    system = np.asarray(rows, dtype=float)
    if np.linalg.cond(system) > 1e10:
        raise ValueError("reference is numerically ill-conditioned")
    try:
        h = np.r_[np.linalg.solve(system, np.asarray(rhs)), 1].reshape(3, 3)
    except np.linalg.LinAlgError as exc:
        raise ValueError("reference does not define a homography") from exc
    h = h @ np.diag([1/width, 1/height, 1])
    # Keep the reference in a positive homogeneous half-plane. Extrapolation
    # through the projective horizon must never create plausible dimensions.
    center = np.r_[points.mean(axis=0), 1.0]
    if (h @ center)[2] < 0:
        h = -h
    calibration = PlanarCalibration(h, width, height, area)
    if not np.allclose(map_points(calibration, points), target, atol=1e-8, rtol=1e-7):
        raise ValueError("reference reprojection failed")
    return calibration


def map_points(calibration: PlanarCalibration, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("points must be a finite Nx2 array")
    mapped = np.c_[points, np.ones(len(points))] @ calibration.homography.T
    if np.any(mapped[:, 2] <= 1e-9):
        raise ValueError("object reaches or crosses the calibration projective horizon")
    result = mapped[:, :2] / mapped[:, 2, None]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite metric coordinates")
    return result


def oriented_bounds(points: np.ndarray) -> tuple[float, float]:
    """Return longer and shorter sides of the minimum-area enclosing rectangle."""
    points = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(points) < 3:
        raise ValueError("an object needs a nonzero area")
    try:
        hull = points[ConvexHull(points).vertices]
    except QhullError as exc:
        raise ValueError("object has a degenerate outline") from exc
    edge = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.mod(np.arctan2(edge[:, 1], edge[:, 0]), np.pi / 2))
    best = None
    for angle in angles:
        cs, sn = math.cos(float(angle)), math.sin(float(angle))
        rotated = hull @ np.array([[cs, -sn], [sn, cs]])
        extent = np.ptp(rotated, axis=0)
        area = float(extent[0] * extent[1])
        if best is None or area < best[0]:
            best = (area, float(max(extent)), float(min(extent)))
    if best is None or best[2] <= 0:
        raise ValueError("object has zero width")
    return best[1], best[2]


def mask_measurements(mask: np.ndarray, calibration: PlanarCalibration | None = None) -> dict:
    """Measure a silhouette, preserving holes and using full pixel-cell footprints."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("mask must be a nonempty 2D boolean array")
    if mask.size > 4_000_000 or max(mask.shape) > 4000:
        raise ValueError("mask exceeds the bounded working raster")
    if calibration is not None and mask.shape != (calibration.image_height, calibration.image_width):
        raise ValueError("mask and calibration dimensions differ")
    # Row extrema have the same convex hull as all silhouette pixel cells.
    # This keeps even a noisy four-megapixel mask from allocating millions of
    # duplicate corner coordinates. Projective maps preserve convex hulls as
    # long as the mapped points stay on one side of the projective horizon.
    yy = np.flatnonzero(mask.any(axis=1))
    left = mask[yy].argmax(axis=1)
    right = mask.shape[1] - mask[yy, ::-1].argmax(axis=1)
    corners = np.concatenate((np.c_[left, yy], np.c_[right, yy],
                              np.c_[right, yy+1], np.c_[left, yy+1])).astype(float)
    width_px, height_px = oriented_bounds(corners)
    metrics = {"width_px": width_px, "height_px": height_px,
               "area_px2": int(np.count_nonzero(mask))}
    if calibration is None:
        return metrics
    width_m, height_m = oriented_bounds(map_points(calibration, corners))
    yy, xx = np.nonzero(mask)
    total_area = 0.0
    # Chunk so area calculation cannot allocate four full-frame float grids.
    for begin in range(0, len(xx), 32768):
        origin = np.c_[xx[begin:begin+32768], yy[begin:begin+32768]].astype(float)
        cells = np.stack([map_points(calibration, origin + offset) for offset in
                          ([0, 0], [1, 0], [1, 1], [0, 1])], axis=1)
        nxt = np.roll(cells, -1, axis=1)
        areas = np.abs(np.sum(cells[:, :, 0] * nxt[:, :, 1] -
                              cells[:, :, 1] * nxt[:, :, 0], axis=1)) / 2
        total_area += float(np.sum(areas))
    metrics.update(width_m=width_m, height_m=height_m, area_m2=total_area)
    return metrics
