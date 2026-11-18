"""Rigid SE(3) helpers: transform validity, Kabsch/Umeyama (scale fixed at 1), RRE/RTE.

Conventions (see docs/SPATIAL_CORE.md):
  * points are row vectors in METERS, shape (N, 3); a transform T is a 4x4 homogeneous matrix and
    maps a source point p to  R @ p + t  in the target frame (``T_source_to_target``).
  * right-handed frames; a valid rotation has det(R) = +1 and R^T R = I.
  * radians internally; degrees only in reports (``*_deg`` names).
  * a reflection (det -1) is REFUSED by ``validate_transform``; it is never relabeled a rotation.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

DET_TOL = 1e-6           # |det(R) - 1|
ORTHO_TOL = 1e-6         # max |R^T R - I|
LAST_ROW_TOL = 0.0       # the homogeneous row must be exactly [0, 0, 0, 1]


class TransformError(ValueError):
    """A matrix that is not a proper rigid SE(3) transform (reflection, shear, scale, non-finite)."""


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def apply_transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    return np.asarray(pts, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]


def orthogonality_error(R: np.ndarray) -> float:
    R = np.asarray(R, dtype=np.float64)
    return float(np.abs(R.T @ R - np.eye(3)).max())


def validate_transform(T, *, det_tol: float = DET_TOL, ortho_tol: float = ORTHO_TOL) -> np.ndarray:
    """Return T as a float64 (4, 4) array, or raise TransformError saying exactly what is wrong."""
    try:
        T = np.asarray(T, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise TransformError(f"transform is not numeric: {e}") from None
    if T.shape != (4, 4):
        raise TransformError(f"transform must be 4x4, got shape {T.shape}")
    if not np.all(np.isfinite(T)):
        raise TransformError("transform contains non-finite values")
    if np.abs(T[3] - np.array([0.0, 0.0, 0.0, 1.0])).max() > LAST_ROW_TOL:
        raise TransformError(f"homogeneous last row must be [0, 0, 0, 1], got {T[3].tolist()}")
    R = T[:3, :3]
    d = float(np.linalg.det(R))
    if d < 0:
        raise TransformError(f"det(R) = {d:.6f} < 0: this is a reflection, not a rotation; refused")
    if abs(d - 1.0) > det_tol:
        raise TransformError(f"det(R) = {d:.9f}, not 1: scale or shear is not allowed in a rigid transform")
    oe = orthogonality_error(R)
    if oe > ortho_tol:
        raise TransformError(f"R^T R deviates from I by {oe:.3g} (> {ortho_tol:g}); not a rotation")
    return T


def is_valid_transform(T) -> bool:
    try:
        validate_transform(T)
        return True
    except TransformError:
        return False


def kabsch(src: np.ndarray, dst: np.ndarray, weights=None) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares rigid (R, t) with dst ~ R src + t. Scale is fixed at 1 (Umeyama without the
    scale term). The SVD sign correction makes det(R) = +1 always: a reflection is never returned,
    even when the best orthogonal fit would be one."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or src.shape[0] < 3:
        raise ValueError(f"kabsch needs two (N>=3, 3) arrays of equal shape, got {src.shape} {dst.shape}")
    if weights is None:
        w = np.full(len(src), 1.0 / len(src))
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
    cs = w @ src
    cd = w @ dst
    H = (src - cs).T @ ((dst - cd) * w[:, None])
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0 else -1.0
    R = Vt.T @ D @ U.T
    t = cd - R @ cs
    return R, t


def kabsch_batch(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Batched Kabsch for (B, k, 3) minimal sets (RANSAC). Same det = +1 guarantee."""
    cs = src.mean(axis=1, keepdims=True)
    cd = dst.mean(axis=1, keepdims=True)
    H = np.einsum("bki,bkj->bij", src - cs, dst - cd)
    U, _, Vt = np.linalg.svd(H)
    V = np.transpose(Vt, (0, 2, 1))
    Ut = np.transpose(U, (0, 2, 1))
    sign = np.sign(np.linalg.det(V @ Ut))
    sign[sign == 0] = 1.0
    D = np.zeros((len(src), 3, 3))
    D[:, 0, 0] = 1.0
    D[:, 1, 1] = 1.0
    D[:, 2, 2] = sign
    R = V @ D @ Ut
    t = cd[:, 0, :] - np.einsum("bij,bj->bi", R, cs[:, 0, :])
    return R, t


def rotation_angle_rad(R: np.ndarray) -> float:
    c = (np.trace(np.asarray(R, dtype=np.float64)) - 1.0) / 2.0
    return float(math.acos(max(-1.0, min(1.0, c))))


def rre_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """Relative rotation error in degrees: angle of R_est^T R_gt."""
    return math.degrees(rotation_angle_rad(np.asarray(R_est).T @ np.asarray(R_gt)))


def rte_m(t_est: np.ndarray, t_gt: np.ndarray) -> float:
    """Relative translation error in meters (Euclidean)."""
    return float(np.linalg.norm(np.asarray(t_est, dtype=np.float64) - np.asarray(t_gt, dtype=np.float64)))


def axis_angle_matrix(axis, angle_rad: float) -> np.ndarray:
    """Rodrigues: rotation of angle_rad about a (normalised) axis."""
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n == 0:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * K + (1 - math.cos(angle_rad)) * (K @ K)


def rotvec_matrix(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    return axis_angle_matrix(np.asarray(w) / th, th)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniform random rotation (unit quaternion from a 4-D Gaussian)."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def clean_transform(T: np.ndarray) -> np.ndarray:
    """Re-orthonormalise R (nearest rotation by SVD, det +1) and set the exact homogeneous row.
    Used only on solver output, which is a product of rotations and so already within ~1e-12."""
    T = np.asarray(T, dtype=np.float64).copy()
    if not np.all(np.isfinite(T)):
        raise TransformError("transform contains non-finite values")
    if np.linalg.det(T[:3, :3]) <= 0:
        raise TransformError("solver produced det(R) <= 0; a reflection is refused, never re-labeled")
    U, _, Vt = np.linalg.svd(T[:3, :3])
    T[:3, :3] = U @ Vt
    T[3] = [0.0, 0.0, 0.0, 1.0]
    return T
