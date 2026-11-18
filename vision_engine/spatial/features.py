"""Preprocessing and classical FPFH features (NumPy + scipy.spatial.cKDTree; no learned weights).

  * ``voxel_downsample``   centroid per occupied voxel; output sorted by voxel key, so the order
                           does not depend on the input point order (deterministic ordering).
  * ``estimate_normals``   PCA over the neighbours within a radius (capped at max_nn); the normal is
                           the smallest-eigenvalue eigenvector, oriented away from the cloud centroid.
  * ``outlier_flags``      statistical outlier flag (mean k-NN distance > mean + std_ratio * std).
  * ``fpfh``               Fast Point Feature Histograms (Rusu et al., ICRA 2009), 33 bins, following
                           the Open3D formulation (pair features, 11 bins per angle, each 11-bin block
                           normalised to sum to 100).
  * ``shape_stats``        global PCA eigenvalue fractions, used to refuse planar/linear clouds.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

FPFH_BINS = 11


def _voxel_keys(pts: np.ndarray, voxel: float) -> np.ndarray:
    lo = pts.min(axis=0)
    k = np.floor((pts - lo) / voxel).astype(np.int64)
    m = k.max(axis=0) + 1
    return k[:, 0] + m[0] * (k[:, 1] + m[1] * k[:, 2])


def voxel_count(pts: np.ndarray, voxel: float) -> int:
    return int(len(np.unique(_voxel_keys(pts, voxel))))


def voxel_downsample(pts: np.ndarray, voxel: float, return_counts: bool = False):
    """Centroid of each occupied voxel, sorted by voxel key. With return_counts, also the number
    of input points behind each centroid (used as a density/support signal)."""
    if voxel <= 0 or not math.isfinite(voxel):
        raise ValueError(f"voxel size must be a positive finite number of meters, got {voxel}")
    keys = _voxel_keys(pts, voxel)
    uniq, inv = np.unique(keys, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    out = np.stack([np.bincount(inv, weights=pts[:, i], minlength=len(uniq)) for i in range(3)], axis=1)
    out = out / cnt[:, None]
    return (out, cnt) if return_counts else out


def auto_voxel(pts: np.ndarray, target_points: int, iters: int = 6) -> float:
    """Deterministic voxel size (meters) that leaves roughly ``target_points`` occupied voxels.
    A sampled surface fills ~area / v^2 voxels, so v is rescaled by sqrt(count / target)."""
    ext = pts.max(axis=0) - pts.min(axis=0)
    diag = float(np.linalg.norm(ext))
    if diag <= 0:
        raise ValueError("all points coincide; no voxel size exists")
    if len(pts) <= target_points:
        # already small: pick the size that keeps nearly every point (median NN spacing)
        d, _ = cKDTree(pts).query(pts, k=2)
        sp = float(np.median(d[:, 1]))
        return sp if sp > 0 else diag / 1000.0
    v = diag / math.sqrt(target_points)
    for _ in range(iters):
        n = voxel_count(pts, v)
        if abs(n - target_points) <= 0.05 * target_points:
            break
        v *= math.sqrt(max(n, 1) / target_points)
    return float(v)


def hybrid_neighbors(tree: cKDTree, pts: np.ndarray, query: np.ndarray, radius: float,
                     max_nn: int) -> Tuple[np.ndarray, np.ndarray]:
    """k-NN capped by a radius. Returns (dist (M, K), idx (M, K)); missing entries have
    dist = inf and idx = len(pts)."""
    k = min(max_nn, len(pts))
    d, i = tree.query(query, k=k, distance_upper_bound=radius)
    if k == 1:
        d, i = d[:, None], i[:, None]
    return d, i


def estimate_normals(pts: np.ndarray, radius: float, max_nn: int = 30,
                     tree: cKDTree = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (normals (N,3), surface_variation (N,), valid (N,) bool). A point with fewer than
    3 neighbours inside ``radius`` has no normal (valid False, normal zero)."""
    tree = tree or cKDTree(pts)
    d, idx = hybrid_neighbors(tree, pts, pts, radius, max_nn)
    mask = np.isfinite(d)
    cnt = mask.sum(axis=1)
    safe = np.where(mask, idx, 0)
    nb = pts[safe]                                        # (N, K, 3)
    w = mask.astype(np.float64)
    wsum = np.maximum(cnt, 1)[:, None]
    mu = (nb * w[..., None]).sum(axis=1) / wsum
    dc = (nb - mu[:, None, :]) * w[..., None]
    C = np.einsum("nki,nkj->nij", dc, dc) / wsum[..., None]
    evals, evecs = np.linalg.eigh(C)                      # ascending eigenvalues
    nrm = evecs[:, :, 0]
    tot = evals.sum(axis=1)
    var = np.where(tot > 0, evals[:, 0] / np.where(tot > 0, tot, 1), 0.0)
    valid = (cnt >= 3) & (tot > 0)
    # deterministic orientation: away from the centroid (a sign convention, not a viewpoint)
    c = pts.mean(axis=0)
    flip = np.einsum("ij,ij->i", nrm, pts - c) < 0
    nrm[flip] *= -1
    nrm[~valid] = 0.0
    return nrm, var, valid


def sparse_voxel_flags(counts: np.ndarray, support_fraction: float = 0.25) -> np.ndarray:
    """True = a voxel backed by fewer than support_fraction x the median number of input points.
    A sampled surface fills its voxels with several points each; isolated stray returns fill one
    voxel each. A lone point is flagged only when the median voxel holds >= 3 points (the cloud is
    dense at this voxel size); for sparser clouds the flag is inactive."""
    med = float(np.median(counts)) if len(counts) else 0.0
    if med < 3:
        return np.zeros(len(counts), dtype=bool)
    return counts < max(2.0, support_fraction * med)


def outlier_flags(pts: np.ndarray, k: int = 16, std_ratio: float = 3.0, tree: cKDTree = None) -> np.ndarray:
    """True = flagged as a statistical outlier. Flagged points are excluded from features and
    matching, and counted in the result; they are never silently deleted from the input."""
    if len(pts) <= k + 1:
        return np.zeros(len(pts), dtype=bool)
    tree = tree or cKDTree(pts)
    d, _ = tree.query(pts, k=k + 1)
    md = d[:, 1:].mean(axis=1)
    return md > md.mean() + std_ratio * md.std()


def _pair_features(p1, n1, p2, n2):
    """Vectorised Open3D ComputePairFeatures. All inputs (M, 3). Returns f1, f2, f3, ok."""
    dp = p2 - p1
    f4 = np.linalg.norm(dp, axis=1)
    ok = f4 > 0
    f4s = np.where(ok, f4, 1.0)
    a1 = np.einsum("ij,ij->i", n1, dp) / f4s
    a2 = np.einsum("ij,ij->i", n2, dp) / f4s
    swap = np.abs(a1) < np.abs(a2)                        # acos(|a1|) > acos(|a2|)
    n1c = np.where(swap[:, None], n2, n1)
    n2c = np.where(swap[:, None], n1, n2)
    dpc = np.where(swap[:, None], -dp, dp)
    f3 = np.where(swap, -a2, a1)
    v = np.cross(dpc, n1c)
    vn = np.linalg.norm(v, axis=1)
    ok &= vn > 0
    v = v / np.where(vn > 0, vn, 1.0)[:, None]
    w = np.cross(n1c, v)
    f2 = np.einsum("ij,ij->i", v, n2c)
    f1 = np.arctan2(np.einsum("ij,ij->i", w, n2c), np.einsum("ij,ij->i", n1c, n2c))
    return f1, f2, f3, ok


def fpfh(pts: np.ndarray, normals: np.ndarray, radius: float, max_nn: int = 100,
         tree: cKDTree = None) -> np.ndarray:
    """33-D FPFH per point (Open3D-compatible formulation; values are histogram mass, not
    probabilities)."""
    n = len(pts)
    tree = tree or cKDTree(pts)
    d, idx = hybrid_neighbors(tree, pts, pts, radius, max_nn + 1)     # +1: the point itself
    mask = np.isfinite(d) & (idx != np.arange(n)[:, None])
    rows, cols = np.nonzero(mask)
    nb = idx[rows, cols]
    f1, f2, f3, ok = _pair_features(pts[rows], normals[rows], pts[nb], normals[nb])
    cnt = mask.sum(axis=1)
    incr = np.where(cnt > 0, 100.0 / np.maximum(cnt, 1), 0.0)[rows]
    incr = np.where(ok, incr, 0.0)
    b1 = np.clip(np.floor(FPFH_BINS * (f1 + math.pi) / (2 * math.pi)), 0, FPFH_BINS - 1).astype(np.int64)
    b2 = np.clip(np.floor(FPFH_BINS * (f2 + 1.0) * 0.5), 0, FPFH_BINS - 1).astype(np.int64)
    b3 = np.clip(np.floor(FPFH_BINS * (f3 + 1.0) * 0.5), 0, FPFH_BINS - 1).astype(np.int64)
    base = rows * 3 * FPFH_BINS
    size = n * 3 * FPFH_BINS
    spfh = (np.bincount(base + b1, weights=incr, minlength=size)
            + np.bincount(base + FPFH_BINS + b2, weights=incr, minlength=size)
            + np.bincount(base + 2 * FPFH_BINS + b3, weights=incr, minlength=size)).reshape(n, 3 * FPFH_BINS)
    # FPFH(p) = SPFH(p) + normalised sum_k SPFH(q_k) / dist_k
    dist = d[rows, cols]
    wts = np.where(dist > 0, 1.0 / np.where(dist > 0, dist, 1.0), 0.0)
    acc = csr_matrix((wts, (rows, nb)), shape=(n, n)) @ spfh
    blocks = acc.reshape(n, 3, FPFH_BINS)
    s = blocks.sum(axis=2, keepdims=True)
    blocks = np.where(s > 0, blocks * (100.0 / np.where(s > 0, s, 1.0)), 0.0)
    return blocks.reshape(n, 3 * FPFH_BINS) + spfh


def shape_stats(pts: np.ndarray) -> Dict[str, float]:
    """Global PCA eigenvalue fractions (ascending l0 <= l1 <= l2, summing to 1).
    planarity_index = l0 (~0 for a flat cloud); linearity_index = l0 + l1 (~0 for a line)."""
    c = pts - pts.mean(axis=0)
    ev = np.linalg.eigvalsh(c.T @ c / max(len(pts), 1))
    tot = float(ev.sum())
    if tot <= 0:
        return {"planarity_index": 0.0, "linearity_index": 0.0, "extent_rms_m": 0.0}
    f = ev / tot
    return {"planarity_index": float(f[0]), "linearity_index": float(f[0] + f[1]),
            "extent_rms_m": float(math.sqrt(tot))}
