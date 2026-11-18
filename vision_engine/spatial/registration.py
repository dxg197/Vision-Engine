"""Classical rigid registration: FPFH -> mutual matching -> RANSAC + Kabsch -> ICP (point-to-point,
then point-to-plane) -> evaluation and visible abstention.

Everything here is deterministic for a given input and ``RegistrationParams.seed``. Scale is fixed
at 1 everywhere: a unit mistake shows up as a refusal (``scale_mismatch_suspected``) or a bad fit,
never as an absorbed scale factor.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ._version import __version__
from .features import (auto_voxel, estimate_normals, fpfh, outlier_flags, shape_stats, sparse_voxel_flags,
                       voxel_count, voxel_downsample)
from .geometry import (TransformError, apply_transform, axis_angle_matrix, clean_transform, kabsch,
                       kabsch_batch, make_transform, rotation_angle_rad, rotvec_matrix, rre_deg,
                       validate_transform)
from .ingest import Cloud

MODEL_ID = "classical-fpfh-ransac-icp"
MODEL_ID_OPEN3D = "classical-fpfh-ransac-icp-open3d"
ALGORITHM = ("voxel downsample (auto size: min(target_points, n_target/3) voxels) -> sparse-voxel + statistical outlier flags -> PCA normals -> FPFH-33 -> "
             "mutual nearest-neighbour matching in feature space -> RANSAC over 3-point minimal sets with "
             "edge-length check, Kabsch/Umeyama with scale fixed at 1 -> ICP point-to-point -> ICP "
             "point-to-plane -> symmetry probe -> evaluation")

# Flags that make the result abstain with status "insufficient_data" (and T_source_to_target null).
INSUFFICIENT_FLAGS = (
    "too_few_points", "degenerate_planar", "degenerate_linear", "scale_mismatch_suspected",
    "too_few_correspondences", "no_consensus", "insufficient_overlap", "non_finite_result",
)
# Flags that keep the transform but force status "review_required".
REVIEW_FLAGS = (
    "ambiguous_symmetric_solution", "low_inlier_ratio", "high_residual", "icp_not_converged",
    "point_to_plane_ill_conditioned",
)


@dataclass(frozen=True)
class RegistrationParams:
    target_points: int = 3000            # auto voxel aims for ~this many target points (<= n/3)
    voxel_size_m: Optional[float] = None  # fixed voxel (meters) instead of auto
    normal_radius_factor: float = 3.0
    normal_max_nn: int = 30
    feature_radius_factor: float = 5.0
    feature_max_nn: int = 100
    outlier_k: int = 16
    outlier_std_ratio: float = 3.0
    sparse_support_fraction: float = 0.25  # voxels with < this x median raw points are flagged
    mutual_min: int = 30                 # fewer mutual matches -> use all forward matches
    ransac_max_hypotheses: int = 20000
    ransac_min_hypotheses: int = 1024
    ransac_batch: int = 256
    ransac_confidence: float = 0.999
    ransac_inlier_factor: float = 1.5    # x voxel
    edge_similarity: float = 0.9
    min_points: int = 50
    min_ransac_inliers: int = 12
    icp_method: str = "both"             # both | point_to_point | point_to_plane
    icp_max_iter: int = 30
    fine_factor: float = 0.5             # fine voxel = voxel * fine_factor (capped by fine_max_points)
    fine_max_points: int = 20000
    eval_factor: float = 1.5             # inlier distance for metrics = voxel * eval_factor
    min_overlap: float = 0.3
    min_fitness: float = 0.3
    min_inlier_ratio: float = 0.02         # below -> low_inlier_ratio (review)
    abstain_inlier_ratio: float = 0.01     # below -> no_consensus (insufficient_data)
    max_rmse_factor: float = 0.6         # rmse above this x eval threshold -> high_residual
    ambiguity_score_ratio: float = 1.2   # alt truncated-RMSE within this x the answer's -> ambiguous
    ambiguity_rotation_deg: float = 10.0  # an alternative must differ by more than this to count
    probe_max_points: int = 1500
    ransac_preview: int = 256            # correspondences used to pre-score each hypothesis
    ransac_full_per_batch: int = 8       # hypotheses per batch scored on every correspondence
    planarity_threshold: float = 1e-3
    linearity_threshold: float = 1e-3
    scale_ratio_limit: float = 4.0
    seed: int = 0
    backend: str = "numpy"               # numpy | open3d (explicit request only)

    def validate(self) -> None:
        if self.icp_method not in ("both", "point_to_point", "point_to_plane"):
            raise ValueError(f"icp_method must be both/point_to_point/point_to_plane, got {self.icp_method!r}")
        if self.backend not in ("numpy", "open3d"):
            raise ValueError(f"backend must be numpy or open3d, got {self.backend!r}")
        if self.voxel_size_m is not None and not (self.voxel_size_m > 0 and math.isfinite(self.voxel_size_m)):
            raise ValueError("voxel_size_m must be a positive finite number of meters")


def model_id_for(params: RegistrationParams) -> str:
    return MODEL_ID_OPEN3D if params.backend == "open3d" else MODEL_ID


def model_description(params: RegistrationParams) -> dict:
    return {"model_id": model_id_for(params), "engine": f"vision_engine.spatial {__version__}",
            "algorithm": ALGORITHM, "params": dataclasses.asdict(params)}


def model_hash(params: RegistrationParams) -> str:
    """sha256 over the canonical JSON of the algorithm description + every parameter."""
    blob = json.dumps(model_description(params), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()


@dataclass
class Outcome:
    status: str
    T: Optional[np.ndarray]
    flags: List[str]
    measurements: Dict[str, object]
    params: RegistrationParams
    solver: str
    notes: List[str] = field(default_factory=list)


@dataclass
class _Prepared:
    pts: np.ndarray
    normals: np.ndarray
    tree: cKDTree
    n_flagged: int


def _prepare(pts: np.ndarray, voxel: float, p: RegistrationParams, *, features: bool):
    ds, counts = voxel_downsample(pts, voxel, return_counts=True)
    flagged = sparse_voxel_flags(counts, p.sparse_support_fraction)
    keep = ds[~flagged]
    so = outlier_flags(keep, p.outlier_k, p.outlier_std_ratio)
    keep = keep[~so]
    flagged_total = int(flagged.sum() + so.sum())
    tree = cKDTree(keep)
    nrm, _, valid = estimate_normals(keep, p.normal_radius_factor * voxel, p.normal_max_nn, tree)
    feats = None
    if features:
        keep, nrm = keep[valid], nrm[valid]
        tree = cKDTree(keep)
        feats = fpfh(keep, nrm, p.feature_radius_factor * voxel, p.feature_max_nn, tree) if len(keep) else None
    return _Prepared(keep, nrm, tree, flagged_total), feats


def _match(fs: np.ndarray, ft: np.ndarray, p: RegistrationParams):
    """Mutual nearest neighbours in FPFH space; Lowe ratios kept as an ambiguity readout (they are
    not calibrated probabilities)."""
    tt = cKDTree(ft)
    k = 2 if len(ft) >= 2 else 1
    d, j = tt.query(fs, k=k)
    if k == 1:
        d, j = d[:, None], j[:, None]
    fwd = j[:, 0]
    ratio = d[:, 0] / np.maximum(d[:, 1], 1e-12) if k == 2 else np.zeros(len(fs))
    _, back = cKDTree(fs).query(ft, k=1)
    mutual = back[fwd] == np.arange(len(fs))
    if mutual.sum() >= p.mutual_min:
        si = np.nonzero(mutual)[0]
        kind = "mutual"
    else:
        si = np.arange(len(fs))
        kind = "forward"
    return si, fwd[si], ratio[si], int(mutual.sum()), kind


def _count_inliers(R: np.ndarray, t: np.ndarray, S: np.ndarray, Tt: np.ndarray, tau2: float) -> np.ndarray:
    res = np.matmul(S[None], np.transpose(R, (0, 2, 1))) + t[:, None, :] - Tt[None]
    return (np.einsum("bci,bci->bc", res, res) < tau2).sum(axis=1)


def _ransac(S: np.ndarray, Tt: np.ndarray, tau: float, p: RegistrationParams, rng: np.random.Generator):
    """RANSAC over 3-correspondence minimal sets. Each batch is pre-scored on a fixed random subset
    of the correspondences and only its best few hypotheses are scored on all of them."""
    C = len(S)
    if C < 3:
        return None, 0, 0, []
    best_cnt, best = -1, None
    cands: List[Tuple[int, np.ndarray, np.ndarray]] = []
    tried, sampled = 0, 0
    needed = p.ransac_max_hypotheses
    tau2 = tau * tau
    pv = rng.permutation(C)[: min(C, p.ransac_preview)]
    Sp, Tp = S[pv], Tt[pv]
    pairs = ((0, 1), (0, 2), (1, 2))
    while tried < min(needed, p.ransac_max_hypotheses) and sampled < 20 * p.ransac_max_hypotheses:
        idx = rng.integers(0, C, size=(4 * p.ransac_batch, 3))
        sampled += len(idx)
        ok = (idx[:, 0] != idx[:, 1]) & (idx[:, 0] != idx[:, 2]) & (idx[:, 1] != idx[:, 2])
        a, b = S[idx], Tt[idx]
        for i, j in pairs:
            ds = np.linalg.norm(a[:, i] - a[:, j], axis=1)
            dt = np.linalg.norm(b[:, i] - b[:, j], axis=1)
            ok &= np.minimum(ds, dt) > p.edge_similarity * np.maximum(ds, dt)
        area = 0.5 * np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
        ok &= area > tau2
        sel = np.nonzero(ok)[0][: p.ransac_batch]
        if len(sel) == 0:
            continue
        R, t = kabsch_batch(a[sel], b[sel])
        tried += len(sel)
        pre = _count_inliers(R, t, Sp, Tp, tau2)
        top = np.argsort(-pre, kind="stable")[: p.ransac_full_per_batch]
        cnt = _count_inliers(R[top], t[top], S, Tt, tau2)
        for q in range(len(top)):
            cands.append((int(cnt[q]), R[top[q]], t[top[q]]))
        q = int(cnt.argmax())
        if cnt[q] > best_cnt:
            best_cnt, best = int(cnt[q]), (R[top[q]], t[top[q]])
        w = best_cnt / C
        if 0 < w < 1:
            n_conf = math.log(1 - p.ransac_confidence) / math.log(1 - w ** 3)
            needed = max(p.ransac_min_hypotheses, int(math.ceil(n_conf)))
        elif w >= 1:
            needed = p.ransac_min_hypotheses
    if best is None:
        return None, 0, tried, []
    R, t = best
    for _ in range(3):                                     # refit on the consensus set
        r = S @ R.T + t - Tt
        inl = np.einsum("ij,ij->i", r, r) < tau2
        if inl.sum() < 3:
            break
        R, t = kabsch(S[inl], Tt[inl])
    r = S @ R.T + t - Tt
    n_inl = int((np.einsum("ij,ij->i", r, r) < tau2).sum())
    cands.sort(key=lambda c: -c[0])
    return make_transform(R, t), n_inl, tried, cands[:64]


def icp_point_to_point(src: np.ndarray, tgt: np.ndarray, tree: cKDTree, T0: np.ndarray, max_dist: float,
                       max_iter: int, voxel: float):
    T = T0.copy()
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        moved = apply_transform(T, src)
        d, j = tree.query(moved, distance_upper_bound=max_dist)
        m = np.isfinite(d)
        if m.sum() < 6:
            return T, it, False
        R, t = kabsch(moved[m], tgt[j[m]])
        T = make_transform(R, t) @ T
        if rotation_angle_rad(R) < math.radians(0.01) and np.linalg.norm(t) < 0.01 * voxel:
            converged = True
            break
    return T, it, converged


def icp_point_to_plane(src: np.ndarray, tgt: np.ndarray, tgt_n: np.ndarray, tree: cKDTree, T0: np.ndarray,
                       max_dist: float, max_iter: int, voxel: float, cond_limit: float = 1e6):
    """Linearised point-to-plane ICP (small-angle update about the matched centroid, scaled so the
    6x6 system's condition number is unit-free). Returns (T, iters, converged, ill_conditioned)."""
    T = T0.copy()
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        moved = apply_transform(T, src)
        d, j = tree.query(moved, distance_upper_bound=max_dist)
        m = np.isfinite(d)
        if m.sum() < 6:
            return T, it, False, False
        P, Q, N = moved[m], tgt[j[m]], tgt_n[j[m]]
        good = np.linalg.norm(N, axis=1) > 0.5
        P, Q, N = P[good], Q[good], N[good]
        if len(P) < 6:
            return T, it, False, False
        c = P.mean(axis=0)
        L = float(np.sqrt(((P - c) ** 2).sum(axis=1).mean())) or 1.0
        A = np.hstack([np.cross(P - c, N) / L, N])
        b = np.einsum("ij,ij->i", Q - P, N)
        AtA = A.T @ A
        ev = np.linalg.eigvalsh(AtA)
        if ev[0] <= 0 or ev[-1] / ev[0] > cond_limit:
            return T, it, False, True
        x = np.linalg.solve(AtA, A.T @ b)
        R = rotvec_matrix(x[:3] / L)
        dT = make_transform(R, c - R @ c + x[3:])
        T = dT @ T
        if rotation_angle_rad(R) < math.radians(0.01) and np.linalg.norm(x[3:]) < 0.01 * voxel:
            converged = True
            break
    return T, it, converged, False


def evaluate(src: np.ndarray, tgt: np.ndarray, tgt_tree: cKDTree, T: np.ndarray, tau: float) -> Dict[str, float]:
    """fitness = share of source points with a target point within tau; coverage = share of target
    points with a source point within tau; overlap_estimate = their point-count-weighted mean;
    rmse_m over the source inliers."""
    moved = apply_transform(T, src)
    d_s, _ = tgt_tree.query(moved, distance_upper_bound=tau)
    ins = np.isfinite(d_s)
    d_t, _ = cKDTree(moved).query(tgt, distance_upper_bound=tau)
    fit = float(ins.mean())
    cov = float(np.isfinite(d_t).mean())
    rmse = float(np.sqrt(np.mean(d_s[ins] ** 2))) if ins.any() else float("nan")
    ov = (fit * len(src) + cov * len(tgt)) / (len(src) + len(tgt))
    return {"fitness": fit, "coverage": cov, "overlap_estimate": float(ov), "rmse_m": rmse}


def truncated_rmse(src: np.ndarray, tgt_tree: cKDTree, T: np.ndarray, tau: float) -> float:
    """sqrt(mean(min(d, tau)^2)) over ALL source points: one number that worsens both when points
    stop fitting (they count as tau) and when the fitting ones fit less tightly."""
    d, _ = tgt_tree.query(apply_transform(T, src), distance_upper_bound=tau)
    d = np.where(np.isfinite(d), d, tau)
    return float(np.sqrt(np.mean(d * d)))


def _symmetry_probe(sc: _Prepared, tc: _Prepared, T_best: np.ndarray, cands, tau: float, voxel: float,
                    p: RegistrationParams):
    """Look for a DIFFERENT pose that fits about as well. Starts: RANSAC runners-up that disagree
    with the answer by > ambiguity_rotation_deg, and the answer turned 90/180/270 degrees about each
    principal axis of the aligned source. Each start is refined by ICP (point-to-point, then
    point-to-plane, which slides along smooth surfaces far faster); an end pose
    more than ambiguity_rotation_deg from the answer whose truncated RMSE is within
    ambiguity_score_ratio of the answer's makes the result ambiguous.
    Returns (ambiguous, best alternative score ratio, its rotation difference in degrees)."""
    src = sc.pts
    if len(src) > p.probe_max_points:                      # deterministic thinning
        src = src[np.linspace(0, len(src) - 1, p.probe_max_points).astype(np.int64)]
    base = truncated_rmse(src, tc.tree, T_best, tau)
    starts = []
    for _, R, t in cands:
        if rre_deg(R, T_best[:3, :3]) > p.ambiguity_rotation_deg:
            starts.append(make_transform(R, t))
        if len(starts) >= 3:
            break
    moved = apply_transform(T_best, src)
    c = moved.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((moved - c).T))
    for k in range(3):
        for deg in (90, 180, 270):
            Ra = axis_angle_matrix(axes[:, k], math.radians(deg))
            starts.append(make_transform(Ra, c - Ra @ c) @ T_best)
    best_ratio, best_rot, ambiguous = float("inf"), 0.0, False
    for T0 in starts:
        T_alt, _, _ = icp_point_to_point(src, tc.pts, tc.tree, T0, 2.0 * tau, 20, voxel)
        T_pl, _, _, ill = icp_point_to_plane(src, tc.pts, tc.normals, tc.tree, T_alt, tau, 30, voxel)
        if not ill:
            T_alt = T_pl
        rot = rre_deg(T_alt[:3, :3], T_best[:3, :3])
        if rot <= p.ambiguity_rotation_deg:
            continue                                           # converged back to the same answer
        ratio = truncated_rmse(src, tc.tree, T_alt, tau) / max(base, 1e-15)
        if ratio < best_ratio:
            best_ratio, best_rot = ratio, rot
        if ratio <= p.ambiguity_score_ratio:
            ambiguous = True
    if not math.isfinite(best_ratio):
        best_ratio = None
    return ambiguous, best_ratio, float(best_rot)


def _status(flags: List[str]) -> str:
    if any(f in INSUFFICIENT_FLAGS for f in flags):
        return "insufficient_data"
    if any(f in REVIEW_FLAGS for f in flags):
        return "review_required"
    return "ok"


def _precheck(source: Cloud, target: Cloud, p: RegistrationParams, meas: dict, flags: List[str]) -> None:
    meas["n_source_points"] = source.n
    meas["n_target_points"] = target.n
    if source.n < p.min_points or target.n < p.min_points:
        flags.append("too_few_points")
        return
    ss, ts = shape_stats(source.points), shape_stats(target.points)
    for which, st in (("source", ss), ("target", ts)):
        meas[f"{which}_planarity_index"] = st["planarity_index"]
        meas[f"{which}_linearity_index"] = st["linearity_index"]
        meas[f"{which}_extent_rms_m"] = st["extent_rms_m"]
        if st["linearity_index"] < p.linearity_threshold:
            flags.append("degenerate_linear")
        elif st["planarity_index"] < p.planarity_threshold:
            flags.append("degenerate_planar")
    if ts["extent_rms_m"] > 0 and ss["extent_rms_m"] > 0:
        ratio = ss["extent_rms_m"] / ts["extent_rms_m"]
        meas["extent_ratio_source_to_target"] = float(ratio)
        if ratio > p.scale_ratio_limit or ratio < 1.0 / p.scale_ratio_limit:
            flags.append("scale_mismatch_suspected")
            meas["abstain_reason"] = (f"source extent is {ratio:.4g}x the target's; check the declared units. "
                                      "Scale is never adjusted by the solver.")


def register(source: Cloud, target: Cloud, params: Optional[RegistrationParams] = None) -> Outcome:
    """Register source onto target (both already in meters). Never raises for bad geometry: it
    abstains with flags. Raises only for programming errors / invalid parameters."""
    p = params or RegistrationParams()
    p.validate()
    if p.backend == "open3d":
        from .open3d_backend import require_open3d
        require_open3d()                          # explicit request + not installed = refusal
    t0 = time.perf_counter()
    flags: List[str] = []
    meas: Dict[str, object] = {}
    notes = list(source.notes) + list(target.notes)
    solver = "numpy FPFH/RANSAC/Kabsch + ICP"
    _precheck(source, target, p, meas, flags)
    if flags:
        flags = sorted(set(flags))
        meas["elapsed_s"] = time.perf_counter() - t0
        return Outcome(_status(flags), None, flags, meas, p, solver, notes)

    # auto voxel: ~target_points voxels, but never fewer than ~3 raw points per voxel (averaging is
    # what keeps FPFH stable under sensor noise)
    voxel = p.voxel_size_m or auto_voxel(target.points, min(p.target_points, max(target.n // 3, p.min_points)))
    tau = p.eval_factor * voxel
    meas["voxel_size_m"] = float(voxel)
    meas["inlier_threshold_m"] = float(tau)
    sc, fs = _prepare(source.points, voxel, p, features=True)
    tc, ft = _prepare(target.points, voxel, p, features=True)
    meas["n_source_used"] = int(len(sc.pts))
    meas["n_target_used"] = int(len(tc.pts))
    meas["source_outliers_flagged"] = sc.n_flagged
    meas["target_outliers_flagged"] = tc.n_flagged
    if len(sc.pts) < p.min_points or len(tc.pts) < p.min_points:
        flags.append("too_few_points")
        meas["elapsed_s"] = time.perf_counter() - t0
        return Outcome(_status(flags), None, flags, meas, p, solver, notes)

    si, ti, ratios, n_mutual, kind = _match(fs, ft, p)
    meas["n_correspondences"] = int(len(si))
    meas["n_mutual_correspondences"] = n_mutual
    meas["correspondence_set"] = kind
    meas["match_ratio_median"] = float(np.median(ratios)) if len(ratios) else None
    meas["match_ambiguity_fraction"] = float((ratios > 0.9).mean()) if len(ratios) else None
    S, Tt = sc.pts[si], tc.pts[ti]

    if p.backend == "open3d":
        from .open3d_backend import coarse_and_icp
        T_coarse, T, info = coarse_and_icp(sc.pts, tc.pts, voxel, p)
        solver = "Open3D FPFH/RANSAC + ICP (explicitly requested)"
        meas.update(info)
        cands = []
        n_inl = int((np.linalg.norm(apply_transform(T_coarse, S) - Tt, axis=1) < p.ransac_inlier_factor * voxel).sum())
    else:
        rng = np.random.default_rng(p.seed)
        T_coarse, n_inl, tried, cands = _ransac(S, Tt, p.ransac_inlier_factor * voxel, p, rng)
        if kind == "mutual" and n_inl < p.min_ransac_inliers:
            # too little consensus among mutual matches: retry on every forward match
            si, ti = np.arange(len(sc.pts)), cKDTree(ft).query(fs, k=1)[1]
            S, Tt = sc.pts[si], tc.pts[ti]
            meas["correspondence_set"] = "forward (mutual had no consensus)"
            meas["n_correspondences"] = int(len(si))
            T2, n2, tried2, c2 = _ransac(S, Tt, p.ransac_inlier_factor * voxel, p, rng)
            tried += tried2
            if T2 is not None and n2 > n_inl:
                T_coarse, n_inl, cands = T2, n2, c2
        meas["ransac_hypotheses"] = int(tried)
        meas["ransac_inliers"] = int(n_inl)
        if T_coarse is None or len(si) < 3:
            flags.append("too_few_correspondences")
        elif n_inl < p.min_ransac_inliers:
            flags.append("no_consensus")
        if flags:
            flags = sorted(set(flags))
            meas["elapsed_s"] = time.perf_counter() - t0
            return Outcome(_status(flags), None, flags, meas, p, solver, notes)

        T = T_coarse
        it_total = 0
        converged = True
        if p.icp_method in ("both", "point_to_point"):
            T, it, converged = icp_point_to_point(sc.pts, tc.pts, tc.tree, T, 1.5 * voxel, p.icp_max_iter, voxel)
            it_total += it
        # fine stage on a denser copy of both clouds
        fv = voxel * p.fine_factor
        if voxel_count(target.points, fv) > p.fine_max_points:
            fv = max(fv, auto_voxel(target.points, p.fine_max_points))
        sf, _ = _prepare(source.points, fv, p, features=False)
        tf, _ = _prepare(target.points, fv, p, features=False)
        meas["fine_voxel_size_m"] = float(fv)
        if p.icp_method in ("both", "point_to_plane"):
            T2, it, conv2, ill = icp_point_to_plane(sf.pts, tf.pts, tf.normals, tf.tree, T, voxel, p.icp_max_iter, fv)
            it_total += it
            if ill:
                flags.append("point_to_plane_ill_conditioned")
            else:
                T, converged = T2, conv2
        else:
            T, it, converged = icp_point_to_point(sf.pts, tf.pts, tf.tree, T, voxel, p.icp_max_iter, fv)
            it_total += it
        meas["icp_iterations"] = int(it_total)
        meas["icp_converged"] = bool(converged)
        if not converged:
            flags.append("icp_not_converged")

    if p.backend == "open3d":
        sf, _ = _prepare(source.points, voxel * p.fine_factor, p, features=False)
        tf, _ = _prepare(target.points, voxel * p.fine_factor, p, features=False)

    try:
        T = clean_transform(T)
        validate_transform(T)
    except TransformError as e:
        flags.append("non_finite_result")
        meas["abstain_reason"] = f"solver output refused: {e}"
        flags = sorted(set(flags))
        meas["elapsed_s"] = time.perf_counter() - t0
        return Outcome(_status(flags), None, flags, meas, p, solver, notes)

    ev = evaluate(sf.pts, tf.pts, tf.tree, T, tau)
    meas.update({k: (v if math.isfinite(v) else None) for k, v in ev.items()})
    r = apply_transform(T, S) - Tt
    inlier_ratio = float((np.einsum("ij,ij->i", r, r) < (p.ransac_inlier_factor * voxel) ** 2).mean()) if len(S) else 0.0
    meas["inlier_ratio"] = inlier_ratio
    meas["rotation_deg"] = math.degrees(rotation_angle_rad(T[:3, :3]))
    meas["translation_m"] = float(np.linalg.norm(T[:3, 3]))
    meas["transform_det"] = float(np.linalg.det(T[:3, :3]))

    if ev["overlap_estimate"] < p.min_overlap or ev["fitness"] < p.min_fitness:
        flags.append("insufficient_overlap")
    else:
        if inlier_ratio < p.abstain_inlier_ratio:
            flags.append("no_consensus")
            meas["abstain_reason"] = (f"only {inlier_ratio:.2%} of feature correspondences agree with the "
                                      "best geometric fit; the fit is not supported by the features")
        elif inlier_ratio < p.min_inlier_ratio:
            flags.append("low_inlier_ratio")
        if ev["rmse_m"] is not None and math.isfinite(ev["rmse_m"]) and ev["rmse_m"] > p.max_rmse_factor * tau:
            flags.append("high_residual")
        amb, alt_ratio, alt_rot = _symmetry_probe(sc, tc, T, cands, tau, voxel, p)
        meas["ambiguity_alt_score_ratio"] = alt_ratio
        meas["ambiguity_alt_rotation_deg"] = alt_rot
        if amb:
            flags.append("ambiguous_symmetric_solution")
    flags = sorted(set(flags))
    status = _status(flags)
    meas["elapsed_s"] = time.perf_counter() - t0
    return Outcome(status, None if status == "insufficient_data" else T, flags, meas, p, solver, notes)


def unsigned_distances(source: Cloud, target: Cloud, T: np.ndarray) -> np.ndarray:
    """Per-point UNSIGNED distance (meters) from every aligned source point to its nearest reference
    point. Nearest-POINT, not nearest-surface: it over-reads by up to about half the reference's point
    spacing, and it carries no inside/outside sign."""
    T = validate_transform(T)
    d, _ = cKDTree(target.points).query(apply_transform(T, source.points))
    return d


def distance_stats(d: np.ndarray) -> Dict[str, object]:
    return {"distance_kind": "unsigned_nearest_point",
            "distance_mean_m": float(d.mean()), "distance_median_m": float(np.median(d)),
            "distance_p95_m": float(np.percentile(d, 95)), "distance_max_m": float(d.max()),
            "n_compared": int(len(d))}
