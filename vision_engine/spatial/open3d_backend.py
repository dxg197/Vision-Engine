"""Optional Open3D backend (handoff G0). Used ONLY when ``backend="open3d"`` is requested AND
``open3d`` imports. There is no silent fallback in either direction: requested but missing is a
refusal (``BackendUnavailable``), and the default numpy path never imports open3d.

The numpy pipeline still does the preprocessing it needs for the shared evaluation, symmetry probe
and result; Open3D supplies only the coarse RANSAC transform and the ICP refinement.
NOT exercised by the test suite on the research VM (open3d is not installed there).
"""
from __future__ import annotations

import numpy as np


class BackendUnavailable(RuntimeError):
    pass


def require_open3d():
    try:
        import open3d  # noqa: F401
    except Exception as e:  # ImportError, or a broken native install
        raise BackendUnavailable(f"backend 'open3d' was requested but open3d is not importable ({e}); "
                                 "use the default numpy backend") from None
    return open3d


def coarse_and_icp(src: np.ndarray, tgt: np.ndarray, voxel: float, p):
    o3d = require_open3d()
    reg = o3d.pipelines.registration

    def pcd(pts):
        c = o3d.geometry.PointCloud()
        c.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
        c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=p.normal_radius_factor * voxel,
                                                                 max_nn=p.normal_max_nn))
        return c

    s, t = pcd(src), pcd(tgt)
    fparam = o3d.geometry.KDTreeSearchParamHybrid(radius=p.feature_radius_factor * voxel, max_nn=p.feature_max_nn)
    fs = reg.compute_fpfh_feature(s, fparam)
    ft = reg.compute_fpfh_feature(t, fparam)
    dist = p.ransac_inlier_factor * voxel
    try:
        o3d.utility.random.seed(int(p.seed))
    except Exception:
        pass
    res = reg.registration_ransac_based_on_feature_matching(
        s, t, fs, ft, True, dist, reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(p.edge_similarity),
         reg.CorrespondenceCheckerBasedOnDistance(dist)],
        reg.RANSACConvergenceCriteria(p.ransac_max_hypotheses, p.ransac_confidence))
    T_coarse = np.asarray(res.transformation, dtype=np.float64)
    crit = reg.ICPConvergenceCriteria(max_iteration=p.icp_max_iter)
    T = T_coarse
    if p.icp_method in ("both", "point_to_point"):
        T = np.asarray(reg.registration_icp(s, t, 1.5 * voxel, T, reg.TransformationEstimationPointToPoint(False),
                                            crit).transformation)
    if p.icp_method in ("both", "point_to_plane"):
        T = np.asarray(reg.registration_icp(s, t, voxel, T, reg.TransformationEstimationPointToPlane(),
                                            crit).transformation)
    return T_coarse, np.asarray(T, dtype=np.float64), {"open3d_version": str(o3d.__version__),
                                                       "ransac_fitness_open3d": float(res.fitness)}
