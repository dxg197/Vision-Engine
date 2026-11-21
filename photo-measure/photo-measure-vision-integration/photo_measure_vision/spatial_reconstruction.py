"""Bounded, local, calibrated sparse reconstruction from moving-camera frames.

This is an inspectable engineering baseline, not a dense scanning or automatic
defect classification system. One verified marker defines metric scale and the
world frame. SIFT correspondences link views; calibrated triangulation rejects
small parallax, invalid depth and large reprojection errors. Frames beyond the
marker's field of view can be registered only by PnP against that existing map.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from typing import Any

import numpy as np
from PIL import Image

from .spatial_geometry import (camera_matrix, triangulate_track,
                               validate_intrinsics, validate_pose)
from .spatial_reference import (_cv2, detect_reference, reference_object_points,
                                validate_reference)


SCHEMA = "diamond-spatial/1"
MAX_FRAMES = 30
MAX_PIXELS = 50_000_000
MAX_EDGE = 1600
MAX_SECONDS = 15.0


def _frame_intrinsics(frame: dict, supplied, size) -> dict:
    selected = frame.get("intrinsics")
    if selected is None:
        if isinstance(supplied, dict) and "fx" in supplied:
            selected = supplied
        elif isinstance(supplied, dict):
            selected = supplied.get(frame["frame_index"], supplied.get(str(frame["frame_index"])))
    if selected is None:
        raise ValueError("every frame requires calibration for its exact working raster")
    return validate_intrinsics(selected, size)


def _prepare_frames(frames, intrinsics, *, max_frames: int) -> list[dict]:
    if not isinstance(frames, (list, tuple)) or not 2 <= len(frames) <= max_frames:
        raise ValueError(f"3D capture requires 2 to {max_frames} decoded frames")
    prepared, total_pixels, last_timestamp, last_index = [], 0, -1.0, -1
    first_timestamp = None
    for frame in frames:
        if not isinstance(frame, dict) or frame.get("orientation_normalized") is not True:
            raise ValueError("frames must explicitly declare orientation_normalized=true")
        index, timestamp = frame.get("frame_index"), frame.get("timestamp_s")
        if type(index) is not int or index <= last_index:
            raise ValueError("frame_index must be a strictly increasing nonnegative integer")
        if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp) or timestamp < 0 or timestamp <= last_timestamp):
            raise ValueError("timestamps must be finite, nonnegative and strictly increasing")
        image = frame.get("image")
        if isinstance(image, Image.Image):
            rgb = np.asarray(image.convert("RGB"))
        else:
            rgb = np.asarray(image)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("decoded frames must be RGB uint8 rasters")
        height, width = rgb.shape[:2]
        if min(width, height) < 32 or max(width, height) > MAX_EDGE:
            raise ValueError("3D frames must be from 32 to 1600 pixels per side")
        total_pixels += width * height
        if total_pixels > MAX_PIXELS:
            raise ValueError("3D capture exceeds the 50-megapixel aggregate budget")
        first_timestamp = timestamp if first_timestamp is None else first_timestamp
        if timestamp - first_timestamp > MAX_SECONDS + 1e-9:
            raise ValueError("3D frames must span no more than 15 seconds")
        rgb = np.ascontiguousarray(rgb).copy()
        intrinsic = _frame_intrinsics(frame, intrinsics, (width, height))
        prepared.append({"frame_id": index, "frame_index": index,
                         "timestamp_s": float(timestamp), "width": width, "height": height,
                         "intrinsics": intrinsic, "rgb": rgb,
                         "working_raster_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                         "input": frame, "world_from_camera": None,
                         "pose_status": "unregistered", "pose_source": None})
        last_index, last_timestamp = index, timestamp
    return prepared


def _distortion(frame):
    values = np.asarray(frame["intrinsics"].get("distortion", []), np.float64)
    return values if values.size else None


def _extract_features(frames, maximum: int):
    cv2 = _cv2()
    extractor = cv2.SIFT_create(nfeatures=maximum, contrastThreshold=0.025,
                                edgeThreshold=12, sigma=1.2)
    for frame in frames:
        gray = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2GRAY)
        points, descriptors = extractor.detectAndCompute(gray, None)
        # A hard bound matters even when an OpenCV implementation returns extra
        # features tied at the score threshold.
        points = list(points[:maximum])
        frame["keypoints"] = np.array([point.pt for point in points], np.float64).reshape(-1, 2)
        frame["descriptors"] = None if descriptors is None else descriptors[:maximum]
        frame["sharpness_variance"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _epipolar_filter(first, second, pairs, threshold_px=2.5):
    if not pairs or first["world_from_camera"] is None or second["world_from_camera"] is None:
        return pairs
    cv2 = _cv2()
    transform = np.linalg.inv(second["world_from_camera"]) @ first["world_from_camera"]
    translation = transform[:3, 3]
    if np.linalg.norm(translation) < 1e-6:
        return pairs
    tx, ty, tz = translation
    skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
    essential = skew @ transform[:3, :3]
    pixels_a = first["keypoints"][[p[0] for p in pairs]].reshape(-1, 1, 2)
    pixels_b = second["keypoints"][[p[1] for p in pairs]].reshape(-1, 1, 2)
    rays_a = cv2.undistortPoints(pixels_a, camera_matrix(first["intrinsics"]), _distortion(first)).reshape(-1, 2)
    rays_b = cv2.undistortPoints(pixels_b, camera_matrix(second["intrinsics"]), _distortion(second)).reshape(-1, 2)
    rays_a = np.column_stack([rays_a, np.ones(len(rays_a))])
    rays_b = np.column_stack([rays_b, np.ones(len(rays_b))])
    line_b, line_a = rays_a @ essential.T, rays_b @ essential
    residual = np.abs(np.sum(rays_b * line_b, axis=1))
    norm_a = np.linalg.norm(line_a[:, :2], axis=1)
    norm_b = np.linalg.norm(line_b[:, :2], axis=1)
    focal_a = max(first["intrinsics"]["fx"], first["intrinsics"]["fy"])
    focal_b = max(second["intrinsics"]["fx"], second["intrinsics"]["fy"])
    distance = np.maximum(residual / np.maximum(norm_a, 1e-12) * focal_a,
                          residual / np.maximum(norm_b, 1e-12) * focal_b)
    return [pair for pair, accepted in zip(pairs, distance <= threshold_px) if accepted]


def _match_pair(first, second, ratio, *, geometric_filter=True):
    cv2 = _cv2()
    a, b = first["descriptors"], second["descriptors"]
    if a is None or b is None or len(a) < 2 or len(b) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def accepted(source, target):
        result = {}
        for neighbors in matcher.knnMatch(source, target, k=2):
            if len(neighbors) == 2 and neighbors[0].distance < ratio * neighbors[1].distance:
                match = neighbors[0]
                result[match.queryIdx] = (match.trainIdx, float(match.distance))
        return result

    forward, reverse = accepted(a, b), accepted(b, a)
    pairs = [(i, j, distance) for i, (j, distance) in forward.items()
             if j in reverse and reverse[j][0] == i]
    pairs.sort(key=lambda item: item[2])
    return _epipolar_filter(first, second, pairs) if geometric_filter else pairs


def _rotation_explanation(frames, match_ratio):
    """Check whether image motion can be explained by camera rotation alone.

    This test is independent of marker-derived translations. Small corner
    errors can otherwise turn a pure pan into a fictitious moving baseline.
    Failure to find translation evidence is a conservative request to retake.
    """
    cv2 = _cv2()
    indices = sorted(set(np.linspace(0, len(frames)-1, min(5, len(frames))).astype(int)))
    evaluations = []
    generator = np.random.default_rng(71)
    for a_index, first_index in enumerate(indices):
        for second_index in indices[a_index+1:]:
            first, second = frames[first_index], frames[second_index]
            pairs = _match_pair(first, second, match_ratio, geometric_filter=False)
            if len(pairs) < 20:
                continue
            a = first["keypoints"][[item[0] for item in pairs]]
            b = second["keypoints"][[item[1] for item in pairs]]
            coverage = min(float(np.prod(np.ptp(a, axis=0)) / (first["width"] * first["height"])),
                           float(np.prod(np.ptp(b, axis=0)) / (second["width"] * second["height"])))
            if coverage < 0.05:
                continue

            def undistort(pixels, frame):
                normalized = cv2.undistortPointsIter(
                    pixels.reshape(-1, 1, 2), camera_matrix(frame["intrinsics"]),
                    _distortion(frame), None, None,
                    (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-10)).reshape(-1, 2)
                rays = np.column_stack([normalized, np.ones(len(normalized))])
                return rays / np.linalg.norm(rays, axis=1, keepdims=True), normalized

            rays_a, _ = undistort(a, first)
            rays_b, normalized_b = undistort(b, second)
            focal = np.array([second["intrinsics"]["fx"], second["intrinsics"]["fy"]])

            def fit(chosen, weights=None):
                left, right = rays_a[chosen], rays_b[chosen]
                if weights is not None:
                    right = right * weights[:, None]
                u, _, vt = np.linalg.svd(left.T @ right)
                adjustment = np.eye(3)
                adjustment[2, 2] = np.linalg.det(vt.T @ u.T)
                return vt.T @ adjustment @ u.T

            def errors(rotation):
                predicted = rays_a @ rotation.T
                with np.errstate(divide="ignore", invalid="ignore"):
                    pixels = predicted[:, :2] / predicted[:, 2, None]
                    residual = np.linalg.norm((pixels - normalized_b) * focal, axis=1)
                residual[~np.isfinite(residual) | (predicted[:, 2] <= 0)] = 1e6
                return residual

            choices = [np.arange(len(pairs))]
            choices += [generator.choice(len(pairs), size=3, replace=False) for _ in range(32)]
            best_rotation, best_key = None, (-1, -float("inf"))
            for chosen in choices:
                rotation = fit(chosen)
                residual = errors(rotation)
                key = (int(np.count_nonzero(residual <= 1.5)), -float(np.median(residual)))
                if key > best_key:
                    best_rotation, best_key = rotation, key
            for _ in range(4):
                residual = errors(best_rotation)
                weights = np.minimum(1.0, 1.5 / np.maximum(residual, 1e-8))
                best_rotation = fit(np.arange(len(pairs)), weights)
            residual = errors(best_rotation)
            median = float(np.median(residual))
            fraction = float(np.mean(residual <= 1.5))
            percentile90 = float(np.percentile(residual, 90))
            explains = median <= 0.7 and fraction >= 0.85 and percentile90 <= 2.0
            evaluations.append({"frame_ids": [first["frame_id"], second["frame_id"]],
                                "correspondences": len(pairs), "image_coverage_fraction": coverage,
                                "median_rotation_residual_px": median,
                                "rotation_inlier_fraction": fraction,
                                "rotation_residual_p90_px": percentile90,
                                "explained_by_rotation_only": explains})
    non_rotation = sum(not item["explained_by_rotation_only"] for item in evaluations)
    required_pairs = min(2, len(evaluations)) if evaluations else 1
    return {"adequate_pair_count": len(evaluations), "translation_evidence_pairs": non_rotation,
            "rotation_only_explains_motion": bool(evaluations) and non_rotation == 0,
            "required_translation_evidence_pairs": required_pairs,
            "translation_observed": non_rotation >= required_pairs,
            "method": "robust_rotation_fit_to_calibrated_matched_rays_independent_of_marker_pose",
            "pairs": evaluations}


def _build_tracks(frames, match_ratio):
    """Merge mutual descriptor matches without duplicate observations per view."""
    parents, members = {}, {}

    def find(node):
        if node not in parents:
            parents[node], members[node] = node, {node[0]}
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    def union(a, b):
        a, b = find(a), find(b)
        if a == b or members[a] & members[b]:
            return
        if len(members[a]) < len(members[b]):
            a, b = b, a
        parents[b] = a
        members[a] |= members.pop(b)

    pairs = {(i, j) for i in range(len(frames))
             for j in range(i + 1, min(len(frames), i + 4))}
    # Extra long-baseline links increase the chance of useful parallax while
    # keeping matching bounded. Descriptor matching still has to verify them.
    if len(frames) > 4:
        pairs.update({(0, len(frames) // 2), (0, len(frames) - 1),
                      (len(frames) // 2, len(frames) - 1)})
    matches_count = 0
    for i, j in sorted(pairs):
        matches = _match_pair(frames[i], frames[j], match_ratio)
        matches_count += len(matches)
        for first_keypoint, second_keypoint, _ in matches:
            union((i, first_keypoint), (j, second_keypoint))
    tracks = {}
    for node in parents:
        tracks.setdefault(find(node), []).append(node)
    ordered = [sorted(track) for track in tracks.values() if len(track) >= 2]
    ordered.sort(key=lambda track: (-len(track), track[0]))
    return ordered, matches_count, len(pairs)


def _track_observations(track, frames):
    return [{"frame_id": frames[i]["frame_id"],
             "pixel": frames[i]["keypoints"][keypoint].tolist(),
             "intrinsics": frames[i]["intrinsics"],
             "world_from_camera": frames[i]["world_from_camera"]}
            for i, keypoint in track if frames[i]["world_from_camera"] is not None]


def _triangulate_tracks(tracks, frames, maximum, min_parallax_deg, max_reprojection_px):
    accepted, rejected = {}, Counter()
    # Prefer longer tracks; never exhaust an unbounded dense feature graph.
    for index, track in enumerate(tracks[:maximum * 3]):
        observations = _track_observations(track, frames)
        if len(observations) < 2:
            rejected["insufficient_registered_observations"] += 1
            continue
        result = triangulate_track(observations, min_parallax_deg=min_parallax_deg,
                                   max_reprojection_px=max_reprojection_px, min_views=2)
        if result["accepted"]:
            accepted[index] = result
            if len(accepted) >= maximum:
                break
        else:
            rejected[result.get("reason", "triangulation_failed")] += 1
    return accepted, rejected


def _register_from_map(frame_number, frames, tracks, points):
    """Recover a camera only from features already in the anchored metric map."""
    cv2 = _cv2()
    frame = frames[frame_number]
    world, image = [], []
    for index, point in points.items():
        for i, keypoint in tracks[index]:
            if i == frame_number:
                world.append(point["point_world_m"])
                image.append(frame["keypoints"][keypoint])
                break
    if len(world) < 8:
        return False
    world, image = np.asarray(world, np.float64), np.asarray(image, np.float64)
    image_spread = np.ptp(image, axis=0)
    if np.prod(image_spread) < 0.005 * frame["width"] * frame["height"]:
        return False
    try:
        found, rvec, tvec, inliers = cv2.solvePnPRansac(
            world, image, camera_matrix(frame["intrinsics"]), _distortion(frame),
            iterationsCount=150, reprojectionError=2.5, confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return False
    if not found or inliers is None or len(inliers) < 8 or len(inliers) < 0.5 * len(world):
        return False
    selected = inliers.reshape(-1)
    try:
        rvec, tvec = cv2.solvePnPRefineLM(world[selected], image[selected],
                                        camera_matrix(frame["intrinsics"]),
                                        _distortion(frame), rvec, tvec)
    except cv2.error:
        return False
    rotation, _ = cv2.Rodrigues(rvec)
    camera_points = (rotation @ world[selected].T).T + tvec.reshape(3)
    if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 0):
        return False
    projected, _ = cv2.projectPoints(world[selected], rvec, tvec,
                                    camera_matrix(frame["intrinsics"]), _distortion(frame))
    residuals = np.linalg.norm(projected.reshape(-1, 2) - image[selected], axis=1)
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    if not math.isfinite(rmse) or rmse > 2.0:
        return False
    pose = np.eye(4)
    pose[:3, :3] = rotation.T
    pose[:3, 3] = -rotation.T @ tvec.reshape(3)
    validate_pose(pose)
    frame.update(world_from_camera=pose, pose_status="registered",
                 pose_source="metric_map_pnp", pose_inliers=int(len(selected)),
                 pose_reprojection_rmse_px=rmse)
    return True


def _native_poses(frames):
    world_ids = set()
    for frame in frames:
        original = frame["input"]
        if original.get("pose_units") != "m":
            raise ValueError("native poses must explicitly declare pose_units='m'")
        world_id = original.get("world_id")
        if not isinstance(world_id, str) or not world_id or len(world_id) > 128:
            raise ValueError("native frames require a nonempty bounded world_id")
        world_ids.add(world_id)
        if original.get("tracking_state") not in ("normal", "tracking"):
            frame["pose_status"] = "tracking_unavailable"
            continue
        pose = validate_pose(original.get("world_from_camera"))
        frame.update(world_from_camera=np.asarray(pose, np.float64),
                     pose_status="registered", pose_source="native_metric_pose")
    if len(world_ids) != 1:
        raise ValueError("native frames must share one uninterrupted world coordinate system")
    return next(iter(world_ids))


def _refine_reference_map(frames, tracks, points, reference, *, maximum_points=180):
    """Jointly refine a bounded map while holding the metric marker fixed.

    Independent planar poses can jitter substantially with subpixel corner
    noise. Shared scene features constrain camera motion across views, while
    the measured marker prevents scale drift. The refinement is accepted only
    when residuals improve, depths stay positive and marker fit stays bounded.
    """
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    cv2 = _cv2()
    registered = [i for i, frame in enumerate(frames) if frame["world_from_camera"] is not None]
    marker_frames = [i for i in registered if frames[i].get("reference_detection", {}).get("status") == "found"]
    if len(marker_frames) < 2 or len(points) < 20:
        return {"attempted": False, "accepted": False, "reason": "insufficient_anchored_map"}
    candidates = sorted(points, key=lambda index: (-len(points[index].get("observation_frame_ids", [])), index))
    selected = candidates[:maximum_points]
    camera_indices = {frame_index: i for i, frame_index in enumerate(registered)}
    observations = []
    for point_index, track_index in enumerate(selected):
        retained = set(points[track_index]["observation_frame_ids"])
        for frame_index, keypoint in tracks[track_index]:
            if frames[frame_index]["frame_id"] in retained:
                observations.append((camera_indices[frame_index], point_index,
                                     frames[frame_index]["keypoints"][keypoint]))
    if len(observations) < 60:
        return {"attempted": False, "accepted": False, "reason": "insufficient_refinement_observations"}
    pose_parameters = []
    for frame_index in registered:
        camera_from_world = np.linalg.inv(frames[frame_index]["world_from_camera"])
        rotation_vector, _ = cv2.Rodrigues(camera_from_world[:3, :3])
        pose_parameters.extend(np.r_[rotation_vector.reshape(3), camera_from_world[:3, 3]])
    n_cameras, n_points = len(registered), len(selected)
    xyz = np.asarray([points[index]["point_world_m"] for index in selected], np.float64)
    start = np.r_[pose_parameters, xyz.reshape(-1)]
    camera_of_observation = np.asarray([item[0] for item in observations], int)
    point_of_observation = np.asarray([item[1] for item in observations], int)
    observed_pixels = np.asarray([item[2] for item in observations], np.float64)
    marker_points = reference_object_points(reference["side_length_m"])
    blocks = []
    row_offset = 0
    for camera_index, frame_index in enumerate(registered):
        indices = np.flatnonzero(camera_of_observation == camera_index)
        blocks.append((camera_index, frame_index, indices, row_offset))
        row_offset += 2 * len(indices)
    marker_blocks = []
    for frame_index in marker_frames:
        marker_blocks.append((camera_indices[frame_index], frame_index, row_offset))
        row_offset += 8
    sparsity = lil_matrix((row_offset, len(start)), dtype=np.uint8)
    for camera_index, _, indices, offset in blocks:
        for j, observation_index in enumerate(indices):
            rows = slice(offset + 2*j, offset + 2*j + 2)
            sparsity[rows, 6*camera_index:6*camera_index+6] = 1
            point_index = point_of_observation[observation_index]
            point_offset = 6*n_cameras + 3*point_index
            sparsity[rows, point_offset:point_offset+3] = 1
    for camera_index, _, offset in marker_blocks:
        sparsity[offset:offset+8, 6*camera_index:6*camera_index+6] = 1

    def residual(parameters):
        cameras = parameters[:6*n_cameras].reshape(n_cameras, 6)
        world_points = parameters[6*n_cameras:].reshape(n_points, 3)
        values = np.empty(row_offset, np.float64)
        for camera_index, frame_index, indices, offset in blocks:
            if not len(indices):
                continue
            frame = frames[frame_index]
            camera = cameras[camera_index]
            projected, _ = cv2.projectPoints(world_points[point_of_observation[indices]],
                        camera[:3], camera[3:], camera_matrix(frame["intrinsics"]), _distortion(frame))
            values[offset:offset+2*len(indices)] = (projected.reshape(-1, 2) - observed_pixels[indices]).reshape(-1)
        for camera_index, frame_index, offset in marker_blocks:
            frame = frames[frame_index]
            camera = cameras[camera_index]
            projected, _ = cv2.projectPoints(marker_points, camera[:3], camera[3:],
                            camera_matrix(frame["intrinsics"]), _distortion(frame))
            observed = np.asarray(frame["reference_detection"]["corners_px"], np.float64)
            # Marker corners are an independent metric anchor, weighted twice
            # relative to a typical feature observation in this baseline.
            values[offset:offset+8] = 2.0 * (projected.reshape(-1, 2) - observed).reshape(-1)
        return values

    initial = residual(start)
    initial_rmse = float(np.sqrt(np.mean(initial**2)))
    try:
        fitted = least_squares(residual, start, jac_sparsity=sparsity.tocsr(),
                    method="trf", loss="soft_l1", f_scale=1.0, x_scale="jac",
                    max_nfev=35, ftol=1e-5, xtol=1e-6, gtol=1e-6)
    except (ValueError, RuntimeError, cv2.error):
        return {"attempted": True, "accepted": False, "reason": "refinement_solver_failed"}
    final = residual(fitted.x)
    final_rmse = float(np.sqrt(np.mean(final**2)))
    result = {"attempted": True, "accepted": False, "point_count": n_points,
              "initial_weighted_component_rmse_px": initial_rmse,
              "final_weighted_component_rmse_px": final_rmse,
              "function_evaluations": int(fitted.nfev),
              "reason": "refinement_did_not_improve"}
    if not np.isfinite(fitted.x).all() or not math.isfinite(final_rmse) or final_rmse >= initial_rmse * .995:
        return result
    cameras = fitted.x[:6*n_cameras].reshape(n_cameras, 6)
    fitted_points = fitted.x[6*n_cameras:].reshape(n_points, 3)
    poses = {}
    for camera_index, frame_index, indices, _ in blocks:
        rotation, _ = cv2.Rodrigues(cameras[camera_index, :3])
        translation = cameras[camera_index, 3:]
        camera_points = (rotation @ fitted_points[point_of_observation[indices]].T).T + translation
        if np.any(camera_points[:, 2] <= 0.001):
            result["reason"] = "refinement_invalid_depth"
            return result
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rotation.T, -rotation.T @ translation
        poses[frame_index] = transform
    marker_errors = {}
    for _, frame_index, offset in marker_blocks:
        marker_rmse = float(np.sqrt(np.mean(np.sum((final[offset:offset+8].reshape(4, 2) / 2)**2, axis=1))))
        old = frames[frame_index]["reference_detection"]["reprojection_rmse_px"]
        if marker_rmse > max(1.0, 1.5 * old):
            result["reason"] = "refinement_reference_mismatch"
            return result
        marker_errors[frame_index] = marker_rmse
    for frame_index, transform in poses.items():
        frames[frame_index]["world_from_camera"] = transform
        frames[frame_index]["pose_refined"] = True
        if frame_index in marker_errors:
            frames[frame_index]["pose_reprojection_rmse_px"] = marker_errors[frame_index]
    result.update(accepted=True, reason="metric_marker_and_feature_joint_refinement")
    return result


POINT_RELATIVE_PRECISION = 0.02
POINT_MINIMUM_VIEWS = 3
POINT_MINIMUM_NEIGHBORS = 3


def _verify_points(points, frames_by_id, relative_precision=POINT_RELATIVE_PRECISION):
    """Split triangulated points into measurement-grade and withheld.

    Wrong correspondences, not pixel noise, cause the gross errors. The worst
    are scale-space phantoms: SIFT blob centres on blank surfaces whose
    position is set by edges at different depths. Under a sideways sweep a
    blend of two depths moves exactly like one point, so it passes epipolar,
    reprojection and photometric checks and triangulates in empty space.

    One precision target, rho (a fraction of the camera-to-point range),
    sets all three requirements:
    * views >= 3, so every point has a redundant observation;
    * parallax >= 1/(f*rho) rad, so a one-pixel matching error moves depth by
      at most rho (4.8 deg at f=600 px, about 2 deg for a 1300 px phone frame);
    * >= 3 other triangulated points within rho*range: a real surface point
      has neighbours on its surface, a phantom floats in empty space.

    The neighbour test is a prior, not evidence: an isolated real point is
    withheld too. That is the intended trade for measurement, which must not
    rest on a lone point. Withheld points are kept, with reasons, for display.
    """
    from scipy.spatial import cKDTree

    if not points:
        return [], []
    xyz = np.asarray([p["point_world_m"] for p in points], np.float64)
    ranges, focal = [], []
    for point, x in zip(points, xyz):
        centres = [frames_by_id[o["frame_id"]]["world_from_camera"][:3, 3] for o in point["observations"]]
        ranges.append(float(np.median([np.linalg.norm(x - c) for c in centres])))
        focal.append(max(max(frames_by_id[o["frame_id"]]["intrinsics"]["fx"],
                             frames_by_id[o["frame_id"]]["intrinsics"]["fy"]) for o in point["observations"]))
    tree = cKDTree(xyz)
    verified, withheld = [], []
    for point, x, distance, f in zip(points, xyz, ranges, focal):
        neighbours = len(tree.query_ball_point(x, relative_precision * distance)) - 1
        required_parallax = math.degrees(1.0 / (f * relative_precision))
        reasons = []
        if len(point["observations"]) < POINT_MINIMUM_VIEWS:
            reasons.append("fewer_than_three_views")
        if point["max_parallax_deg"] < required_parallax:
            reasons.append("parallax_below_precision_target")
        if neighbours < POINT_MINIMUM_NEIGHBORS:
            reasons.append("no_neighbouring_surface_points")
        point["support"] = {"views": len(point["observations"]), "range_m": distance,
                            "required_parallax_deg": required_parallax,
                            "neighbours_within_precision": neighbours,
                            "relative_precision": relative_precision,
                            "verified": not reasons, "withheld_reasons": reasons}
        (withheld if reasons else verified).append(point)
    return verified, withheld


def reconstruct_frames(frames, intrinsics=None, reference=None, *,
                       pose_source: str = "reference", max_frames: int = 30,
                       max_features: int = 1200, max_points: int = 1500,
                       min_parallax_deg: float = 1.0,
                       max_reprojection_px: float = 2.5,
                       match_ratio: float = 0.72,
                       minimum_points: int = 25,
                       refine_poses: bool = True) -> dict:
    """Reconstruct visible surface points in real units from calibrated frames.

    Parameters are bounded to keep the CPU baseline usable. Intrinsics may be
    one exact fixed-camera profile, a mapping keyed by frame_index, or the
    per-frame ``intrinsics`` field. Imported/decoded video must not silently
    reuse calibration from a different resolution, crop, lens, or orientation.

    ``pose_source='reference'`` automatically detects the configured marker.
    ``pose_source='native'`` trusts an explicit host-provided, metric, continuous
    OpenCV-coordinate pose stream; it does not infer native pose credibility.
    Native frames additionally require pose_units, world_id and tracking_state.

    Metric points are sparse samples of visible surfaces. Their extrema do not
    establish complete object dimensions or enclosed volume. Output statuses
    never indicate that an inspected object is good, defective, or accepted.
    """
    _cv2()
    if type(max_frames) is not int or not 2 <= max_frames <= MAX_FRAMES:
        raise ValueError("max_frames must be an integer from 2 to 30")
    if type(max_features) is not int or not 100 <= max_features <= 2500:
        raise ValueError("max_features must be an integer from 100 to 2500")
    if type(max_points) is not int or not 25 <= max_points <= 5000:
        raise ValueError("max_points must be an integer from 25 to 5000")
    if type(minimum_points) is not int or not 5 <= minimum_points <= max_points:
        raise ValueError("minimum_points must be an integer from 5 to max_points")
    if (isinstance(min_parallax_deg, bool) or not isinstance(min_parallax_deg, (int, float))
            or not math.isfinite(min_parallax_deg) or not 0.5 <= min_parallax_deg <= 15):
        raise ValueError("min_parallax_deg must be from 0.5 to 15")
    if (isinstance(max_reprojection_px, bool) or not isinstance(max_reprojection_px, (int, float))
            or not math.isfinite(max_reprojection_px) or not 0.2 <= max_reprojection_px <= 5):
        raise ValueError("max_reprojection_px must be from 0.2 to 5")
    if (isinstance(match_ratio, bool) or not isinstance(match_ratio, (int, float))
            or not math.isfinite(match_ratio) or not 0.4 <= match_ratio <= 0.85):
        raise ValueError("match_ratio must be from 0.4 to 0.85")
    if pose_source not in ("reference", "native"):
        raise ValueError("pose_source must be reference or native")
    if pose_source == "native" and reference is not None:
        raise ValueError("native mode uses host metric scale; use reference mode to anchor scale to a verified marker")
    if type(refine_poses) is not bool:
        raise ValueError("refine_poses must be a boolean")
    prepared = _prepare_frames(frames, intrinsics, max_frames=max_frames)
    reference_spec, world_id = None, None
    if pose_source == "reference":
        reference_spec = validate_reference(reference)
        for frame in prepared:
            detected = detect_reference(frame["rgb"], frame["intrinsics"], reference_spec)
            frame["reference_detection"] = detected
            if detected["status"] == "found":
                frame.update(world_from_camera=np.asarray(detected["world_from_camera"], np.float64),
                             pose_status="registered", pose_source="verified_reference",
                             pose_reprojection_rmse_px=detected["reprojection_rmse_px"])
            else:
                frame["pose_status"] = detected["reason"]
        # A dictionary ID does not identify one physical printed marker across
        # captures. Bind this world to its own evidence/calibration sequence;
        # independent scans must never be merged merely because IDs match.
        world_identity = {"reference": reference_spec,
                          "frames": [{"sha256": frame["working_raster_sha256"],
                                      "intrinsics": frame["intrinsics"],
                                      "timestamp_s": frame["timestamp_s"]} for frame in prepared]}
        world_digest = hashlib.sha256(json.dumps(world_identity, sort_keys=True,
                                                separators=(",", ":")).encode()).hexdigest()[:24]
        world_id = f"marker-map:{reference_spec['dictionary']}:{reference_spec['marker_id']}:{world_digest}"
    else:
        world_id = _native_poses(prepared)

    _extract_features(prepared, max_features)
    motion_evidence = _rotation_explanation(prepared, match_ratio)
    tracks, match_count, pair_count = _build_tracks(prepared, match_ratio)
    if motion_evidence["translation_observed"]:
        points, rejected = _triangulate_tracks(tracks, prepared, max_points,
                                               min_parallax_deg, max_reprojection_px)
    else:
        points, rejected = {}, Counter({"no_independent_translation_evidence": len(tracks)})
    # Marker visibility can end after initialization. Each extension must be
    # connected to the existing map; no independently scaled map is merged.
    for _ in range(3):
        registered = False
        for number, frame in enumerate(prepared):
            if frame["world_from_camera"] is None and frame["pose_status"] != "tracking_unavailable":
                registered = _register_from_map(number, prepared, tracks, points) or registered
        if not registered:
            break
        points, rejected = _triangulate_tracks(tracks, prepared, max_points,
                                               min_parallax_deg, max_reprojection_px)

    refinement = {"attempted": False, "accepted": False,
                  "reason": "native_poses_preserved" if pose_source == "native" else "disabled"}
    if pose_source == "reference" and refine_poses:
        refinement = _refine_reference_map(prepared, tracks, points, reference_spec)
        if refinement["accepted"]:
            points, rejected = _triangulate_tracks(tracks, prepared, max_points,
                                                  min_parallax_deg, max_reprojection_px)

    serialized_points = []
    for index, result in points.items():
        retained = set(result.get("observation_frame_ids", []))
        observations, colors = [], []
        for i, keypoint in tracks[index]:
            frame = prepared[i]
            if frame["world_from_camera"] is None or frame["frame_id"] not in retained:
                continue
            pixel = frame["keypoints"][keypoint]
            observations.append({"frame_id": frame["frame_id"], "pixel": pixel.tolist()})
            x = int(np.clip(round(float(pixel[0])), 0, frame["width"] - 1))
            y = int(np.clip(round(float(pixel[1])), 0, frame["height"] - 1))
            colors.append(frame["rgb"][y, x])
        serialized_points.append({"point_id": f"p{index}",
                                  "point_world_m": result["point_world_m"],
                                  "observations": observations,
                                  "reprojection_rmse_px": result["reprojection_rmse_px"],
                                  "max_parallax_deg": result["max_parallax_deg"],
                                  "color_rgb": np.median(colors, axis=0).astype(int).tolist(),
                                  "measurement_basis": "calibrated_multiview_triangulation"})
    triangulated_count = len(serialized_points)
    serialized_points, withheld_points = _verify_points(
        serialized_points, {frame["frame_id"]: frame for frame in prepared})

    positions = [frame["world_from_camera"][:3, 3] for frame in prepared
                 if frame["world_from_camera"] is not None]
    baseline = max((float(np.linalg.norm(a - b)) for a in positions for b in positions), default=0.0)
    minimum_baseline = max(0.005, reference_spec["side_length_m"] * 0.05) if reference_spec else 0.01
    sufficient = (len(positions) >= 2 and baseline >= minimum_baseline
                  and len(serialized_points) >= minimum_points
                  and motion_evidence["translation_observed"])
    reasons = []
    if len(positions) < 2:
        reasons.append("insufficient_registered_views")
    if baseline < minimum_baseline:
        reasons.append("insufficient_camera_translation")
    if triangulated_count < minimum_points:
        reasons.append("insufficient_triangulated_surface_points")
    elif len(serialized_points) < minimum_points:
        reasons.append("insufficient_verified_surface_points")
    if motion_evidence["rotation_only_explains_motion"]:
        reasons.append("image_motion_explained_by_camera_rotation")
    elif not motion_evidence["translation_observed"]:
        reasons.append("insufficient_independent_translation_evidence")
    if not sufficient:
        # Partial geometry remains inspectable but is explicitly ineligible for
        # measurement release. A root consumer must preserve this status.
        guidance = "Retake: keep the verified reference visible initially, move sideways, keep the scene still, and include textured surfaces."
    else:
        guidance = "Review visible surface coverage and capture another view for any unobserved feature."
    serialized_frames = []
    for frame in prepared:
        item = {key: frame[key] for key in ("frame_id", "frame_index", "timestamp_s",
                "width", "height", "intrinsics", "working_raster_sha256", "pose_status", "pose_source")}
        item["world_from_camera"] = (None if frame["world_from_camera"] is None
                                      else frame["world_from_camera"].tolist())
        item["feature_count"] = len(frame["keypoints"])
        item["sharpness_variance"] = frame["sharpness_variance"]
        for key in ("reference_detection", "pose_inliers", "pose_reprojection_rmse_px", "pose_refined"):
            if key in frame:
                item[key] = frame[key]
        serialized_frames.append(item)
    parallax = [point["max_parallax_deg"] for point in serialized_points]
    errors = [point["reprojection_rmse_px"] for point in serialized_points]
    return {
        "schema_version": SCHEMA, "status": "reconstructed" if sufficient else "retake",
        "mode": "spatial_inspection", "units": "m", "world_id": world_id,
        "world_coordinate_convention": ("marker_x_right_y_up_z_out" if pose_source == "reference"
                                         else "host_world_opencv_camera_axes"),
        "camera_coordinate_convention": "opencv_x_right_y_down_z_forward",
        "pose_source": pose_source, "reference": reference_spec,
        "scale_source": ("verified_marker_dimension" if pose_source == "reference" else "native_metric_pose"),
        "frames": serialized_frames, "points": serialized_points,
        "withheld_points": withheld_points,
        "quality": {
            "registered_frame_count": len(positions), "input_frame_count": len(prepared),
            "reference_frame_count": sum(frame["pose_source"] == "verified_reference" for frame in prepared),
            "pnp_frame_count": sum(frame["pose_source"] == "metric_map_pnp" for frame in prepared),
            "translation_baseline_m": baseline, "minimum_translation_baseline_m": minimum_baseline,
            "triangulated_point_count": triangulated_count,
            "verified_point_count": len(serialized_points),
            "withheld_point_count": len(withheld_points),
            "point_verification": {
                "method": "views_parallax_and_neighbour_support",
                "relative_precision": POINT_RELATIVE_PRECISION,
                "minimum_views": POINT_MINIMUM_VIEWS,
                "minimum_neighbours": POINT_MINIMUM_NEIGHBORS,
                "withheld_reason_counts": dict(Counter(reason for point in withheld_points
                                                       for reason in point["support"]["withheld_reasons"])),
            },
            "candidate_track_count": len(tracks),
            "matched_feature_pairs": match_count, "evaluated_frame_pairs": pair_count,
            "median_parallax_deg": float(np.median(parallax)) if parallax else None,
            "minimum_parallax_deg": float(min_parallax_deg),
            "median_reprojection_rmse_px": float(np.median(errors)) if errors else None,
            "rejected_tracks": dict(rejected), "failure_reasons": reasons,
            "pose_refinement": refinement,
            "motion_evidence": motion_evidence,
            "measurement_eligible": sufficient, "complete_object_coverage": False,
            "accuracy_verified": False, "guidance": guidance,
        },
        "review_required": True, "validation_status": "unvalidated_for_real_device_accuracy",
        "warnings": [
            "Sparse points describe observed surfaces; they do not establish full object dimensions, hidden geometry, or volume.",
            "The reference and inspected scene must stay still while the camera moves; moving items can invalidate geometry.",
            "Repeated views are correlated observations, not independently approved inspection examples.",
            "Reprojection and parallax checks are internal consistency checks, not a physical accuracy guarantee.",
            "Only 'points' are released for measurement; 'withheld_points' failed multi-view verification and must not be measured.",
        ],
    }
