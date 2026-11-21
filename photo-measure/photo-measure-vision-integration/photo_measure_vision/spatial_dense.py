"""Optional bounded dense stereo for two calibrated views of a static scene.

This is a CPU StereoSGBM surface observation, not a completed mesh or a defect
classifier. The caller supplies two exact RGB rasters and their metric camera
poses. The implementation rectifies the views, checks both disparity directions,
rejects weak texture and unsupported depth, and returns coloured visible points
with observations mapped back into each original raster.

Output remains unvalidated for physical accuracy. Occlusion, reflections,
repeated textures, rolling shutter, moving objects and pose/calibration error
can still create incorrect depth. Reprojection and disparity consistency do
not constitute a measurement confidence interval.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .spatial_geometry import camera_matrix, validate_intrinsics, validate_pose


def _frame(frame: dict) -> dict:
    if not isinstance(frame, dict):
        raise ValueError("dense frame must be an object")
    image = np.asarray(frame.get("image"))
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or
            min(image.shape[:2]) < 32 or max(image.shape[:2]) > 4096):
        raise ValueError("dense image must be an RGB uint8 raster with each side between 32 and 4096")
    intrinsics = validate_intrinsics(frame.get("intrinsics"), (image.shape[1], image.shape[0]))
    pose = validate_pose(frame.get("world_from_camera"))
    frame_id = frame.get("frame_id")
    if isinstance(frame_id, bool) or not isinstance(frame_id, (str, int)):
        raise ValueError("dense frame needs a string or integer frame_id")
    return {"image": image, "intrinsics": intrinsics, "pose": pose, "frame_id": frame_id}


def reconstruct_dense_pair(first_frame: dict, second_frame: dict, *, max_width: int = 640,
                           max_points: int = 10000, num_disparities: int = 128,
                           block_size: int = 5, min_depth_m: float = 0.05,
                           max_depth_m: float = 20.0,
                           min_parallax_deg: float = 1.0) -> dict:
    """Return a JSON-safe point cloud or an explicit retake/rejection outcome.

    Frames provide ``image`` (RGB uint8 array or PIL RGB image), ``intrinsics``,
    ``world_from_camera`` (OpenCV convention), and ``frame_id``. Input rasters
    must have equal dimensions; intrinsics may differ. ``max_width`` bounds the
    longest rectified side, including portrait captures. At most 10,000 returned
    points and 768 by 768 processing pixels are permitted in this prototype.

    Signed disparities support either camera order. Predominantly vertical
    stereo is transposed only for matching, then returned to its original
    rectified geometry before the OpenCV Q matrix is applied.
    """
    import cv2

    for value, low, high, name in ((max_width, 64, 768, "max_width"),
                                    (max_points, 16, 10000, "max_points"),
                                    (num_disparities, 16, 256, "num_disparities"),
                                    (block_size, 3, 11, "block_size")):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer between {low} and {high}")
    if num_disparities % 16:
        raise ValueError("num_disparities must be divisible by 16")
    if block_size % 2 != 1:
        raise ValueError("block_size must be odd")
    for value, name in ((min_depth_m, "min_depth_m"), (max_depth_m, "max_depth_m"),
                        (min_parallax_deg, "min_parallax_deg")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if max_depth_m <= min_depth_m or min_parallax_deg >= 90:
        raise ValueError("depth interval or minimum parallax is invalid")
    base = {"accepted": False, "reason": None, "points": [],
            "method": "calibrated_stereo_sgbm", "validation_status": "unvalidated",
            "review_required": True, "coverage": "observed_surfaces_only",
            "warnings": ["Dense stereo observes visible textured surfaces; it does not recover hidden geometry.",
                         "Disparity consistency is not a calibrated physical uncertainty or a defect verdict."]}

    def reject(reason: str, **fields: Any) -> dict:
        return {**base, "reason": reason, **fields}

    try:
        first, second = _frame(first_frame), _frame(second_frame)
    except ValueError as exc:
        return reject("invalid_frames", detail=str(exc))
    if first["frame_id"] == second["frame_id"]:
        return reject("duplicate_frame")
    if first["image"].shape != second["image"].shape:
        return reject("raster_dimensions_differ")
    pose0, pose1 = first["pose"], second["pose"]
    relative_rotation = pose1[:3, :3].T @ pose0[:3, :3]
    relative_translation = pose1[:3, :3].T @ (pose0[:3, 3]-pose1[:3, 3])
    baseline = float(np.linalg.norm(relative_translation))
    if baseline <= 1e-5:
        return reject("no_translation", quality={"baseline_m": baseline})
    angle = float(np.degrees(np.arccos(np.clip((np.trace(relative_rotation)-1)/2, -1, 1))))
    if angle > 45:
        return reject("view_rotation_too_large", quality={"relative_rotation_deg": angle})
    height, width = first["image"].shape[:2]
    scale = min(1.0, max_width/max(width, height))
    out_size = (max(32, int(round(width*scale))), max(32, int(round(height*scale))))
    k0, k1 = camera_matrix(first["intrinsics"]), camera_matrix(second["intrinsics"])
    d0, d1 = np.asarray(first["intrinsics"]["distortion"]), np.asarray(second["intrinsics"]["distortion"])
    d0 = d0 if d0.size else None
    d1 = d1 if d1.size else None
    try:
        r0, r1, p0, p1, q, _, _ = cv2.stereoRectify(
            k0, d0, k1, d1, (width, height), relative_rotation, relative_translation,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0, newImageSize=out_size)
        if not all(np.isfinite(value).all() for value in (r0, r1, p0, p1, q)):
            return reject("rectification_failed")
        map0x, map0y = cv2.initUndistortRectifyMap(k0, d0, r0, p0[:3, :3], out_size, cv2.CV_32FC1)
        map1x, map1y = cv2.initUndistortRectifyMap(k1, d1, r1, p1[:3, :3], out_size, cv2.CV_32FC1)
        image0 = cv2.remap(first["image"], map0x, map0y, cv2.INTER_LINEAR)
        image1 = cv2.remap(second["image"], map1x, map1y, cv2.INTER_LINEAR)
        gray0, gray1 = cv2.cvtColor(image0, cv2.COLOR_RGB2GRAY), cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
        axis = 0 if abs(p1[0, 3]) >= abs(p1[1, 3]) else 1
        vertical = axis == 1
        translation_term = float(p1[axis, 3])
        if abs(translation_term) < 1e-8:
            return reject("rectification_failed")
        # The requested search width is reduced for very small source images.
        match_width = out_size[1] if vertical else out_size[0]
        count = min(num_disparities, ((match_width//2)//16)*16)
        if count < 16:
            return reject("raster_too_small")
        positive = translation_term < 0
        minimum = 0 if positive else -count+1
        right_minimum = -minimum-count+1

        def matcher(minimum_disparity: int):
            return cv2.StereoSGBM_create(
                minDisparity=minimum_disparity, numDisparities=count,
                blockSize=block_size, P1=8*block_size*block_size,
                P2=32*block_size*block_size, disp12MaxDiff=1,
                uniquenessRatio=12, speckleWindowSize=50, speckleRange=1,
                preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

        work0 = np.ascontiguousarray(gray0.T if vertical else gray0)
        work1 = np.ascontiguousarray(gray1.T if vertical else gray1)
        disparity = matcher(minimum).compute(work0, work1).astype(np.float32)/16.0
        right_disparity = matcher(right_minimum).compute(work1, work0).astype(np.float32)/16.0
        if vertical:
            disparity, right_disparity = disparity.T.copy(), right_disparity.T.copy()
        yy, xx = np.indices(disparity.shape, dtype=np.float32)
        corresponding_x = xx if vertical else xx-disparity
        corresponding_y = yy-disparity if vertical else yy
        sampled_right = cv2.remap(right_disparity, corresponding_x, corresponding_y,
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=right_minimum-1)
        consistency_error = np.abs(disparity+sampled_right)
        valid = ((disparity > minimum-1) & (sampled_right > right_minimum-1) &
                 (np.abs(disparity) >= 0.75) & (consistency_error <= 1.0) &
                 (corresponding_x >= block_size) & (corresponding_x < out_size[0]-block_size) &
                 (corresponding_y >= block_size) & (corresponding_y < out_size[1]-block_size))
        valid &= disparity > 0 if positive else disparity < 0
        # Require valid source pixels for both complete matching patches.
        margin = float(block_size)
        source_valid0 = ((map0x >= margin) & (map0x < width-margin) &
                         (map0y >= margin) & (map0y < height-margin))
        source_valid1 = ((map1x >= margin) & (map1x < width-margin) &
                         (map1y >= margin) & (map1y < height-margin)).astype(np.uint8)
        supported1 = cv2.remap(source_valid1, corresponding_x, corresponding_y,
                              cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
        valid &= source_valid0 & supported1

        def texture(image: np.ndarray) -> np.ndarray:
            values = image.astype(np.float32)
            mean = cv2.boxFilter(values, -1, (9, 9))
            return cv2.boxFilter(values*values, -1, (9, 9))-mean*mean

        texture0, texture1 = texture(gray0), texture(gray1)
        texture1 = cv2.remap(texture1, corresponding_x, corresponding_y, cv2.INTER_LINEAR)
        valid &= (texture0 >= 25) & (texture1 >= 25)
        rectified_points = cv2.reprojectImageTo3D(disparity, q, handleMissingValues=False)
        finite_points = np.isfinite(rectified_points).all(axis=2)
        # Zero-disparity pixels can map to infinity. Keep them invalid and use
        # harmless placeholders during the batched rigid transforms.
        rectified_points = np.where(finite_points[:, :, None], rectified_points, 0)
        # R0 maps original camera 0 into rectified camera 0. Row vectors invert
        # that transform by multiplying R0, then enter the world frame.
        camera0_points = rectified_points @ r0
        world_points = camera0_points @ pose0[:3, :3].T + pose0[:3, 3]
        camera1_points = (world_points-pose1[:3, 3]) @ pose1[:3, :3]
        valid &= (finite_points & np.isfinite(world_points).all(axis=2) &
                  (camera0_points[:, :, 2] >= min_depth_m) &
                  (camera0_points[:, :, 2] <= max_depth_m) &
                  (camera1_points[:, :, 2] >= min_depth_m) &
                  (camera1_points[:, :, 2] <= max_depth_m))
        ray0, ray1 = world_points-pose0[:3, 3], world_points-pose1[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            cosine = np.sum(ray0*ray1, axis=2)/(np.linalg.norm(ray0, axis=2)*np.linalg.norm(ray1, axis=2))
        parallax = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        valid &= np.isfinite(parallax) & (parallax >= min_parallax_deg)
        support = int(np.count_nonzero(valid))
        quality = {"baseline_m": baseline, "relative_rotation_deg": angle,
                   "rectified_width": out_size[0], "rectified_height": out_size[1],
                   "vertical_stereo": vertical, "disparity_sign": 1 if positive else -1,
                   "num_disparities": count, "supported_pixels": support,
                   "supported_fraction": support/valid.size,
                   "left_right_threshold_px": 1.0}
        if support < 64:
            return reject("insufficient_surface_support", quality=quality)
        indices = np.flatnonzero(valid)
        if len(indices) > max_points:
            indices = indices[np.linspace(0, len(indices)-1, max_points, dtype=int)]
        source1x = cv2.remap(map1x, corresponding_x, corresponding_y, cv2.INTER_LINEAR)
        source1y = cv2.remap(map1y, corresponding_x, corresponding_y, cv2.INTER_LINEAR)
        rows, columns = np.unravel_index(indices, valid.shape)
        points = []
        for row, column in zip(rows, columns):
            source_pixel = [float(map0x[row, column]), float(map0y[row, column])]
            observations = [{"frame_id": first["frame_id"], "pixel": source_pixel},
                            {"frame_id": second["frame_id"],
                             "pixel": [float(source1x[row, column]), float(source1y[row, column])]}]
            points.append({"point_world_m": world_points[row, column].tolist(),
                           "color_rgb": image0[row, column].tolist(),
                           "frame_id": first["frame_id"], "pixel": source_pixel,
                           "observations": observations,
                           "camera_distance_m": float(np.linalg.norm(camera0_points[row, column])),
                           "parallax_deg": float(parallax[row, column]),
                           "left_right_error_px": float(consistency_error[row, column])})
        quality.update(returned_points=len(points),
                       median_left_right_error_px=float(np.median(consistency_error[valid])),
                       median_parallax_deg=float(np.median(parallax[valid])))
        return {**base, "accepted": True, "reason": "accepted", "points": points,
                "frame_ids": [first["frame_id"], second["frame_id"]], "quality": quality}
    except cv2.error as exc:
        return reject("stereo_processing_failed", detail=str(exc).splitlines()[0])
