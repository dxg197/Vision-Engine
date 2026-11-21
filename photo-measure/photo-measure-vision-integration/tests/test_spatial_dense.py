"""Synthetic metric plane fixtures exercise stereo sign and coordinate mapping."""
import json
import unittest

import numpy as np

from photo_measure_vision.spatial_dense import reconstruct_dense_pair
from photo_measure_vision.spatial_geometry import camera_matrix

try:
    import cv2
except ImportError:
    cv2 = None


def plane_frames(center=(0.1, 0, 0), rotation_vector=(0, 0, 0), texture=True):
    width, height = 320, 240
    intrinsics = {"fx": 320.0, "fy": 320.0, "cx": 159.5, "cy": 119.5,
                  "width": width, "height": height, "distortion": []}
    rng = np.random.default_rng(120)
    if texture:
        gray = rng.integers(30, 225, size=(height, width), dtype=np.uint8)
        gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    else:
        gray = np.full((height, width), 120, dtype=np.uint8)
    image0 = np.repeat(gray[:, :, None], 3, axis=2)
    pose0, pose1 = np.eye(4), np.eye(4)
    pose1[:3, :3] = cv2.Rodrigues(np.asarray(rotation_vector, dtype=float))[0]
    pose1[:3, 3] = center
    camera_rotation = pose1[:3, :3].T
    camera_translation = -camera_rotation @ np.asarray(center)
    # Plane z=2 in the first camera. This independent image homography projects
    # its texture into the second physical camera, including relative rotation.
    homography = camera_matrix(intrinsics) @ (
        camera_rotation + np.outer(camera_translation, [0, 0, 1])/2.0
    ) @ np.linalg.inv(camera_matrix(intrinsics))
    image1 = cv2.warpPerspective(image0, homography, (width, height))
    return ({"frame_id": "first", "image": image0, "intrinsics": dict(intrinsics),
             "world_from_camera": pose0.tolist()},
            {"frame_id": "second", "image": image1, "intrinsics": dict(intrinsics),
             "world_from_camera": pose1.tolist()})


@unittest.skipIf(cv2 is None, "optional OpenCV spatial dependency is not installed")
class DenseStereoTests(unittest.TestCase):
    def assert_plane(self, result, tolerance=0.025):
        self.assertTrue(result["accepted"], {key: val for key, val in result.items() if key != "points"})
        self.assertGreater(len(result["points"]), 500)
        points = np.asarray([point["point_world_m"] for point in result["points"]])
        self.assertLess(np.median(np.abs(points[:, 2]-2)), tolerance)
        self.assertLess(np.quantile(np.abs(points[:, 2]-2), 0.9), tolerance*2)
        self.assertEqual(result["coverage"], "observed_surfaces_only")
        self.assertTrue(result["review_required"])
        json.dumps(result, allow_nan=False)

    def test_textured_plane_positive_disparity(self):
        frames = plane_frames()
        result = reconstruct_dense_pair(*frames, num_disparities=64, max_points=1500)
        self.assert_plane(result)
        self.assertEqual(result["quality"]["disparity_sign"], 1)
        self.assertLessEqual(len(result["points"]), 1500)
        for point in result["points"][:10]:
            for observation in point["observations"]:
                self.assertTrue(0 <= observation["pixel"][0] < 320)
                self.assertTrue(0 <= observation["pixel"][1] < 240)

    def test_swapping_camera_order_keeps_world_geometry(self):
        first, second = plane_frames()
        result = reconstruct_dense_pair(second, first, num_disparities=64, max_points=1500)
        self.assert_plane(result)
        self.assertEqual(result["quality"]["disparity_sign"], -1)

    def test_vertical_baseline_uses_vertical_disparity(self):
        result = reconstruct_dense_pair(*plane_frames(center=(0, 0.1, 0)),
                                        num_disparities=64, max_points=1500)
        self.assert_plane(result)
        self.assertTrue(result["quality"]["vertical_stereo"])

    def test_relative_rotation_is_rectified(self):
        result = reconstruct_dense_pair(*plane_frames(center=(0.12, 0.01, 0),
                                                       rotation_vector=(0.01, -0.04, 0.02)),
                                        num_disparities=64, max_points=1500)
        self.assert_plane(result)

    def test_world_rotation_and_translation_are_preserved(self):
        first, second = plane_frames()
        world = np.eye(4)
        world[:3, :3] = cv2.Rodrigues(np.array([0.15, -0.1, 0.2]))[0]
        world[:3, 3] = [2, 3, 1]
        for frame in (first, second):
            frame["world_from_camera"] = (world @ np.asarray(frame["world_from_camera"])).tolist()
        result = reconstruct_dense_pair(first, second, num_disparities=64, max_points=1500)
        self.assertTrue(result["accepted"], result["reason"])
        points = np.asarray([point["point_world_m"] for point in result["points"]])
        original_points = (points-world[:3, 3]) @ world[:3, :3]
        self.assertLess(np.median(np.abs(original_points[:, 2]-2)), 0.025)

    def test_rectification_downsample_preserves_scale(self):
        result = reconstruct_dense_pair(*plane_frames(), max_width=160,
                                        num_disparities=32, max_points=1500)
        self.assert_plane(result, tolerance=0.04)
        self.assertEqual(result["quality"]["rectified_width"], 160)

    def test_no_translation_and_textureless_scene_are_rejected(self):
        first, second = plane_frames(center=(0, 0, 0), rotation_vector=(0, 0.05, 0))
        self.assertEqual(reconstruct_dense_pair(first, second)["reason"], "no_translation")
        first, second = plane_frames(texture=False)
        result = reconstruct_dense_pair(first, second, num_disparities=64)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "insufficient_surface_support")

    def test_wrong_raster_and_bad_pose_rejected(self):
        first, second = plane_frames()
        second["intrinsics"]["width"] = 300
        self.assertEqual(reconstruct_dense_pair(first, second)["reason"], "invalid_frames")
        first, second = plane_frames()
        second["world_from_camera"][0][0] = -1
        self.assertEqual(reconstruct_dense_pair(first, second)["reason"], "invalid_frames")


if __name__ == "__main__":
    unittest.main()
