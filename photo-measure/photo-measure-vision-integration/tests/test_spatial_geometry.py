"""Ground-truth tests for metric triangulation and rejection of weak geometry."""
import json
import math
import unittest

import numpy as np

from photo_measure_vision.spatial_geometry import (
    camera_matrix, measure_segment, observed_extents, triangulate_track,
    validate_intrinsics, validate_pose,
)

try:
    import cv2
except ImportError:
    cv2 = None


INTRINSICS = {"fx": 900.0, "fy": 880.0, "cx": 640.0, "cy": 480.0,
              "width": 1280, "height": 960, "distortion": []}


def observation(point, center, frame_id, rotation=None, distortion=None, noise=(0, 0)):
    pose = np.eye(4)
    pose[:3, 3] = center
    if rotation is not None:
        pose[:3, :3] = rotation
    intrinsics = dict(INTRINSICS)
    if distortion is not None:
        intrinsics["distortion"] = distortion
    camera_point = pose[:3, :3].T @ (np.asarray(point) - pose[:3, 3])
    projected, _ = cv2.projectPoints(camera_point.reshape(1, 1, 3),
                                    np.zeros(3), np.zeros(3),
                                    camera_matrix(intrinsics),
                                    np.asarray(intrinsics["distortion"]) if intrinsics["distortion"] else None)
    pixel = projected.reshape(2) + noise
    return {"frame_id": frame_id, "pixel": pixel.tolist(), "intrinsics": intrinsics,
            "world_from_camera": pose.tolist()}


class CameraValidationTests(unittest.TestCase):
    def test_exact_raster_and_distortion(self):
        spec = dict(INTRINSICS, distortion=[0.1, -0.05, 0.001, -0.001, 0.01])
        self.assertEqual(validate_intrinsics(spec, (1280, 960))["distortion"], spec["distortion"])
        with self.assertRaises(ValueError):
            validate_intrinsics(spec, (640, 480))
        for change in ({"fx": 0}, {"fx": True}, {"cx": float("nan")},
                       {"width": 1280.0}, {"distortion": [0, 0, 0]},
                       {"distortion_model": "fisheye"}, {"skew": 1},
                       {"distortion": [0, 0, float("inf"), 0]},
                       {"distortion": [[0, 0, 0, 0]]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_intrinsics(dict(INTRINSICS, **change))

    def test_pose_must_be_rigid(self):
        self.assertTrue(np.allclose(validate_pose(np.eye(4)), np.eye(4)))
        for column_value in (2, -1, 0):
            pose = np.eye(4)
            pose[0, 0] = column_value
            with self.assertRaises(ValueError):
                validate_pose(pose)
        pose = np.eye(4)
        pose[3, 0] = 0.01
        with self.assertRaises(ValueError):
            validate_pose(pose)

    def test_measurement_semantics(self):
        self.assertEqual(measure_segment([0, 0, 0], [0, 3, 4]), 5)
        with self.assertRaises(ValueError):
            measure_segment([0, 0, 0], [0, 0, float("nan")])
        result = observed_extents([[0, 0, 0], [1, 2, 3]])
        self.assertEqual(result["observed_extent_m"], [1, 2, 3])
        self.assertEqual(result["extent_semantics"], "observed_surface_extent")
        self.assertEqual(result["coverage"], "partial_unknown")
        self.assertNotIn("volume_m3", result)
        with self.assertRaises(ValueError):
            observed_extents([[0, 0, 0], [1, 2, 3]], np.diag([1, 1, -1]))
        axes = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        result = observed_extents([[0, 0, 0], [1, 2, 3]], axes)
        self.assertEqual(result["observed_extent_m"], [2, 1, 3])


@unittest.skipIf(cv2 is None, "optional OpenCV spatial dependency is not installed")
class TriangulationTests(unittest.TestCase):
    def test_known_metric_points_at_different_depths(self):
        for point in ([0.1, 0.1, 1.5], [-0.2, 0.15, 3], [0.5, -0.3, 8]):
            observations = [observation(point, center, i) for i, center in enumerate(
                ([-0.3, 0, 0], [0, 0, 0], [0.3, 0, 0]))]
            result = triangulate_track(observations)
            self.assertTrue(result["accepted"], result)
            np.testing.assert_allclose(result["point_world_m"], point, atol=1e-8)
            self.assertLess(result["reprojection_rmse_px"], 1e-7)
            json.dumps(result, allow_nan=False)

    def test_rotated_camera_and_nonzero_world_origin(self):
        point = np.array([2.2, 3.1, 5.0])
        rotation0, _ = cv2.Rodrigues(np.array([0.02, 0.08, 0.01]))
        rotation1, _ = cv2.Rodrigues(np.array([-0.02, -0.08, -0.03]))
        observations = [observation(point, [1.7, 3, 1], 1, rotation0),
                        observation(point, [2.5, 3.05, 1], 2, rotation1)]
        result = triangulate_track(observations)
        self.assertTrue(result["accepted"], result)
        np.testing.assert_allclose(result["point_world_m"], point, atol=1e-7)

    def test_radial_tangential_and_rational_distortion(self):
        point = np.array([0.5, 0.35, 1.5])
        for coefficients in ([0.15, -0.05, 0.002, -0.001],
                             [0.15, -0.05, 0.002, -0.001, 0.015],
                             [0.15, -0.05, 0.002, -0.001, 0.015, 0.01, -0.004, 0.002]):
            observations = [observation(point, center, i, distortion=coefficients)
                            for i, center in enumerate(([-0.25, 0, 0], [0.2, 0, 0], [0, 0.2, 0]))]
            result = triangulate_track(observations)
            self.assertTrue(result["accepted"], result)
            np.testing.assert_allclose(result["point_world_m"], point, atol=1e-6)

    def test_pixel_noise_has_bounded_synthetic_error(self):
        point = np.array([0.3, 0.1, 2.5])
        rng = np.random.default_rng(40)
        observations = [observation(point, [center, 0, 0], i, noise=rng.normal(0, 0.2, 2))
                        for i, center in enumerate(np.linspace(-0.4, 0.4, 6))]
        result = triangulate_track(observations)
        self.assertTrue(result["accepted"], result)
        self.assertLess(np.linalg.norm(np.array(result["point_world_m"])-point), 0.01)
        self.assertEqual(result["uncertainty"], "not_estimated")

    def test_gross_outlier_is_excluded_with_four_good_views(self):
        point = [0.1, 0.1, 3]
        observations = [observation(point, [x, 0, 0], i) for i, x in enumerate([-0.4, -0.2, 0, 0.2, 0.4])]
        observations[2]["pixel"][1] += 70
        result = triangulate_track(observations)
        self.assertTrue(result["accepted"], result)
        self.assertEqual(result["rejected_frame_ids"], [2])
        self.assertEqual(result["observations"], 4)
        np.testing.assert_allclose(result["point_world_m"], point, atol=1e-7)

    def test_conflicting_three_view_track_is_not_resolved_from_arbitrary_pair(self):
        observations = [observation([0, 0, 3], [x, 0, 0], i) for i, x in enumerate([-0.3, 0, 0.3])]
        observations[1]["pixel"][1] += 90
        result = triangulate_track(observations)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "insufficient_consensus")

    def test_stationary_and_pure_rotation_rejected(self):
        rotated, _ = cv2.Rodrigues(np.array([0.0, 0.1, 0]))
        for rotation in (np.eye(3), rotated):
            result = triangulate_track([observation([0, 0, 3], [0, 0, 0], 0),
                                        observation([0, 0, 3], [0, 0, 0], 1, rotation)])
            self.assertFalse(result["accepted"])
            self.assertEqual(result["reason"], "no_translation")

    def test_low_parallax_rejected(self):
        result = triangulate_track([observation([0, 0, 20], [0, 0, 0], 0),
                                    observation([0, 0, 20], [0.001, 0, 0], 1)])
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "insufficient_parallax")

    def test_behind_camera_rejected(self):
        result = triangulate_track([observation([0, 0, -3], [-0.2, 0, 0], 0),
                                    observation([0, 0, -3], [0.2, 0, 0], 1)])
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "behind_camera")

    def test_invalid_observations_and_duplicate_frame(self):
        a = observation([0, 0, 3], [-0.2, 0, 0], 0)
        b = observation([0, 0, 3], [0.2, 0, 0], 0)
        self.assertEqual(triangulate_track([a, b])["reason"], "invalid_observations")
        b["frame_id"] = 1
        b["pixel"] = [float("nan"), 4]
        self.assertEqual(triangulate_track([a, b])["reason"], "invalid_observations")
        self.assertEqual(triangulate_track(None)["reason"], "invalid_observations")

    def test_maximum_range_gate(self):
        result = triangulate_track([observation([0, 0, 3], [-0.2, 0, 0], 0),
                                    observation([0, 0, 3], [0.2, 0, 0], 1)], max_range_m=2)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "range_exceeded")


if __name__ == "__main__":
    unittest.main()
