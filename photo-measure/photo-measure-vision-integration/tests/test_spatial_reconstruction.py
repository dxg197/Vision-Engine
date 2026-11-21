import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

from photo_measure_vision.spatial_reconstruction import reconstruct_frames


def fixture_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "generate_spatial_examples.py"
    spec = importlib.util.spec_from_file_location("spatial_reconstruction_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SpatialReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = fixture_module()
        cls.frames, cls.intrinsics, cls.reference, cls.truth = cls.fixture.make_scene(frame_count=6)
        cls.report = reconstruct_frames(cls.frames, cls.intrinsics, cls.reference,
                                         max_features=800, max_points=500)

    def test_actual_rgb_features_reconstruct_multiple_depths(self):
        self.assertEqual(self.report["status"], "reconstructed")
        self.assertGreaterEqual(len(self.report["points"]), 200)
        self.assertEqual(self.report["quality"]["reference_frame_count"], 6)
        self.assertLess(abs(self.report["quality"]["translation_baseline_m"] - .36), .05)
        for spec in self.truth["objects"]:
            values = []
            for point in self.report["points"]:
                inside = []
                for observation in point["observations"]:
                    frame = self.frames[observation["frame_id"]]
                    mask = next(item["mask"] for item in frame["synthetic_masks"]
                                if item["instance_id"] == spec["instance_id"])
                    x, y = map(round, observation["pixel"])
                    inside.append(bool(mask[y, x]))
                if inside and all(inside):
                    values.append(point["point_world_m"][2])
            self.assertGreater(len(values), 30, spec["instance_id"])
            self.assertLess(abs(float(np.median(values)) - spec["center_m"][2]), .025,
                            spec["instance_id"])

    def test_joint_refinement_and_evidence_are_explicit(self):
        refinement = self.report["quality"]["pose_refinement"]
        self.assertTrue(refinement["accepted"])
        self.assertLess(refinement["final_weighted_component_rmse_px"],
                        refinement["initial_weighted_component_rmse_px"])
        self.assertFalse(self.report["quality"]["complete_object_coverage"])
        self.assertFalse(self.report["quality"]["accuracy_verified"])
        self.assertTrue(self.report["review_required"])
        for frame in self.report["frames"]:
            self.assertEqual(len(frame["working_raster_sha256"]), 64)
            self.assertEqual(frame["intrinsics"]["width"], frame["width"])
        for point in self.report["points"]:
            self.assertGreaterEqual(len(point["observations"]), 2)
            self.assertGreaterEqual(point["max_parallax_deg"], 1)
        json.dumps(self.report, allow_nan=False)

    def test_native_metric_pose_stream_uses_same_geometry(self):
        report = reconstruct_frames(self.frames[:3], pose_source="native",
                                     max_features=500, max_points=150)
        self.assertEqual(report["status"], "reconstructed")
        self.assertEqual(report["scale_source"], "native_metric_pose")
        self.assertEqual(report["world_id"], "synthetic-marker-world")
        self.assertFalse(report["quality"]["pose_refinement"]["attempted"])

    def test_stationary_camera_cannot_create_depth(self):
        frames, intrinsic, reference, _ = self.fixture.make_scene(frame_count=3, moving=False)
        report = reconstruct_frames(frames, intrinsic, reference, max_features=300, max_points=100)
        self.assertEqual(report["status"], "retake")
        self.assertFalse(report["quality"]["measurement_eligible"])
        self.assertEqual(len(report["points"]), 0)
        self.assertIn("insufficient_camera_translation", report["quality"]["failure_reasons"])

    def test_pure_camera_rotation_does_not_create_depth(self):
        frames, _, _, _ = self.fixture.make_scene(frame_count=3, pure_rotation=True)
        report = reconstruct_frames(frames, pose_source="native", max_features=300, max_points=100)
        self.assertEqual(report["status"], "retake")
        self.assertAlmostEqual(report["quality"]["translation_baseline_m"], 0)
        self.assertEqual(len(report["points"]), 0)

    def test_reference_pose_jitter_cannot_turn_low_resolution_pan_into_depth(self):
        # A previous version produced a 33 mm fictitious baseline and 190
        # points here from noisy single-marker poses despite zero translation.
        frames, intrinsic, reference, _ = self.fixture.make_scene(
            frame_count=6, width=320, height=213, pure_rotation=True)
        report = reconstruct_frames(frames, intrinsic, reference,
                                     max_features=500, max_points=300, minimum_points=15)
        self.assertEqual(report["status"], "retake")
        self.assertFalse(report["quality"]["measurement_eligible"])
        self.assertTrue(report["quality"]["motion_evidence"]["rotation_only_explains_motion"])
        self.assertIn("image_motion_explained_by_camera_rotation",
                      report["quality"]["failure_reasons"])
        self.assertEqual(report["points"], [])

    def test_metric_map_tracks_after_marker_leaves_view(self):
        frames, intrinsic, reference, _ = self.fixture.make_scene(frame_count=5, hide_reference_after=3)
        report = reconstruct_frames(frames, intrinsic, reference, max_features=800,
                                     max_points=400)
        self.assertEqual(report["status"], "reconstructed")
        self.assertGreaterEqual(report["quality"]["pnp_frame_count"], 1)
        self.assertEqual(report["quality"]["reference_frame_count"], 3)
        self.assertGreaterEqual(report["quality"]["registered_frame_count"], 4)

    def test_input_contract_rejects_mismatched_calibration_and_reset_world(self):
        frames = [dict(frame) for frame in self.frames[:2]]
        frames[0]["intrinsics"] = dict(self.intrinsics, width=480)
        with self.assertRaisesRegex(ValueError, "exact working raster"):
            reconstruct_frames(frames, self.intrinsics, self.reference)
        frames = [dict(frame) for frame in self.frames[:2]]
        frames[1]["world_id"] = "reset-world"
        with self.assertRaisesRegex(ValueError, "uninterrupted"):
            reconstruct_frames(frames, pose_source="native")

    def test_timestamp_orientation_and_pose_units_are_required(self):
        for key, value in [("timestamp_s", 0), ("orientation_normalized", False)]:
            frames = [dict(frame) for frame in self.frames[:2]]
            frames[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                reconstruct_frames(frames, self.intrinsics, self.reference)
        frames = [dict(frame) for frame in self.frames[:2]]
        frames[0]["pose_units"] = "arbitrary"
        with self.assertRaisesRegex(ValueError, "pose_units"):
            reconstruct_frames(frames, pose_source="native")
        with self.assertRaisesRegex(ValueError, "use reference mode"):
            reconstruct_frames(self.frames[:2], reference=self.reference, pose_source="native")


if __name__ == "__main__":
    unittest.main()
