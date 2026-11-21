"""Evaluation integrity checks, independent of costly image reconstruction."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from photo_measure_vision.virtual_benchmark import (
    evaluate_reconstruction, inference_frames_only, input_digest,
    load_inference_inputs, run_case, run_rgb_inference, write_suite_summary,
    _truth_surface_at_pixel,
)


def simple_fixture():
    intrinsic = {"fx": 10., "fy": 10., "cx": 5., "cy": 5.,
                 "width": 16, "height": 16, "distortion": []}
    poses = [np.eye(4), np.eye(4)]
    poses[1][0, 3] = .2
    truth = {"schema": "diamond-virtual-scene-truth/1", "scenario": "baseline",
        "expected_camera_baseline_m": .2,
        "objects": [{"instance_id": "box-a", "label_id": 1, "dimensions_m": [.4, .4, .1]}],
        "frames": [{"frame_index": i, "world_from_camera": pose.tolist(),
            "depth_z_m": np.full((16, 16), 2., np.float32),
            "instance_labels": np.ones((16, 16), np.uint16)} for i, pose in enumerate(poses)]}
    report = {"status": "reconstructed", "quality": {"measurement_eligible": True},
        "frames": [{"frame_id": i, "world_from_camera": pose.tolist(), "intrinsics": deepcopy(intrinsic)}
                   for i, pose in enumerate(poses)],
        "points": [{"point_id": "p0", "point_world_m": [0., 0., 2.],
                    "observations": [{"frame_id": 0, "pixel": [5., 5.]}, {"frame_id": 1, "pixel": [4., 5.]}]},
                   {"point_id": "p1", "point_world_m": [.2, 0., 2.],
                    "observations": [{"frame_id": 0, "pixel": [6., 5.]}, {"frame_id": 1, "pixel": [5., 5.]}]}],
        "processing_seconds": .01}
    frames = [{"image": Image.new("RGB", (16, 16), "white"), "frame_index": i,
               "timestamp_s": float(i), "orientation_normalized": True} for i in range(2)]
    config = {"intrinsics": intrinsic, "reference": {"dictionary": "DICT_4X4_50", "marker_id": 0,
              "side_length_m": .2, "size_verified": True}, "static_scene": True, "synthetic": True}
    return frames, config, report, truth


class VirtualBenchmarkIntegrityTests(unittest.TestCase):
    def test_rgb_inference_refuses_truth_pose_depth_mask_and_tracking_fields(self):
        frames, _, _, _ = simple_fixture()
        for field in ("world_from_camera", "depth_z_m", "synthetic_masks", "instance_labels", "tracking_state", "truth"):
            changed = deepcopy(frames)
            changed[0][field] = "forbidden"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "truth"):
                inference_frames_only(changed)

    def test_actual_inference_call_has_no_oracle_providers_and_uses_reference_poses(self):
        frames, config, _, _ = simple_fixture()
        with patch("photo_measure_vision.spatial.analyze_spatial_frames", return_value={"result": "stub"}) as inference:
            result = run_rgb_inference(frames, config)
        self.assertEqual(result, {"result": "stub"})
        args, kwargs = inference.call_args
        self.assertEqual(kwargs["pose_source"], "reference")
        self.assertFalse(kwargs["foreground_baseline"])
        self.assertFalse(kwargs["dense"])
        self.assertNotIn("mask_provider", kwargs)
        self.assertTrue(all(set(frame) <= {"image", "frame_index", "timestamp_s", "orientation_normalized", "intrinsics"} for frame in args[0]))

    def test_rgb_and_calibration_changes_are_bound_to_input_digest(self):
        frames, config, _, _ = simple_fixture()
        before = input_digest(frames, config)
        altered = deepcopy(frames)
        altered[0]["image"].putpixel((0, 0), (0, 0, 0))
        self.assertNotEqual(before, input_digest(altered, config))
        adjusted = deepcopy(config)
        adjusted["intrinsics"]["fx"] += .1
        self.assertNotEqual(before, input_digest(frames, adjusted))

    def test_exact_metric_geometry_has_zero_absolute_errors_and_visible_span(self):
        _, _, report, truth = simple_fixture()
        evaluated = evaluate_reconstruction(report, truth)
        metrics = evaluated["metrics"]
        self.assertAlmostEqual(metrics["camera_center_error_m"]["rmse"], 0.)
        self.assertAlmostEqual(metrics["object_depth_absolute_error_m"]["median"], 0.)
        self.assertAlmostEqual(metrics["object_world_position_error_m"]["median"], 0.)
        span = metrics["objects"][0]["visible_feature_span"]
        self.assertAlmostEqual(span["true_m"], .2)
        self.assertAlmostEqual(span["estimated_m"], .2)
        self.assertFalse(metrics["objects"][0]["complete_dimensions_measured"])

    def test_uniform_wrong_scale_remains_wrong_and_is_never_fitted_away(self):
        _, _, report, truth = simple_fixture()
        for frame in report["frames"]:
            pose = np.asarray(frame["world_from_camera"])
            pose[:3, 3] *= 2
            frame["world_from_camera"] = pose.tolist()
        for point in report["points"]:
            point["point_world_m"] = (np.asarray(point["point_world_m"]) * 2).tolist()
        result = evaluate_reconstruction(report, truth)
        self.assertAlmostEqual(result["metrics"]["baseline_relative_error"], 1.)
        self.assertAlmostEqual(result["metrics"]["object_depth_absolute_error_m"]["median"], 2.)
        self.assertEqual(result["decision"], "fail")
        self.assertIn("baseline_relative_error", result["failed_checks"])
        self.assertFalse(result["evaluation_method"]["truth_scale_fitting"])

    def test_object_depth_cannot_pass_with_only_environment_or_no_points(self):
        _, _, report, truth = simple_fixture()
        for frame in truth["frames"]:
            frame["instance_labels"][:] = 0
        result = evaluate_reconstruction(report, truth)
        self.assertEqual(result["metrics"]["object_depth_absolute_error_m"]["count"], 0)
        self.assertIsNone(result["metrics"]["object_depth_absolute_error_m"]["median"])
        self.assertIn("object_depth_support", result["failed_checks"])
        self.assertIn("median_object_depth_error_m", result["failed_checks"])

    def test_object_boundary_and_invalid_depth_samples_are_excluded(self):
        _, config, _, truth = simple_fixture()
        frame = truth["frames"][0]
        frame["instance_labels"][6, 6] = 2
        self.assertIsNone(_truth_surface_at_pixel(frame, config["intrinsics"], [5.2, 5.2]))
        frame["instance_labels"][6, 6] = 1
        frame["depth_z_m"][6, 6] = np.nan
        self.assertIsNone(_truth_surface_at_pixel(frame, config["intrinsics"], [5.2, 5.2]))
        self.assertIsNone(_truth_surface_at_pixel(frame, config["intrinsics"], [-.1, 5.]))

    def test_pure_rotation_pass_means_measurements_are_withheld(self):
        _, _, report, truth = simple_fixture()
        truth["scenario"] = "pure_rotation"
        report["points"] = []
        report["status"] = "retake"
        report["quality"]["measurement_eligible"] = False
        self.assertEqual(evaluate_reconstruction(report, truth)["decision"], "pass")
        report["status"] = "reconstructed"
        report["quality"]["measurement_eligible"] = True
        rejected = evaluate_reconstruction(report, truth)
        self.assertEqual(rejected["decision"], "fail")
        self.assertEqual(rejected["failed_checks"], ["retake_and_measurements_withheld"])

    def test_duplicate_or_missing_report_frames_are_rejected(self):
        _, _, report, truth = simple_fixture()
        report["frames"].append(deepcopy(report["frames"][0]))
        with self.assertRaisesRegex(ValueError, "frame IDs"):
            evaluate_reconstruction(report, truth)

    def test_manifest_refuses_path_escape_and_pose_fields(self):
        frames, config, _, _ = simple_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "config.json").write_text(json.dumps(config))
            records = [{"file": f"frame-{i}.png", "frame_index": i, "timestamp_s": float(i),
                        "orientation_normalized": True} for i in range(2)]
            for i, frame in enumerate(frames):
                frame["image"].save(folder / records[i]["file"])
            (folder / "frames.json").write_text(json.dumps(records))
            loaded, actual_config = load_inference_inputs(folder)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(actual_config, config)
            records[0]["file"] = "../truth/frame-000.npz"
            (folder / "frames.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "inside"):
                load_inference_inputs(folder)
            records[0]["file"] = "frame-0.png"
            records[0]["world_from_camera"] = np.eye(4).tolist()
            (folder / "frames.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "truth"):
                load_inference_inputs(folder)

    def test_truth_is_loaded_only_after_completed_inference(self):
        frames, config, report, truth = simple_fixture()
        events = []
        with tempfile.TemporaryDirectory() as temporary, \
             patch("photo_measure_vision.virtual_scene.write_virtual_scene"), \
             patch("photo_measure_vision.virtual_benchmark.load_inference_inputs", return_value=(frames, config)), \
             patch("photo_measure_vision.virtual_benchmark.run_rgb_inference", side_effect=lambda *a: events.append("infer") or report), \
             patch("photo_measure_vision.virtual_benchmark.load_evaluation_truth", side_effect=lambda *a: events.append("truth") or truth):
            result = run_case(temporary, "baseline")
        self.assertEqual(events, ["infer", "truth"])
        self.assertFalse(result["evaluation_method"]["pose_depth_and_labels_supplied_to_estimator"])

    def test_summary_retains_failures_and_writes_json_csv_markdown(self):
        _, _, report, truth = simple_fixture()
        result = evaluate_reconstruction(report, truth)
        with tempfile.TemporaryDirectory() as temporary:
            summary = write_suite_summary(temporary, [result], total_seconds=.1)
            self.assertEqual(summary["counts"]["fail"], 1)
            self.assertFalse(summary["all_targeted_cases_passed"])
            for name in ("benchmark.json", "benchmark.csv", "BENCHMARK.md"):
                self.assertTrue((Path(temporary) / name).is_file())
            self.assertIn("minimum_sparse_points", (Path(temporary) / "BENCHMARK.md").read_text())

    def test_exploratory_or_empty_subset_does_not_claim_targeted_success(self):
        _, _, report, truth = simple_fixture()
        truth["scenario"] = "blur_noise"
        exploratory = evaluate_reconstruction(report, truth)
        for cases in ([], [exploratory]):
            with tempfile.TemporaryDirectory() as temporary:
                summary = write_suite_summary(temporary, cases)
                self.assertEqual(summary["targeted_case_count"], 0)
                self.assertIsNone(summary["all_targeted_cases_passed"])
                self.assertFalse(summary["is_full_default_suite"])


if __name__ == "__main__":
    unittest.main()
