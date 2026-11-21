"""Public spatial API evidence, quality gating and unsigned host attachment tests.

One real rendered-image run exercises SIFT, metric triangulation, the Vision
mask interface and dense stereo. The resulting reconstruction is reused for
focused evidence/contract tests so metadata changes do not repeat costly CV.
"""
from copy import deepcopy
import hashlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from photo_measure_vision.pipeline import canonical_bytes
from photo_measure_vision.spatial import analyze_spatial_frames, point_cloud_ply

try:
    import cv2
except ImportError:
    cv2 = None


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(cv2 is None, "optional OpenCV spatial dependency is not installed")
class SpatialPublicApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        generator = load_module("spatial_api_fixture_generator", ROOT / "scripts" / "generate_spatial_examples.py")
        cls.bridge = load_module("spatial_api_vision_bridge", ROOT / "examples" / "spatial_vision_bridge.py")
        cls.frames, cls.intrinsics, _, _ = generator.make_scene(frame_count=3, width=320, height=213)
        for frame in cls.frames:
            encoded = io.BytesIO()
            frame["image"].save(encoded, format="PNG")
            frame["source_sha256"] = hashlib.sha256(encoded.getvalue()).hexdigest()
            frame["image"] = np.asarray(frame["image"]).copy()
        cls.masks = {frame["frame_index"]: frame["synthetic_masks"] for frame in cls.frames}
        cls.identity = {"model_id": "synthetic-masks-for-api-test", "version": "1",
                        "sha256": hashlib.sha256(b"synthetic truth masks; no inference model").hexdigest()}
        cls.report = analyze_spatial_frames(
            cls.frames, pose_source="native", static_scene=True,
            mask_provider=cls.provider, provider_identity=cls.identity,
            dense=True, synthetic=True)

    @classmethod
    def provider(cls, image, context):
        if image.size != (cls.intrinsics["width"], cls.intrinsics["height"]):
            raise AssertionError("Provider image does not match the calibrated original raster")
        return deepcopy(cls.masks[context["frame_id"]])

    def cached_analysis(self, **options):
        with patch("photo_measure_vision.spatial_reconstruction.reconstruct_frames",
                   return_value=deepcopy(self.report)):
            return analyze_spatial_frames(self.frames, pose_source="native", static_scene=True,
                                          synthetic=True, **options)

    def test_native_per_frame_calibration_reaches_real_3d_and_multiple_objects(self):
        report = self.report
        self.assertEqual(report["status"], "reconstructed", report["quality"])
        # Three 320 px frames triangulate many points, but most have only two
        # views or too little parallax for 2% depth precision at f=300 px, so
        # only a verified subset is released for measurement.
        quality = report["quality"]
        self.assertGreater(quality["triangulated_point_count"], 100)
        self.assertGreaterEqual(len(report["points"]), 25)
        self.assertEqual(len(report["points"]) + len(report["withheld_points"]),
                         quality["triangulated_point_count"])
        self.assertTrue(all(p["support"]["verified"] for p in report["points"]))
        self.assertTrue(all(p["support"]["withheld_reasons"] for p in report["withheld_points"]))
        self.assertFalse({p["point_id"] for p in report["points"]}
                         & {p["point_id"] for p in report["withheld_points"]})
        self.assertEqual(len(report["objects"]), 3)
        self.assertEqual(report["scale_source"], "native_metric_pose")
        self.assertEqual(report["validation_status"], "synthetic")
        depths = sorted(item["metrics"]["centroid_world_m"][2] for item in report["objects"])
        np.testing.assert_allclose(depths, [.18, .35, .48], atol=.025)
        for frame in report["frames"]:
            self.assertEqual(frame["intrinsics"]["fx"], self.intrinsics["fx"])
        # Dense is an optional surface estimate and must expose its result;
        # this actual fixture should provide sufficient textured overlap.
        self.assertTrue(report["dense"]["accepted"], report["dense"].get("reason"))
        self.assertGreater(len(report["dense"]["points"]), 64)
        self.assertEqual(report["dense"]["coverage"], "observed_surfaces_only")
        ply = point_cloud_ply(report)
        self.assertTrue(ply.startswith(b"ply\nformat ascii 1.0\n"))
        self.assertIn(f"element vertex {len(report['points'])+len(report['dense']['points'])}".encode(), ply)

    def test_original_bytes_working_rasters_and_runtime_are_bound(self):
        report = self.report
        evidence = deepcopy(report["evidence"])
        digest = evidence.pop("sha256")
        self.assertEqual(digest, hashlib.sha256(canonical_bytes(evidence)).hexdigest())
        for source, frame in zip(self.frames, evidence["frames"]):
            self.assertEqual(frame["source_sha256"], source["source_sha256"])
            self.assertEqual(frame["working_raster_sha256"], hashlib.sha256(source["image"].tobytes()).hexdigest())
            self.assertNotEqual(frame["source_sha256"], frame["working_raster_sha256"])
        self.assertEqual(set(report["model"]["runtime"]), {"python", "numpy", "scipy", "opencv", "pillow"})
        self.assertTrue(all(isinstance(value, str) and value for value in report["model"]["runtime"].values()))
        self.assertEqual(evidence["model"]["instance_provider"], self.identity)

    def test_actual_mask_bitmap_changes_the_evidence_binding(self):
        normal = self.cached_analysis(mask_provider=self.provider, provider_identity=self.identity)

        def changed_provider(image, context):
            entries = self.provider(image, context)
            y, x = np.argwhere(entries[0]["mask"])[0]
            entries[0]["mask"][y, x] = False
            return entries

        changed = self.cached_analysis(mask_provider=changed_provider, provider_identity=self.identity)
        self.assertNotEqual(normal["evidence"]["sha256"], changed["evidence"]["sha256"])
        original_mask = normal["evidence"]["instance_masks"][0]
        changed_mask = changed["evidence"]["instance_masks"][0]
        self.assertEqual(original_mask["instance_id"], changed_mask["instance_id"])
        self.assertNotEqual(original_mask["packed_mask_sha256"], changed_mask["packed_mask_sha256"])

    def test_named_landmark_limits_are_part_of_the_binding(self):
        a, b = [point["point_id"] for point in self.report["points"][:2]]
        recipe = {"name": "selected-span", "a": a, "b": b, "limits_m": {"min": 0, "max": 1}}
        first = self.cached_analysis(landmark_recipes=[recipe])
        changed = deepcopy(recipe)
        changed["limits_m"]["max"] = 2
        second = self.cached_analysis(landmark_recipes=[changed])
        self.assertNotEqual(first["evidence"]["sha256"], second["evidence"]["sha256"])
        self.assertEqual(first["evidence"]["assessment_configuration"]["landmark_recipes"], [recipe])
        self.assertEqual(first["measurements"][0]["distance_m"], second["measurements"][0]["distance_m"])
        self.assertIsNone(first["measurements"][0]["uncertainty_m"])

    def test_retake_withholds_objects_landmarks_and_dense_processing(self):
        partial = deepcopy(self.report)
        partial["status"] = "retake"
        partial["quality"]["measurement_eligible"] = False
        a, b = [point["point_id"] for point in partial["points"][:2]]
        with patch("photo_measure_vision.spatial_reconstruction.reconstruct_frames", return_value=partial), \
             patch("photo_measure_vision.spatial_dense.reconstruct_dense_pair") as dense, \
             patch.object(self, "provider") as provider:
            report = analyze_spatial_frames(self.frames, pose_source="native", static_scene=True,
                mask_provider=provider, provider_identity=self.identity, dense=True,
                landmark_recipes=[{"name": "span", "a": a, "b": b}], synthetic=True)
        provider.assert_not_called()
        dense.assert_not_called()
        self.assertEqual(report["objects"], [])
        self.assertEqual(report["measurements"], [])
        self.assertFalse(report["dense"]["accepted"])
        self.assertTrue(report["points"], "Partial geometry remains available for diagnosis")

    def test_capture_and_provider_assertions_are_required(self):
        with self.assertRaisesRegex(ValueError, "stationary"):
            analyze_spatial_frames(self.frames, pose_source="native")
        with self.assertRaisesRegex(ValueError, "supplied together"):
            analyze_spatial_frames(self.frames, pose_source="native", static_scene=True,
                                   mask_provider=self.provider)
        with self.assertRaisesRegex(ValueError, "supplied together"):
            analyze_spatial_frames(self.frames, pose_source="native", static_scene=True,
                                   provider_identity=self.identity)
        with self.assertRaisesRegex(ValueError, "Choose"):
            analyze_spatial_frames(self.frames, pose_source="native", static_scene=True,
                mask_provider=self.provider, provider_identity=self.identity, foreground_baseline=True)

    def test_attachment_binds_host_job_and_rejects_changed_evidence(self):
        attachment = self.bridge.build_review_attachment(self.report,
            business_id="business-A", job_id="job-17", attempt_id="attempt-2")
        self.assertEqual(attachment["binding"], {"business_id": "business-A", "job_id": "job-17", "attempt_id": "attempt-2"})
        self.assertEqual(attachment["report_sha256"], hashlib.sha256(canonical_bytes(self.report)).hexdigest())
        self.assertEqual(attachment["attachment_role"], "unsigned-derived-evidence")
        self.assertIsNone(attachment["signed_station_result"])
        self.assertIsNone(attachment["defect_decision"])
        damaged = deepcopy(self.report)
        damaged["evidence"]["frames"][0]["source_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "binding"):
            self.bridge.build_review_attachment(damaged, business_id="business-A", job_id="job-17", attempt_id="attempt-2")
        with self.assertRaisesRegex(ValueError, "absent"):
            self.bridge.build_review_attachment(self.report, business_id="business-A", job_id="job-17", attempt_id="attempt-2",
                                                object_ids=["not-in-this-scan"])

    def test_attachment_rejects_report_model_that_disagrees_with_bound_identity(self):
        damaged = deepcopy(self.report)
        damaged["model"] = {**damaged["model"], "sha256": "0"*64}
        with self.assertRaises(ValueError):
            self.bridge.build_review_attachment(damaged, business_id="business-A", job_id="job-17", attempt_id="attempt-2")

    def test_attachment_rejects_replaced_media_pose_and_duplicate_frame(self):
        mutations = [
            lambda report: report.update(media={"kind": "different-input"}),
            lambda report: report["frames"][0].update(intrinsics={**report["frames"][0]["intrinsics"], "fx": 1.0}),
            lambda report: report["frames"][0].update(world_from_camera=np.eye(4).tolist()),
            lambda report: report["frames"].__setitem__(1, deepcopy(report["frames"][0])),
        ]
        for index, mutate in enumerate(mutations):
            damaged = deepcopy(self.report)
            mutate(damaged)
            with self.subTest(mutation=index), self.assertRaises(ValueError):
                self.bridge.build_review_attachment(damaged, business_id="business-A", job_id="job-17", attempt_id="attempt-2")

    def test_missing_quality_eligibility_does_not_release_measurements(self):
        partial = deepcopy(self.report)
        partial["quality"].pop("measurement_eligible")
        a, b = [point["point_id"] for point in partial["points"][:2]]
        with patch("photo_measure_vision.spatial_reconstruction.reconstruct_frames", return_value=partial), \
             patch("photo_measure_vision.spatial_dense.reconstruct_dense_pair") as dense, \
             patch.object(self, "provider") as provider:
            report = analyze_spatial_frames(self.frames, pose_source="native", static_scene=True,
                mask_provider=provider, provider_identity=self.identity, dense=True,
                landmark_recipes=[{"name": "span", "a": a, "b": b}], synthetic=True)
        provider.assert_not_called()
        dense.assert_not_called()
        self.assertEqual(report["objects"], [])
        self.assertEqual(report["measurements"], [])


if __name__ == "__main__":
    unittest.main()
