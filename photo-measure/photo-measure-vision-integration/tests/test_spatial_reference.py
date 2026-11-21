import importlib.util
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from photo_measure_vision.spatial_reference import (detect_reference, generate_marker,
                                                   validate_reference)


def fixture_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "generate_spatial_examples.py"
    spec = importlib.util.spec_from_file_location("spatial_test_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SpatialReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.intrinsics, cls.reference, _ = fixture_module().make_scene(frame_count=3)

    def test_actual_marker_image_recovers_metric_camera_pose(self):
        frame = self.frames[0]
        detected = detect_reference(frame["image"], self.intrinsics, self.reference)
        self.assertEqual(detected["status"], "found")
        self.assertEqual(detected["detected_ids"], [0])
        observed = np.asarray(detected["world_from_camera"])
        expected = np.asarray(frame["world_from_camera"])
        # Rasterized 120-pixel marker corners have finite sampling error.
        self.assertLess(np.linalg.norm(observed[:3, 3] - expected[:3, 3]), .06)
        self.assertLess(detected["reprojection_rmse_px"], .5)
        self.assertGreater(np.linalg.det(observed[:3, :3]), .999)

    def test_confirmed_reference_dimension_sets_scale(self):
        first = detect_reference(self.frames[0]["image"], self.intrinsics, self.reference)
        doubled = dict(self.reference, side_length_m=.4)
        second = detect_reference(self.frames[0]["image"], self.intrinsics, doubled)
        self.assertAlmostEqual(second["reference_range_m"], 2 * first["reference_range_m"], places=7)

    def test_unverified_or_invalid_reference_is_rejected(self):
        for changes in [{"size_verified": False}, {"side_length_m": 0},
                        {"side_length_m": float("nan")}, {"marker_id": True},
                        {"marker_id": 1000}, {"dictionary": "guessed-card-size"}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_reference(dict(self.reference, **changes))

    def test_two_identical_marker_ids_do_not_define_one_world(self):
        marker = generate_marker(self.reference, pixels=140, margin=40)
        image = Image.new("RGB", (600, 300), "white")
        image.paste(marker, (20, 40))
        image.paste(marker, (350, 40))
        intrinsic = dict(self.intrinsics, width=600, height=300, cx=300, cy=150)
        detected = detect_reference(image, intrinsic, self.reference)
        self.assertEqual(detected["reason"], "duplicate_reference_id")
        self.assertIsNone(detected["world_from_camera"])

    def test_unknown_marker_and_empty_scene_return_missing(self):
        detected = detect_reference(self.frames[0]["image"], self.intrinsics,
                                     dict(self.reference, marker_id=1))
        self.assertEqual(detected["status"], "not_detected")
        blank = Image.new("RGB", (960, 640), "white")
        self.assertIsNone(detect_reference(blank, self.intrinsics, self.reference)["world_from_camera"])

    def test_reference_intrinsics_must_match_exact_raster(self):
        with self.assertRaisesRegex(ValueError, "exact working raster"):
            detect_reference(self.frames[0]["image"], dict(self.intrinsics, width=480), self.reference)


if __name__ == "__main__":
    unittest.main()
