import io
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image, ImageDraw

from photo_measure_vision.geometry import calibrate_rectangle, map_points, mask_measurements
from photo_measure_vision.images import extract_observations, load_image


def calibration(width=200, height=100):
    return {"corners_px": [[0, 0], [width, 0], [width, height], [0, height]],
            "width_m": width / 1000, "height_m": height / 1000,
            "image_width": width, "image_height": height, "coplanar_asserted": True}


class GeometryTests(unittest.TestCase):
    def test_existing_photo_measure_javascript_conformance(self):
        vectors = json.loads((Path(__file__).resolve().parents[1] / "examples" / "geometry_conformance.json").read_text())
        for case in vectors["cases"]:
            with self.subTest(case=case["name"]):
                spec = case["calibration"]
                solved = calibrate_rectangle(spec, (spec["image_width"], spec["image_height"]))
                np.testing.assert_allclose(map_points(solved, case["points_px"]), case["expected_m"], rtol=1e-9, atol=1e-12)

    def test_pixel_cell_dimensions_and_hole_area(self):
        mask = np.zeros((100, 200), dtype=bool)
        mask[20:40, 30:80] = True
        mask[25:35, 40:50] = False
        metrics = mask_measurements(mask, calibrate_rectangle(calibration(), (200, 100)))
        self.assertAlmostEqual(metrics["width_m"], .05)
        self.assertAlmostEqual(metrics["height_m"], .02)
        self.assertEqual(metrics["area_px2"], 900)
        self.assertAlmostEqual(metrics["area_m2"], .0009)

    def test_perspective_reference_reprojects(self):
        spec = calibration()
        spec["corners_px"] = [[20, 10], [180, 15], [160, 90], [30, 80]]
        solved = calibrate_rectangle(spec, (200, 100))
        actual = map_points(solved, np.array(spec["corners_px"]))
        np.testing.assert_allclose(actual, [[0, 0], [.2, 0], [.2, .1], [0, .1]], atol=1e-10)

    def test_rotation_keeps_dimensions(self):
        mask = np.zeros((100, 200), dtype=bool)
        mask[20:40, 30:80] = True
        first = mask_measurements(mask)
        rotated = mask_measurements(np.rot90(mask))
        self.assertAlmostEqual(first["width_px"], rotated["width_px"])
        self.assertAlmostEqual(first["height_px"], rotated["height_px"])

    def test_invalid_calibration_rejected(self):
        cases = [{"coplanar_asserted": False}, {"image_width": 199}, {"width_m": float("nan")},
                 {"corners_px": [[0, 0], [200, 100], [200, 0], [0, 100]]},
                 {"corners_px": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                calibrate_rectangle({**calibration(), **change}, (200, 100))


class ImageTests(unittest.TestCase):
    def test_scene_extracts_all_items_and_metric_silhouettes(self):
        image = Image.new("RGB", (200, 100), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 20, 69, 39), fill=(40, 70, 100))
        draw.rectangle((120, 20, 169, 39), fill=(40, 70, 100))
        result = extract_observations(image, calibration=calibration())
        self.assertTrue(result["quality"]["usable"])
        self.assertEqual(len(result["objects"]), 2)
        for obj in result["objects"]:
            self.assertAlmostEqual(obj["metrics"]["width_m"], .05)
            self.assertAlmostEqual(obj["metrics"]["height_m"], .02)
            self.assertEqual(len(obj["features"]["gray_grid"]), 64)

    def test_exif_orientation_and_original_hash(self):
        image = Image.new("RGB", (100, 60), "red")
        exif = Image.Exif()
        exif[274] = 6
        output = io.BytesIO()
        image.save(output, "JPEG", exif=exif)
        normalized, metadata = load_image(output.getvalue())
        self.assertEqual(normalized.size, (60, 100))
        self.assertTrue(metadata["orientation_normalized"])
        self.assertEqual(metadata["original_width"], 100)
        self.assertEqual(metadata["width"], 60)
        self.assertEqual(len(metadata["sha256"]), 64)

    def test_grayscale_and_alpha_supported(self):
        for mode, color in (("L", 120), ("RGBA", (0, 0, 0, 0))):
            data = io.BytesIO()
            Image.new(mode, (80, 60), color).save(data, "PNG")
            image, _ = load_image(data.getvalue())
            self.assertEqual(image.mode, "RGB")
            if mode == "RGBA":
                self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))

    def test_masks_reject_shape_dtype_overlap_and_duplicate_id(self):
        image = Image.new("RGB", (80, 60), "white")
        mask = np.zeros((60, 80), dtype=bool)
        mask[20:40, 20:40] = True
        bad = [
            [{"instance_id": "a", "mask": mask.T}],
            [{"instance_id": "a", "mask": mask.astype(np.uint8)}],
            [{"instance_id": "a", "mask": mask}, {"instance_id": "b", "mask": mask}],
            [{"instance_id": "a", "mask": mask}, {"instance_id": "a", "mask": mask}],
        ]
        for masks in bad:
            with self.subTest(masks=len(masks)), self.assertRaises(ValueError):
                extract_observations(image, masks=masks)

    def test_clipped_mask_is_not_usable(self):
        mask = np.zeros((60, 80), dtype=bool)
        mask[0:20, 20:40] = True
        result = extract_observations(Image.new("RGB", (80, 60)), masks=[{"instance_id": "a", "mask": mask}])
        self.assertFalse(result["objects"][0]["quality"]["usable"])
        self.assertIn("object_touches_image_border", result["objects"][0]["quality"]["reasons"])

    def test_empty_or_complex_background_abstains(self):
        empty = extract_observations(Image.new("RGB", (80, 60), "white"))
        self.assertEqual(empty["objects"], [])
        self.assertFalse(empty["quality"]["usable"])
        rgb = np.zeros((60, 80, 3), dtype=np.uint8)
        rgb[:, 40:] = 255
        result = extract_observations(Image.fromarray(rgb))
        self.assertFalse(result["quality"]["usable"])

    def test_hole_descriptor_and_area(self):
        image = Image.new("RGB", (80, 60), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 59, 49), fill="black")
        draw.rectangle((20, 20, 29, 29), fill="white")
        result = extract_observations(image)
        obj = result["objects"][0]
        self.assertEqual(obj["metrics"]["area_px2"], 1900)
        self.assertAlmostEqual(obj["features"]["hole_ratio"], .05)
        self.assertGreater(max(obj["features"]["gray_grid"]), 0)


if __name__ == "__main__":
    unittest.main()
