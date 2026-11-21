"""End-to-end scene and decoded-video behavior, including provenance gates."""
import copy
import hashlib
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from photo_measure_vision.pipeline import analyze_image, analyze_frames
from photo_measure_vision.references import enroll_reference_bank


def image_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def batch_scene():
    image = Image.new("RGB", (480, 300), "white")
    draw = ImageDraw.Draw(image)
    for i in range(6):
        x, y = 40 + 150 * (i % 3), 40 + 150 * (i // 3)
        width, height = (90, 50) if i < 5 else (72, 40)
        draw.rectangle((x, y, x + width - 1, y + height - 1), fill=(55, 95, 125))
    return image


def calibration(width=480, height=300):
    return {"corners_px": [[0, 0], [width, 0], [width, height], [0, height]],
            "width_m": width / 1000, "height_m": height / 1000,
            "image_width": width, "image_height": height,
            "coplanar_asserted": True}


def video_frame(index, *, timestamp=None, shift=0, image=None):
    if image is None:
        image = Image.new("RGB", (240, 160), "white")
        ImageDraw.Draw(image).rectangle((60 + shift, 40, 139 + shift, 89), fill=(55, 95, 125))
    return {"image": image, "frame_index": index, "timestamp_s": index * 0.5 if timestamp is None else timestamp,
            "orientation_normalized": True}


class PipelineTests(unittest.TestCase):
    def test_actual_image_batch_metric_comparison(self):
        data = image_bytes(batch_scene())
        report = analyze_image(data, mode="compare", calibration=calibration(), comparable_pose=True, synthetic=True)
        self.assertEqual(report["schema_version"], "photo-measure-vision/1")
        self.assertEqual(report["media"]["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(report["summary"]["status_counts"], {"peer-consistent": 5, "different": 1})
        small = [obj for obj in report["objects"] if obj["assessment"]["status"] == "different"][0]
        self.assertAlmostEqual(small["metrics"]["width_m"], 0.072, places=9)
        self.assertAlmostEqual(small["metrics"]["height_m"], 0.040, places=9)
        self.assertAlmostEqual(small["metrics"]["area_m2"], 0.00288, places=9)
        self.assertTrue(report["review_required"])
        self.assertEqual(report["validation_status"], "synthetic")
        self.assertFalse(report["calibration"]["verified"])

    def test_uncalibrated_scene_retains_only_pixel_dimensions(self):
        report = analyze_image(image_bytes(batch_scene()), mode="measure")
        self.assertEqual(report["summary"]["object_count"], 6)
        self.assertEqual(report["summary"]["status_counts"], {"pixel-measured": 6})
        self.assertTrue(all("width_m" not in obj["metrics"] for obj in report["objects"]))

    def test_inspection_uses_explicit_batch_bank(self):
        data = image_bytes(batch_scene())
        comparison = analyze_image(data, comparable_pose=True, calibration=calibration())
        approved = [obj["instance_id"] for obj in comparison["objects"] if obj["assessment"]["status"] == "peer-consistent"]
        bank = enroll_reference_bank(comparison["objects"], approved_ids=approved, approved_by="fixture-operator", comparable_pose=True,
                                     limits={"width_m": {"min": 0.085, "max": 0.095}})
        self.assertTrue(all(ref["evidence"]["original_sha256"] == hashlib.sha256(data).hexdigest()
                            for ref in bank["references"]))
        self.assertTrue(all(ref["evidence"]["calibration"]["verified"] is False
                            for ref in bank["references"]))
        report = analyze_image(data, mode="inspect", bank=bank, comparable_pose=True, calibration=calibration())
        self.assertEqual(report["summary"]["status_counts"], {"reference-consistent": 5, "outside-spec-estimate": 1})
        self.assertEqual(report["reference_bank"]["bank_sha256"], bank["bank_sha256"])

    def test_inspection_rejects_changed_provider_code_and_detector_recipe(self):
        data = image_bytes(batch_scene())
        initial = analyze_image(data, mode="measure")
        bank = enroll_reference_bank(initial["objects"], approved_ids=[obj["instance_id"] for obj in initial["objects"][:3]], approved_by="fixture-operator", comparable_pose=True)
        with self.assertRaisesRegex(ValueError, "provenance"):
            analyze_image(data, mode="inspect", bank=bank, comparable_pose=True, options={"background_threshold": 50})
        changed = copy.deepcopy(initial["model"])
        changed["sha256"] = "b" * 64
        with patch("photo_measure_vision.pipeline.model_identity", return_value=changed):
            with self.assertRaisesRegex(ValueError, "provenance"):
                analyze_image(data, mode="inspect", bank=bank, comparable_pose=True)
        def provider(image, context):
            masks = []
            for index in range(3):
                mask = np.zeros((image.height, image.width), dtype=bool)
                mask[40:90, 40 + index * 150:130 + index * 150] = True
                masks.append({"instance_id": f"host-{index}", "mask": mask})
            return masks
        provider_identity = {"model_id": "parts", "version": "1", "sha256": "a" * 64}
        provided = analyze_image(data, mode="measure", mask_provider=provider, provider_identity=provider_identity)
        bank = enroll_reference_bank(provided["objects"], approved_ids=[obj["instance_id"] for obj in provided["objects"]], approved_by="fixture-operator", comparable_pose=True)
        with self.assertRaisesRegex(ValueError, "provenance"):
            analyze_image(data, mode="inspect", bank=bank, comparable_pose=True, mask_provider=provider, provider_identity={**provider_identity, "sha256": "b" * 64})

    def test_provider_requires_identity_and_rejects_false_identity(self):
        data = image_bytes(batch_scene())
        provider = lambda image, context: []
        with self.assertRaises(ValueError):
            analyze_image(data, mask_provider=provider)
        with self.assertRaises(ValueError):
            analyze_image(data, mask_provider=provider, provider_identity={"model_id": "parts", "version": "1", "sha256": "wrong"})
        with self.assertRaises(ValueError):
            analyze_image(data, provider_identity={"model_id": "parts", "version": "1", "sha256": "a" * 64})
        with self.assertRaises(ValueError):
            analyze_image(data, mask_provider=lambda image, context: None,
                          provider_identity={"model_id": "parts", "version": "1", "sha256": "a" * 64})

    def test_provider_receives_exact_raster_hash_and_mode(self):
        data = image_bytes(batch_scene())
        captured = {}
        def provider(image, context):
            captured.update(context)
            mask = np.zeros((image.height, image.width), dtype=bool)
            mask[40:90, 40:130] = True
            return [{"instance_id": "host-item-17", "family": "part-a", "mask": mask}]
        report = analyze_image(data, mode="measure", mask_provider=provider,
                               provider_identity={"model_id": "parts", "version": "1", "sha256": "a" * 64})
        self.assertEqual(captured["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(captured["width"], 480)
        self.assertEqual(captured["mode"], "measure")
        self.assertEqual(report["objects"][0]["instance_id"], "host-item-17")
        self.assertEqual(report["model"]["instance_provider"]["sha256"], "a" * 64)

    def test_one_item_three_frames_does_not_become_three_independent_items(self):
        report = analyze_frames([video_frame(i, shift=2 * i) for i in range(3)], mode="measure")
        self.assertEqual(report["summary"]["provisional_track_count"], 1)
        self.assertEqual(len(report["objects"]), 1)
        self.assertEqual(report["tracks"][0]["observations"], 3)
        self.assertEqual(report["tracks"][0]["independent_evidence_count"], 1)
        self.assertFalse(report["summary"]["physical_item_count_verified"])
        self.assertEqual(report["media"]["evidence_role"], "derived-video-frames")

    def test_only_explicitly_calibrated_frames_gain_metric_values(self):
        report = analyze_frames([video_frame(i) for i in range(3)], mode="measure", calibrations={0: calibration(240, 160)})
        self.assertIn("width_m", report["frames"][0]["objects"][0]["metrics"])
        self.assertNotIn("width_m", report["frames"][1]["objects"][0]["metrics"])
        self.assertNotIn("calibration", report["frames"][1])
        with self.assertRaises(ValueError):
            analyze_frames([video_frame(0)], calibrations={"0": calibration(240, 160)})
        with self.assertRaises(ValueError):
            analyze_frames([video_frame(0)], calibrations={1: calibration(240, 160)})
        with self.assertRaises(ValueError):
            analyze_frames([video_frame(0)], calibrations={0: calibration(480, 300)})

    def test_bad_frame_order_orientation_bounds_and_span_rejected(self):
        invalid = [
            [],
            [video_frame(0), video_frame(0, timestamp=0.5)],
            [video_frame(0), video_frame(1, timestamp=0)],
            [video_frame(0), video_frame(1, timestamp=15.1)],
            [video_frame(i, timestamp=0.1 * i) for i in range(31)],
            [{**video_frame(0), "orientation_normalized": False}],
            [{**video_frame(0), "image": Image.new("RGB", (1601, 8), "white")}],
        ]
        for frames in invalid:
            with self.subTest(case=len(frames)):
                with self.assertRaises(ValueError):
                    analyze_frames(frames, mode="measure")

    def test_untracked_unusable_objects_are_not_merged_under_none_identity(self):
        image = Image.new("RGB", (200, 200), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 40, 10, 60), fill="black")
        draw.rectangle((150, 180, 160, 199), fill="black")
        report = analyze_frames([video_frame(0, image=image)], mode="measure")
        # Untracked observations may be retained only in frames; they must not
        # be combined into one purported physical track or given a null ID.
        self.assertEqual(len(report["frames"][0]["objects"]), 2)
        self.assertTrue(all(obj["instance_id"] for obj in report["objects"]))
        self.assertTrue(all(track["track_id"] is not None for track in report["tracks"]))
        self.assertEqual(len({obj["instance_id"] for obj in report["objects"]}), len(report["objects"]))

    def test_excluding_all_items_cannot_leave_usable_scene_quality(self):
        data = image_bytes(batch_scene())
        first = analyze_image(data, mode="measure")
        report = analyze_image(data, mode="measure", options={"exclude_ids": [obj["instance_id"] for obj in first["objects"]]})
        self.assertEqual(report["objects"], [])
        self.assertFalse(report["quality"]["usable"])
        self.assertEqual(report["quality"]["total_objects"], 0)


if __name__ == "__main__":
    unittest.main()
