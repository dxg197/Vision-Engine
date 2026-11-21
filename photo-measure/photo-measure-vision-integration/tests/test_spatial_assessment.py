"""Conservative instance association and observed-geometry assessment contracts."""
from copy import deepcopy
import unittest

import numpy as np

from photo_measure_vision.spatial_assessment import (
    associate_instances, compare_visible_geometry, measure_landmarks,
)


def scene():
    frames = []
    masks = {}
    for index in range(3):
        pose = np.eye(4)
        pose[0, 3] = index*.1
        frames.append({"frame_id": index, "width": 100, "height": 100,
                       "world_from_camera": pose.tolist()})
        entries = []
        for identity, (x0, x1) in enumerate(((10, 40), (60, 90))):
            mask = np.zeros((100, 100), dtype=bool)
            mask[10:40, x0:x1] = True
            entries.append({"instance_id": f"view-{index}-region-{identity}",
                            "family": "part", "mask": mask})
        masks[index] = entries
    points = []
    for obj in range(2):
        for i in range(8):
            points.append({"point_id": f"object-{obj}-point-{i}",
                           "point_world_m": [obj + (i % 2)*.2, ((i//2) % 2)*.3, 2+(i//4)*.1],
                           "observations": [{"frame_id": frame,
                                             "pixel": [20+50*obj+(i % 2)*5, 20+((i//2) % 2)*5]}
                                            for frame in range(3)]})
    return {"frames": frames, "points": points, "status": "reconstructed",
            "quality": {"measurement_eligible": True}}, masks


def peers(widths):
    return [{"object_id": f"part-{i}", "family": "bracket",
             "metrics": {"observed_extent_m": [width, .3, .001]}}
            for i, width in enumerate(widths)]


class SpatialAssociationTests(unittest.TestCase):
    def test_frame_local_names_are_linked_only_by_shared_tracks(self):
        report, masks = scene()
        result = associate_instances(report, masks)
        self.assertEqual(len(result["objects"]), 2)
        for item in result["objects"]:
            self.assertEqual(len(item["point_ids"]), 8)
            self.assertEqual(len(item["views"]), 3)
            self.assertFalse(item["association_verified"])
            self.assertEqual(item["metrics"]["extent_semantics"], "observed_surface_extent")
            self.assertNotIn("volume_m3", item["metrics"])
            self.assertGreater(item["ranges"][0]["range_to_observed_centroid_m"], 2)

    def test_one_view_cannot_establish_physical_instance_ownership(self):
        report, masks = scene()
        result = associate_instances(report, {0: masks[0]})
        self.assertEqual(result["objects"], [])

    def test_incompatible_families_cannot_be_merged(self):
        report, masks = scene()
        masks[1][0]["family"] = "different-part"
        masks[2][0]["family"] = "different-part-again"
        result = associate_instances(report, masks)
        self.assertEqual(len(result["objects"]), 1)
        self.assertTrue(all("object-1" in identity for identity in result["objects"][0]["point_ids"]))

    def test_equal_split_keeps_ambiguous_instance_unassigned(self):
        report, masks = scene()
        report["points"] = report["points"][:8]
        # Two equally supported regions replace one merged region in frame 1.
        masks = {0: [masks[0][0]], 1: []}
        for identity, x in enumerate((20, 30)):
            mask = np.zeros((100, 100), dtype=bool)
            mask[10:40, x:x+4] = True
            masks[1].append({"instance_id": f"split-{identity}", "family": "part", "mask": mask})
        for i, point in enumerate(report["points"]):
            point["observations"] = [point["observations"][0],
                                     {"frame_id": 1, "pixel": [20 if i < 4 else 30, 20]}]
        result = associate_instances(report, masks)
        self.assertEqual(result["objects"], [])
        self.assertGreater(result["quality"]["ambiguous_links"], 0)

    def test_overlapping_or_misaligned_masks_are_rejected(self):
        report, masks = scene()
        masks[0][1]["mask"] = masks[0][0]["mask"].copy()
        with self.assertRaisesRegex(ValueError, "overlap"):
            associate_instances(report, masks)
        report, masks = scene()
        masks[0][0]["mask"] = np.ones((99, 100), dtype=bool)
        with self.assertRaisesRegex(ValueError, "full-raster"):
            associate_instances(report, masks)

    def test_masks_cannot_claim_an_absent_frame(self):
        report, masks = scene()
        masks[10] = masks.pop(0)
        with self.assertRaisesRegex(ValueError, "absent"):
            associate_instances(report, masks)


class SpatialAssessmentTests(unittest.TestCase):
    def test_comparable_coverage_requires_an_explicit_assertion(self):
        result = compare_visible_geometry(peers([1, 1, 1, 1.5]))
        self.assertTrue(all(item["assessment"]["status"] == "unassessed" for item in result))

    def test_strict_majority_flags_a_difference_without_defect_verdict(self):
        result = compare_visible_geometry(peers([1, 1.01, 0.99, 1.02, 1.00, 1.5]),
                                          comparable_coverage=True)
        self.assertEqual([item["assessment"]["status"] for item in result],
                         ["observed-geometry-consistent"]*5 + ["observed-geometry-difference"])
        self.assertTrue(all(item["assessment"]["defect_decision"] is None for item in result))
        self.assertTrue(all(item["assessment"]["review_required"] for item in result))

    def test_two_equal_groups_do_not_invent_a_normal_group(self):
        result = compare_visible_geometry(peers([1, 1, 1, 1.5, 1.5, 1.5]),
                                          comparable_coverage=True)
        self.assertTrue(all(item["assessment"]["status"] == "unassessed" for item in result))

    def test_heterogeneous_families_are_not_combined_into_majority(self):
        items = peers([1, 1, 1, 1.5])
        items[2]["family"] = "other"
        result = compare_visible_geometry(items, comparable_coverage=True)
        self.assertTrue(all(item["assessment"]["status"] == "unassessed" for item in result))

    def test_named_landmark_limit_only_describes_that_distance(self):
        report = {"status": "reconstructed", "quality": {"measurement_eligible": True},
                  "points": [{"point_id": "base", "point_world_m": [0, 0, 0]},
                             {"point_id": "top", "point_world_m": [0, 3, 4]}]}
        output = measure_landmarks(report, [{"name": "distance", "a": "base", "b": "top",
                                            "limits_m": {"min": 4.9, "max": 5.1}}])
        self.assertEqual(output[0]["distance_m"], 5)
        self.assertEqual(output[0]["status"], "within-requested-range-estimate")
        self.assertIsNone(output[0]["uncertainty_m"])
        self.assertTrue(output[0]["review_required"])
        self.assertNotIn("defective", output[0])
        with self.assertRaises(ValueError):
            measure_landmarks(report, [{"name": "distance", "a": "base", "b": "missing"}])
        with self.assertRaises(ValueError):
            measure_landmarks(report, [{"name": "distance", "a": "base", "b": "base"}])
        with self.assertRaises(ValueError):
            measure_landmarks(report, [{"name": "distance", "a": "base", "b": "top",
                                       "limits_m": {"min": True, "max": 6}}])

    def test_landmarks_are_withheld_when_scan_requests_a_retake(self):
        report, _ = scene()
        recipe = [{"name": "extent", "a": report["points"][0]["point_id"],
                   "b": report["points"][1]["point_id"]}]
        for status, eligible in (("retake", False), ("retake", True), ("reconstructed", False)):
            report["status"] = status
            report["quality"]["measurement_eligible"] = eligible
            with self.subTest(status=status, eligible=eligible), self.assertRaisesRegex(ValueError, "eligible"):
                measure_landmarks(report, recipe)


if __name__ == "__main__":
    unittest.main()
