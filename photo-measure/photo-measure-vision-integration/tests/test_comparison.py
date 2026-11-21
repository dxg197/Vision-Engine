import copy
import unittest

from photo_measure_vision.comparison import compare_objects


def observation(identity, size=1.0, color=0.35, family="default", metric=False):
    result = {
        "instance_id": identity, "family": family,
        "bbox_px": [0, 0, 100 * size, 50 * size], "centroid_px": [50, 25],
        "metrics": {"width_px": 100 * size, "height_px": 50 * size, "area_px2": 5000 * size * size},
        "features": {"aspect_ratio": 2.0, "fill_ratio": 1.0, "mean_rgb": [color] * 3, "gray_grid": [color] * 64, "hole_ratio": 0.0, "edge_energy": 0.0},
        "quality": {"usable": True, "reasons": []}, "source": "foreground-baseline",
    }
    if metric:
        result["metrics"].update(width_m=0.1 * size, height_m=0.05 * size, area_m2=0.005 * size * size)
    return result


class ComparisonTests(unittest.TestCase):
    def test_five_peers_and_undersized_item(self):
        objects = [observation(f"good-{i}") for i in range(5)] + [observation("small", 0.8)]
        result = compare_objects(objects, comparable_pose=True)
        self.assertEqual(result["by_id"]["small"]["status"], "different")
        self.assertEqual(result["summary"]["status_counts"], {"different": 1, "peer-consistent": 5})
        self.assertIn("width", result["by_id"]["small"]["exceeded_features"])
        self.assertTrue(all(item["review_required"] for item in result["by_id"].values()))

    def test_surface_mark(self):
        objects = [observation(str(i)) for i in range(6)]
        objects[-1]["features"]["gray_grid"][25:29] = [0.0] * 4
        result = compare_objects(objects, comparable_pose=True)
        self.assertEqual(result["by_id"]["5"]["status"], "different")
        self.assertIn("grid_peak", result["by_id"]["5"]["exceeded_features"])

    def test_balanced_clusters_abstain(self):
        objects = [observation(str(i), size=1 if i < 3 else 0.7) for i in range(6)]
        result = compare_objects(objects, comparable_pose=True)
        self.assertEqual(set(item["status"] for item in result["by_id"].values()), {"ambiguous"})
        self.assertEqual(result["summary"]["groups"][0]["dominant_count"], 0)

    def test_two_objects_and_three_with_one_outlier_abstain(self):
        for objects in ([observation("1"), observation("2")], [observation("1"), observation("2"), observation("3", 0.5)]):
            result = compare_objects(objects, comparable_pose=True)
            self.assertTrue(all(item["status"] == "ambiguous" for item in result["by_id"].values()))

    def test_whole_group_consistent_does_not_approve(self):
        objects = [observation(str(i), 0.5) for i in range(6)]
        result = compare_objects(objects, comparable_pose=True)
        self.assertEqual(set(item["status"] for item in result["by_id"].values()), {"peer-consistent"})
        self.assertIn("whole group", result["warnings"][0])

    def test_missing_assertion_unusable_and_mixed_families(self):
        objects = [observation(str(i), family="a" if i < 3 else "b") for i in range(6)]
        self.assertEqual(compare_objects(objects)["summary"]["status_counts"], {"unassessed": 6})
        result = compare_objects(objects, comparable_pose=True)
        self.assertEqual(len(result["summary"]["groups"]), 2)
        objects[0]["quality"] = {"usable": False, "reasons": ["clipped"]}
        result = compare_objects(objects, comparable_pose=True)
        self.assertEqual(result["by_id"]["0"]["status"], "unassessed")
        self.assertEqual(result["by_id"]["1"]["status"], "ambiguous")
        self.assertEqual(result["by_id"]["3"]["status"], "peer-consistent")

    def test_metric_measurements_take_precedence_over_pixel_scale(self):
        objects = [observation(str(i), metric=True) for i in range(4)]
        objects[-1]["metrics"].update(width_px=70, height_px=35, area_px2=2450)
        result = compare_objects(objects, comparable_pose=True)
        self.assertEqual(result["summary"]["status_counts"], {"peer-consistent": 4})
        self.assertEqual(result["summary"]["groups"][0]["dimension_space"], "metric")

    def test_invalid_or_nonfinite_inputs_rejected(self):
        duplicate = [observation("a"), observation("a")]
        malformed = [observation("a")]
        malformed[0]["features"]["gray_grid"][0] = float("nan")
        for objects in (duplicate, malformed):
            with self.assertRaises(ValueError):
                compare_objects(objects, comparable_pose=True)
        with self.assertRaises(ValueError):
            compare_objects([], comparable_pose=True, thresholds={"typo": 1})
        with self.assertRaises(ValueError):
            compare_objects([], minimum_group=2)

    def test_input_not_mutated_and_empty_scene_allowed(self):
        objects = [observation(str(i)) for i in range(3)]
        saved = copy.deepcopy(objects)
        compare_objects(objects, comparable_pose=True)
        self.assertEqual(objects, saved)
        self.assertEqual(compare_objects([])["summary"]["total"], 0)


if __name__ == "__main__":
    unittest.main()
