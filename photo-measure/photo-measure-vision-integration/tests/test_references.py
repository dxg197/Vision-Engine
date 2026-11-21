import copy
import unittest

from photo_measure_vision.references import enroll_reference_bank, inspect_objects, validate_reference_bank, _bank_digest
from test_comparison import observation


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.references = [observation(f"good-{i}", metric=True) for i in range(3)]
        self.ids = [obj["instance_id"] for obj in self.references]

    def bank(self, **kwargs):
        return enroll_reference_bank(self.references, approved_ids=self.ids, approved_by="operator-17", comparable_pose=True, **kwargs)

    def test_batch_approval_hash_and_no_mutation(self):
        bank = self.bank()
        validate_reference_bank(bank)
        self.assertEqual(bank["reference_count"], 3)
        self.assertEqual(bank["approval"]["approved_ids"], self.ids)
        self.assertEqual(len(bank["bank_sha256"]), 64)
        bank["references"][0]["features"]["gray_grid"][0] = 0.0
        self.assertEqual(self.references[0]["features"]["gray_grid"][0], 0.35)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            validate_reference_bank(bank)

    def test_inspection_dimensional_difference_and_estimate_limits(self):
        bank = self.bank(limits={"width_m": {"min": 0.095, "max": 0.105}})
        result = inspect_objects([observation("same", metric=True), observation("small", 0.8, metric=True)], bank, comparable_pose=True)
        self.assertEqual(result["by_id"]["same"]["status"], "reference-consistent")
        self.assertEqual(result["by_id"]["same"]["specifications"][0]["status"], "within-spec-estimate")
        self.assertEqual(result["by_id"]["small"]["status"], "outside-spec-estimate")
        self.assertTrue(result["by_id"]["same"]["review_required"])

    def test_surface_change_and_unavailable_metric_reference(self):
        objects = [observation("scratch", metric=True), observation("pixel-only")]
        objects[0]["features"]["gray_grid"][20:25] = [0.0] * 5
        result = inspect_objects(objects, self.bank(), comparable_pose=True)
        self.assertEqual(result["by_id"]["scratch"]["status"], "suspected-difference")
        self.assertEqual(result["by_id"]["pixel-only"]["status"], "unassessed")

    def test_unapproved_duplicate_unknown_and_mixed_family_rejected(self):
        parameters = {"approved_ids": self.ids, "approved_by": "op", "comparable_pose": True}
        for patch in ({"approved_by": ""}, {"comparable_pose": False}, {"approved_ids": ["good-0", "good-0", "good-1"]}, {"approved_ids": ["good-0", "good-1", "unknown"]}, {"approved_ids": self.ids[:2]}):
            with self.assertRaises(ValueError):
                enroll_reference_bank(self.references, **{**parameters, **patch})
        mixed = copy.deepcopy(self.references)
        mixed[-1]["family"] = "different-part"
        with self.assertRaises(ValueError):
            enroll_reference_bank(mixed, **parameters)
        tracked = copy.deepcopy(self.references)
        for obj in tracked:
            obj["track_id"] = "same-physical-item"
        with self.assertRaisesRegex(ValueError, "same track"):
            enroll_reference_bank(tracked, **parameters)

    def test_wrong_family_and_missing_assertions_abstain(self):
        bank = self.bank()
        self.assertEqual(inspect_objects([observation("a", metric=True)], bank)["by_id"]["a"]["status"], "unassessed")
        result = inspect_objects([observation("a", family="other", metric=True)], bank, comparable_pose=True)
        self.assertEqual(result["by_id"]["a"]["status"], "unassessed")

    def test_invalid_limits_or_recomputed_malformed_bank_rejected(self):
        for limits in ({"width_px": {"max": 10}}, {"width_m": {"min": 2, "max": 1}}, {"width_m": {"max": float("nan")}}, {"width_m": {"max": True}}):
            with self.assertRaises(ValueError):
                self.bank(limits=limits)
        bank = self.bank()
        bank["limits"] = None
        bank["bank_sha256"] = _bank_digest(bank)
        with self.assertRaisesRegex(ValueError, "explicit objects"):
            validate_reference_bank(bank)

    def test_provenance_is_bound_and_cannot_mix_or_change(self):
        provenance = {"model": {"model_id": "baseline", "version": "1", "sha256": "a" * 64}, "detector_options": {"background_threshold": 45, "min_area_px": 100, "max_objects": 30}}
        for obj in self.references:
            obj["feature_provenance"] = copy.deepcopy(provenance)
        bank = self.bank()
        self.assertEqual(bank["feature_provenance"], provenance)
        new = observation("new", metric=True)
        new["feature_provenance"] = copy.deepcopy(provenance)
        self.assertEqual(inspect_objects([new], bank, comparable_pose=True)["by_id"]["new"]["status"], "reference-consistent")
        new["feature_provenance"]["model"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "provenance differs"):
            inspect_objects([new], bank, comparable_pose=True)
        self.references[0]["feature_provenance"]["detector_options"]["background_threshold"] = 55
        with self.assertRaisesRegex(ValueError, "different feature provenance"):
            self.bank()


if __name__ == "__main__":
    unittest.main()
