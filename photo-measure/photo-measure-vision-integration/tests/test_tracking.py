import unittest

from photo_measure_vision.tracking import TrackManager
from test_comparison import observation


def placed(identity, x, y=50, family="default"):
    obj = observation(identity, family=family)
    obj["centroid_px"] = [x, y]
    return obj


class TrackingTests(unittest.TestCase):
    def test_continuity_without_mutation(self):
        tracker = TrackManager(max_motion_px=30)
        first = [placed("a", 30), placed("b", 200)]
        result = tracker.update(first, 0)
        identities = [obj["track_id"] for obj in result["objects"]]
        self.assertNotIn("track_id", first[0])
        result = tracker.update([placed("c", 35), placed("d", 195)], 0.5)
        self.assertEqual([obj["track_id"] for obj in result["objects"]], identities)
        self.assertEqual([obj["track_status"] for obj in result["objects"]], ["matched", "matched"])

    def test_crossing_ambiguity_resets(self):
        tracker = TrackManager(max_motion_px=80)
        prior = tracker.update([placed("a", 40), placed("b", 60)], 0)
        old_ids = {obj["track_id"] for obj in prior["objects"]}
        result = tracker.update([placed("x", 50, 49), placed("y", 50, 51)], 0.5)
        self.assertTrue(old_ids.isdisjoint({obj["track_id"] for obj in result["objects"]}))
        self.assertEqual({obj["track_status"] for obj in result["objects"]}, {"ambiguous-reset"})

    def test_missing_observation_gap_and_family_change_do_not_reidentify(self):
        tracker = TrackManager()
        first = tracker.update([placed("a", 50)], 0)["objects"][0]["track_id"]
        tracker.update([], 0.5)
        after_miss = tracker.update([placed("a", 50)], 0.6)["objects"][0]["track_id"]
        self.assertNotEqual(first, after_miss)
        after_gap = tracker.update([placed("a", 50)], 2.0)["objects"][0]["track_id"]
        self.assertNotEqual(after_miss, after_gap)
        other_family = tracker.update([placed("a", 50, family="other")], 2.5)["objects"][0]["track_id"]
        self.assertNotEqual(after_gap, other_family)

    def test_unusable_observations_untracked_and_bad_timestamps_rejected(self):
        tracker = TrackManager()
        obj = placed("a", 40)
        obj["quality"]["usable"] = False
        result = tracker.update([obj], 0)
        self.assertIsNone(result["objects"][0]["track_id"])
        self.assertEqual(result["active_tracks"], 0)
        for time in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                tracker.update([], time)


if __name__ == "__main__":
    unittest.main()
