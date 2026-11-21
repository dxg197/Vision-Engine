"""Multi-view point verification: what is released for measurement and what is withheld."""
import math
import unittest

import numpy as np

from photo_measure_vision.spatial_reconstruction import (POINT_RELATIVE_PRECISION,
                                                         _verify_points)

F = 600.0


def frames(count=5, spacing=0.1):
    result = {}
    for i in range(count):
        pose = np.eye(4)
        pose[0, 3] = (i - (count - 1) / 2) * spacing
        result[i] = {"world_from_camera": pose,
                     "intrinsics": {"fx": F, "fy": F, "cx": 320, "cy": 213}}
    return result


def point(pid, xyz, views=(0, 1, 2, 3, 4), parallax=10.0):
    return {"point_id": pid, "point_world_m": list(map(float, xyz)),
            "observations": [{"frame_id": v, "pixel": [0.0, 0.0]} for v in views],
            "max_parallax_deg": parallax, "reprojection_rmse_px": 0.3}


def surface_patch(prefix, centre, count=6, spacing=0.005):
    centre = np.asarray(centre, float)
    return [point(f"{prefix}{i}", centre + [spacing * (i % 3), spacing * (i // 3), 0])
            for i in range(count)]


class PointVerificationTests(unittest.TestCase):
    def test_surface_points_released_isolated_phantom_withheld(self):
        cloud = surface_patch("s", [0, 0, 1.5]) + [point("phantom", [0.3, 0.1, 1.0])]
        verified, withheld = _verify_points(cloud, frames())
        self.assertEqual({p["point_id"] for p in withheld}, {"phantom"})
        self.assertEqual(withheld[0]["support"]["withheld_reasons"], ["no_neighbouring_surface_points"])
        self.assertEqual(len(verified), 6)
        self.assertTrue(all(p["support"]["verified"] for p in verified))

    def test_two_view_point_withheld_even_on_a_surface(self):
        cloud = surface_patch("s", [0, 0, 1.5]) + [point("pair", [0.005, 0.0025, 1.5], views=(1, 2))]
        _, withheld = _verify_points(cloud, frames())
        self.assertEqual([p["point_id"] for p in withheld], ["pair"])
        self.assertIn("fewer_than_three_views", withheld[0]["support"]["withheld_reasons"])

    def test_parallax_requirement_follows_focal_length_and_precision(self):
        required = math.degrees(1 / (F * POINT_RELATIVE_PRECISION))
        cloud = surface_patch("s", [0, 0, 1.5]) + [
            point("low", [0.005, 0.0025, 1.5], parallax=required - 0.1)]
        _, withheld = _verify_points(cloud, frames())
        self.assertEqual([p["point_id"] for p in withheld], ["low"])
        self.assertIn("parallax_below_precision_target", withheld[0]["support"]["withheld_reasons"])
        self.assertAlmostEqual(withheld[0]["support"]["required_parallax_deg"], required)
        # A higher-resolution camera needs less parallax for the same precision.
        sharp = frames()
        for frame in sharp.values():
            frame["intrinsics"] = {**frame["intrinsics"], "fx": 2 * F, "fy": 2 * F}
        verified, withheld = _verify_points(surface_patch("s", [0, 0, 1.5]) + [
            point("low", [0.005, 0.0025, 1.5], parallax=required - 0.1)], sharp)
        self.assertEqual(withheld, [])

    def test_neighbour_radius_scales_with_range(self):
        # 3x3 grid, 20 mm spacing (corner diagonal 28 mm): every point has 3+ neighbours
        # inside 2% of a 1.5 m range (30 mm) and none inside 2% of 0.5 m (10 mm).
        far = surface_patch("far", [0, 0, 1.5], count=9, spacing=0.02)
        near = surface_patch("near", [0, 0, 0.5], count=9, spacing=0.02)
        verified, withheld = _verify_points(far + near, frames())
        self.assertEqual(sorted(p["point_id"] for p in verified), [f"far{i}" for i in range(9)])
        self.assertEqual(sorted(p["point_id"] for p in withheld), [f"near{i}" for i in range(9)])

    def test_empty_input(self):
        self.assertEqual(_verify_points([], frames()), ([], []))


if __name__ == "__main__":
    unittest.main()
