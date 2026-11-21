import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from photo_measure_vision.spatial_capture import load_capture


class NativeCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = {
            "schema_version": "diamond-spatial-capture/1", "session_id": "test-session",
            "pose_source": "arkit", "units": "m",
            "coordinate_convention": "opencv_camera_to_world",
            "raster_orientation": "native_camera_pixels", "accuracy_validated": False,
            "frames": [],
        }
        for i in range(3):
            file = self.root / f"frame_{i:04d}.png"
            Image.new("RGB", (64, 48), (i * 30, 25, 50)).save(file)
            pose = np.eye(4)
            pose[0, 3] = i * 0.1
            self.manifest["frames"].append({
                "file": file.name, "frame_index": i, "timestamp_s": i * 0.5,
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "intrinsics": {"fx": 50.0, "fy": 50.0, "cx": 31.5, "cy": 23.5,
                               "width": 64, "height": 48, "distortion": []},
                "world_from_camera": pose.tolist(), "tracking_state": "normal",
                "orientation_normalized": True,
            })
        self.write_manifest()

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest))

    def load(self):
        self.write_manifest()
        return load_capture(self.root, accept_host_asserted_poses=True)

    def test_valid_capture_keeps_geometry_and_source_evidence(self):
        result = self.load()
        self.assertEqual(len(result["frames"]), 3)
        self.assertEqual(result["frames"][2]["image"].size, (64, 48))
        self.assertEqual(result["frames"][2]["world_from_camera"][0][3], 0.2)
        self.assertEqual(result["frames"][2]["pose_units"], "m")
        self.assertEqual(result["frames"][2]["world_id"], "test-session")
        self.assertEqual(result["metadata"]["duration_s"], 1.0)
        self.assertFalse(result["metadata"]["reference_scale_checked"])
        self.assertFalse(result["metadata"]["accuracy_validated"])

    def test_provenance_acknowledgement_is_required(self):
        with self.assertRaisesRegex(ValueError, "host-asserted"):
            load_capture(self.root)

    def test_rejects_path_traversal(self):
        self.manifest["frames"][0]["file"] = "../frame_0000.png"
        with self.assertRaisesRegex(ValueError, "basenames"):
            self.load()

    def test_rejects_symlinked_image_and_manifest(self):
        image = self.root / "frame_0000.png"
        image.unlink()
        image.symlink_to(self.root / "frame_0001.png")
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.load()
        image.unlink()
        manifest = self.root / "manifest.json"
        other = self.root / "other.json"
        manifest.rename(other)
        manifest.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "regular file"):
            load_capture(self.root, accept_host_asserted_poses=True)

    def test_capture_directory_link_refused_but_linked_ancestor_resolved(self):
        self.write_manifest()
        with tempfile.TemporaryDirectory() as other:
            outer = Path(other)
            # The capture directory itself is a link: refused.
            link = outer / "capture-link"
            link.symlink_to(self.root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "real directory"):
                load_capture(link, accept_host_asserted_poses=True)
            # A link above a real capture directory (as /var -> /private/var on
            # macOS and iOS) is resolved, not refused.
            parent_link = outer / "parent-link"
            parent_link.symlink_to(self.root.parent, target_is_directory=True)
            result = load_capture(parent_link / self.root.name, accept_host_asserted_poses=True)
            self.assertEqual(len(result["frames"]), 3)

    def test_rejects_changed_image_bytes(self):
        file = self.root / "frame_0000.png"
        file.write_bytes(file.read_bytes() + b"tampered")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.load()

    def test_rejects_scaled_reflected_or_nonfinite_pose(self):
        for value in (2.0, -1.0, float("nan")):
            with self.subTest(value=value):
                self.manifest["frames"][0]["world_from_camera"][0][0] = value
                with self.assertRaises(ValueError):
                    self.load()

    def test_rejects_dimension_or_orientation_mismatch(self):
        self.manifest["frames"][0]["intrinsics"]["width"] = 65
        with self.assertRaisesRegex(ValueError, "exact saved image"):
            self.load()
        self.manifest["frames"][0]["intrinsics"]["width"] = 64
        self.manifest["frames"][0]["orientation_normalized"] = False
        with self.assertRaisesRegex(ValueError, "normalized"):
            self.load()

    def test_rejects_duplicate_frame_and_nonmonotonic_timestamp(self):
        self.manifest["frames"][1]["frame_index"] = 0
        with self.assertRaisesRegex(ValueError, "indices"):
            self.load()
        self.manifest["frames"][1]["frame_index"] = 1
        self.manifest["frames"][1]["timestamp_s"] = 0
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.load()

    def test_rejects_long_capture_lost_tracking_and_wrong_units(self):
        self.manifest["frames"][2]["timestamp_s"] = 16
        with self.assertRaisesRegex(ValueError, "15 seconds"):
            self.load()
        self.manifest["frames"][2]["timestamp_s"] = 1
        self.manifest["frames"][2]["tracking_state"] = "limited"
        with self.assertRaisesRegex(ValueError, "normal tracking"):
            self.load()
        self.manifest["frames"][2]["tracking_state"] = "normal"
        self.manifest["units"] = "cm"
        with self.assertRaisesRegex(ValueError, "metre"):
            self.load()

    def test_rejects_duplicate_json_key(self):
        file = self.root / "manifest.json"
        file.write_text('{"schema_version":"diamond-spatial-capture/1", "schema_version":"other"}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            load_capture(self.root, accept_host_asserted_poses=True)

    def test_rejects_exif_rotation(self):
        file = self.root / "frame_0000.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (64, 48)).save(file, exif=exif)
        self.manifest["frames"][0]["file"] = file.name
        self.manifest["frames"][0]["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "EXIF"):
            self.load()

    def test_rejects_too_many_frames_and_false_accuracy_claim(self):
        self.manifest["accuracy_validated"] = True
        with self.assertRaisesRegex(ValueError, "certify"):
            self.load()
        self.manifest["accuracy_validated"] = False
        self.manifest["frames"] = self.manifest["frames"] * 11
        with self.assertRaisesRegex(ValueError, "3 and 30"):
            self.load()


if __name__ == "__main__":
    unittest.main()
