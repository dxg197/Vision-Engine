import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from photo_measure_vision.video import decode_video


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is an optional development dependency")
class VideoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "short.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=white:s=320x240:r=10:d=2",
                        "-c:v", "mpeg4", "-threads", "1", str(self.path)], check=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_clip_frames_have_exact_monotonic_timestamps_and_hash(self):
        result = decode_video(self.path, sample_fps=2, max_edge=160)
        self.assertEqual(len(result["frames"]), 4)
        self.assertEqual([f["timestamp_s"] for f in result["frames"]], [0, .5, 1, 1.5])
        self.assertEqual(result["frames"][0]["image"].size, (160, 120))
        self.assertTrue(all(f["orientation_normalized"] for f in result["frames"]))
        self.assertEqual(len(result["metadata"]["sha256"]), 64)
        self.assertTrue(result["metadata"]["derived_evidence"])

    def test_clip_longer_than_requested_limit_rejected(self):
        with self.assertRaisesRegex(ValueError, "no longer"):
            decode_video(self.path, max_duration_s=1)

    def test_sample_count_is_bounded(self):
        result = decode_video(self.path, sample_fps=4, max_frames=2)
        self.assertEqual(len(result["frames"]), 2)

    def test_invalid_clip_and_options_rejected(self):
        with self.assertRaises(ValueError):
            decode_video(self.path, max_frames=100)
        bad = Path(self.temp.name) / "invalid.mp4"
        bad.write_text("not a video")
        with self.assertRaises(ValueError):
            decode_video(bad)


if __name__ == "__main__":
    unittest.main()
