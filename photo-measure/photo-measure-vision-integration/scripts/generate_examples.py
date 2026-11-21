"""Regenerate synthetic examples and verify their known geometry.

No example is a real inspection or a demonstration of field accuracy. Video
generation requires the optional local FFmpeg executable with libx264 support.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from photo_measure_vision.pipeline import analyze_image, analyze_video

WIDTH, HEIGHT = 800, 480
POSITIONS = [(90, 100), (350, 100), (610, 100), (90, 300), (350, 300), (610, 300)]
BLUE = (42, 112, 177)


def scene(widths, *, offset=0):
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    for (x, y), width in zip(POSITIONS, widths):
        # Pillow's rectangle endpoint is inclusive: width - 1 preserves the
        # exact count of physical pixel cells in the synthetic silhouette.
        draw.rectangle((x+offset, y, x+offset+width-1, y+59), fill=BLUE)
    return image


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()
    output = ROOT / "examples"
    output.mkdir(exist_ok=True)
    config = {
        "calibration": {"corners_px": [[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]],
                        "width_m": .8, "height_m": .48,
                        "image_width": WIDTH, "image_height": HEIGHT,
                        "coplanar_asserted": True},
        "options": {"family": "default", "background_threshold": 45, "min_area_px": 100},
        "comparable_pose": True, "synthetic": True,
    }
    write_json(output / "image_config.json", config)
    write_json(output / "video_config.json", {"comparable_pose": True, "synthetic": True})
    write_json(output / "limits.json", {"width_m": {"min": .095, "max": .105},
                                         "height_m": {"min": .057, "max": .063},
                                         "area_m2": {"min": .0057, "max": .0063}})
    definitions = {
        "known_good_scene.png": ([100] * 6, {"peer-consistent": 6}),
        "batch_scene.png": ([100] * 5 + [80], {"peer-consistent": 5, "different": 1}),
        "balanced_scene.png": ([100] * 3 + [80] * 3, {"ambiguous": 6}),
    }
    expected = {
        "validation_status": "synthetic",
        "description": "Programmatically constructed flat silhouettes with known pixel-cell dimensions. These are software fixtures, not evidence of physical accuracy or defect detection performance.",
        "working_size": [WIDTH, HEIGHT], "meters_per_pixel": .001,
        "calibration_basis": "The entire synthetic raster is declared as a known .8 m by .48 m plane; this is not automatic scale recovery.",
        "scenes": {},
    }
    for name, (widths, statuses) in definitions.items():
        scene(widths).save(output / name)
        report = analyze_image((output / name).read_bytes(), mode="compare", **config)
        assert report["summary"]["status_counts"] == statuses, report["summary"]
        assert len(report["objects"]) == 6
        for obj, width in zip(report["objects"], widths):
            assert abs(obj["metrics"]["width_m"] - width / 1000) < 1e-10
            assert abs(obj["metrics"]["height_m"] - .06) < 1e-10
            assert abs(obj["metrics"]["area_m2"] - width * 60 / 1e6) < 1e-10
        expected["scenes"][name] = {
            "object_count": 6, "expected_status_counts": statuses,
            "widths_px": widths, "heights_px": [60] * 6,
            "widths_m": [width / 1000 for width in widths],
            "heights_m": [.06] * 6, "area_m2": [width * 60 / 1e6 for width in widths],
            "object_ids": [obj["instance_id"] for obj in report["objects"]],
        }
    if not args.skip_video:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            parser.error("FFmpeg is required to regenerate the example video; use --skip-video for stills")
        with tempfile.TemporaryDirectory(prefix="synthetic-batch-video-") as temp:
            for index in range(30):
                # Six pixels of translation per sampled half second at 2 fps;
                # no camera motion, occlusion, size changes, or duplicate parts.
                scene([100] * 5 + [80], offset=round(index * 1.2)).save(Path(temp) / f"frame-{index:03d}.png")
            subprocess.run([ffmpeg, "-y", "-v", "error", "-framerate", "10",
                            "-i", str(Path(temp) / "frame-%03d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                            "-movflags", "+faststart", "-threads", "1",
                            str(output / "batch_video.mp4")], check=True)
        report = analyze_video(output / "batch_video.mp4", mode="compare", comparable_pose=True, synthetic=True)
        assert len(report["frames"]) == 6
        assert len(report["tracks"]) == 6, len(report["tracks"])
        assert report["summary"]["status_counts"] == {"peer-consistent": 5, "different": 1}, report["summary"]
        assert all(track["observations"] == 6 for track in report["tracks"])
        expected["video"] = {"file": "batch_video.mp4", "duration_s": 3,
                             "sampled_frames": 6, "track_count": 6, "observations_per_track": 6,
                             "expected_status_counts": {"peer-consistent": 5, "different": 1},
                             "metric_calibration_supplied": False,
                             "description": "Six synthetic objects translate together with a fixed camera. Each track is counted once; repeated frames do not increase confidence. Compression may slightly change silhouette pixel dimensions."}
    write_json(output / "expected.json", expected)
    print("Synthetic fixtures generated and known geometry/status expectations verified.")


if __name__ == "__main__":
    main()
