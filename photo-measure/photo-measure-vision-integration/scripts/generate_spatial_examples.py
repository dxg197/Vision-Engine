"""Render a deterministic moving-camera metric fixture; no real accuracy claim.

The scene contains one 200 mm ArUco reference and three textured front surfaces
at different depths. It deliberately tests scale transfer away from the marker
plane. Its ground truth is synthetic and cannot establish phone performance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image

from photo_measure_vision.spatial_reference import (_cv2, reference_object_points,
                                                   validate_reference)


def _pose(center, target):
    center, target = np.array(center, float), np.array(target, float)
    forward = target - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, down, forward])
    pose[:3, 3] = center
    return pose


def _quad(center, width, height):
    x, y, z = center
    return np.array([[x - width/2, y + height/2, z],
                     [x + width/2, y + height/2, z],
                     [x + width/2, y - height/2, z],
                     [x - width/2, y - height/2, z]], np.float64)


def _project(points, pose, intrinsic):
    world_to_camera = np.linalg.inv(pose)
    camera = (world_to_camera[:3, :3] @ points.T).T + world_to_camera[:3, 3]
    pixels = camera[:, :2] / camera[:, 2, None]
    return pixels * [intrinsic["fx"], intrinsic["fy"]] + [intrinsic["cx"], intrinsic["cy"]]


def _texture(seed, label, size=384):
    cv2 = _cv2()
    rng = np.random.default_rng(seed)
    cells = rng.integers(20, 235, (24, 24), dtype=np.uint8)
    texture = cv2.resize(cells, (size, size), interpolation=cv2.INTER_NEAREST)
    texture = cv2.cvtColor(texture, cv2.COLOR_GRAY2RGB)
    for _ in range(40):
        x, y = rng.integers(15, size-15, 2)
        radius = int(rng.integers(3, 10))
        cv2.circle(texture, (int(x), int(y)), radius, (240, 240, 240), 2)
    cv2.rectangle(texture, (4, 4), (size-5, size-5), (20, 20, 20), 5)
    cv2.putText(texture, label, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (255, 255, 255), 7)
    cv2.putText(texture, label, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (0, 0, 0), 2)
    return texture


def _draw_plane(canvas, texture, world_points, pose, intrinsic):
    cv2 = _cv2()
    h, w = texture.shape[:2]
    source = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], np.float32)
    destination = _project(world_points, pose, intrinsic).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(source, destination)
    target_size = (canvas.shape[1], canvas.shape[0])
    warped = cv2.warpPerspective(texture, matrix, target_size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), matrix, target_size,
                               flags=cv2.INTER_NEAREST)
    canvas[mask > 0] = warped[mask > 0]
    return mask > 0, destination.tolist()


def make_scene(*, frame_count=8, width=960, height=640, moving=True,
               hide_reference_after=None, pure_rotation=False):
    """Return real RGB rasters, calibration, verified reference and ground truth."""
    cv2 = _cv2()
    intrinsic = {"fx": 900.0 * width/960, "fy": 900.0 * width/960,
                 "cx": width/2, "cy": height/2, "width": width,
                 "height": height, "distortion": []}
    reference = {"dictionary": "DICT_4X4_50", "marker_id": 0,
                 "side_length_m": 0.2, "size_verified": True}
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 600)
    marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2RGB)
    objects = [
        {"instance_id": "surface-a", "family": "demo-panel", "center_m": [-0.32, 0.40, 0.18],
         "width_m": 0.22, "height_m": 0.20},
        {"instance_id": "surface-b", "family": "demo-panel", "center_m": [0.0, 0.40, 0.35],
         "width_m": 0.22, "height_m": 0.20},
        {"instance_id": "surface-c", "family": "demo-panel", "center_m": [0.32, 0.40, 0.48],
         "width_m": 0.25, "height_m": 0.20},
    ]
    textures = [_texture(410+i, name) for i, name in enumerate(["A", "B", "C"])]
    frames, frame_truth = [], []
    for index, x in enumerate(np.linspace(-0.18, 0.18, frame_count)):
        if pure_rotation:
            pose = _pose([0, 0.45, 1.5], [x * 0.5, 0.18, 0.18])
        else:
            pose = _pose([float(x) if moving else -0.18, 0.45, 1.5], [0, 0.18, 0.18])
        canvas = np.full((height, width, 3), [232, 235, 237], np.uint8)
        # White board margin makes the black marker edge unambiguous.
        _draw_plane(canvas, np.full((200, 200, 3), 255, np.uint8),
                    _quad([0, 0, -0.002], .245, .245), pose, intrinsic)
        show_reference = hide_reference_after is None or index < hide_reference_after
        if show_reference:
            _draw_plane(canvas, marker, reference_object_points(.2), pose, intrinsic)
        masks, regions = [], []
        for spec, texture in zip(objects, textures):
            mask, polygon = _draw_plane(canvas, texture,
                        _quad(spec["center_m"], spec["width_m"], spec["height_m"]), pose, intrinsic)
            masks.append({"instance_id": spec["instance_id"], "family": spec["family"], "mask": mask})
            regions.append({"instance_id": spec["instance_id"], "family": spec["family"],
                            "polygon_px": polygon})
        frame = {"image": Image.fromarray(canvas), "frame_index": index,
                 "timestamp_s": index * 0.5, "orientation_normalized": True,
                 "intrinsics": intrinsic.copy(), "world_from_camera": pose.tolist(),
                 "world_id": "synthetic-marker-world", "pose_units": "m",
                 "tracking_state": "normal", "synthetic_masks": masks}
        frames.append(frame)
        frame_truth.append({"frame_index": index, "timestamp_s": index * 0.5,
                            "world_from_camera": pose.tolist(), "regions": regions,
                            "reference_visible": show_reference})
    truth = {"synthetic_fixture": True,
             "purpose": "Test metric reconstruction of visible surfaces at different depths",
             "accuracy_claim": "No real-device accuracy claim",
             "coordinate_convention": "marker_x_right_y_up_z_out",
             "objects": objects, "frames": frame_truth,
             "expected_camera_baseline_m": 0.36 if moving and not pure_rotation else 0.0}
    return frames, intrinsic, reference, truth


def build_dataset(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    frames, intrinsic, reference, truth = make_scene()
    records = []
    for frame in frames:
        index = frame["frame_index"]
        filename = f"frame-{index:03d}.png"
        frame["image"].save(output / filename)
        labels = np.zeros((intrinsic["height"], intrinsic["width"]), np.uint8)
        for label, instance in enumerate(frame["synthetic_masks"], 1):
            labels[instance["mask"]] = label
        Image.fromarray(labels).save(output / f"mask-{index:03d}.png")
        records.append({"file": filename, "frame_index": index,
                        "timestamp_s": frame["timestamp_s"], "orientation_normalized": True,
                        "intrinsics": intrinsic, "world_from_camera": frame["world_from_camera"],
                        "world_id": frame["world_id"], "pose_units": "m", "tracking_state": "normal"})
    for name, content in [("intrinsics.json", intrinsic), ("reference.json", reference),
                          ("expected.json", truth), ("frames.json", records)]:
        (output / name).write_text(json.dumps(content, indent=2) + "\n")
    config = {"intrinsics": intrinsic, "reference": reference,
              "static_scene": True, "synthetic": True, "dense": False}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    # The printable default is 100 mm and fits ordinary paper. The rendered
    # scene intentionally uses a 200 mm reference; its separate config is the
    # authority for that synthetic image sequence.
    (output / "marker.svg").write_text(marker_svg(dict(reference, side_length_m=.1)))
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "2",
                        "-i", str(output / "frame-%03d.png"), "-c:v", "libx264",
                        "-crf", "15", "-pix_fmt", "yuv420p", "-threads", "1",
                        str(output / "scene.mp4")], check=True)
    (output / "README.txt").write_text(
        "Synthetic moving-camera fixture\n\n"
        "Eight perspective-rendered RGB views contain a 0.2 m reference and three textured "
        "planar surfaces at z=0.18, 0.35 and 0.48 m in the reference world frame. "
        "The camera translates 0.36 m. Calibration matches the exact 960 by 640 raster. "
        "The MP4 is a deterministic test input, not footage from a phone.\n\n"
        "The downloadable marker.svg is a separate printable reference with an intended "
        "100 mm black-square edge, matching the app default. Measure that edge after "
        "printing and enter its actual size. The synthetic scene/config still uses 200 mm.\n\n"
        "Masks are synthetic ground truth labels 1, 2 and 3 for surfaces A, B and C. "
        "They test the Vision Engine mask interface; no detector weights are included. "
        "Reference poses must be recovered from RGB by the default reference workflow. "
        "Ground-truth native poses are supplied only for explicit native-pose tests.\n")
    return output


def marker_svg(reference):
    """Exact vector cells with an intended physical size; printing must be checked."""
    cv2 = _cv2()
    reference = validate_reference(reference)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, reference["dictionary"]))
    cell_count = dictionary.markerSize + 2
    cells = cv2.aruco.generateImageMarker(dictionary, reference["marker_id"], cell_count)
    side = reference["side_length_m"] * 1000
    cell = side / cell_count
    width, height = side + 45, side + 10
    shapes = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}mm" height="{height:g}mm" viewBox="0 0 {width:g} {height:g}">',
              '<title>Verified size reference marker</title>',
              '<desc>Measure the outer black square after printing and enter that actual side length in the app.</desc>',
              f'<rect width="{width:g}" height="{height:g}" fill="white"/>']
    for y in range(cell_count):
        for x in range(cell_count):
            if cells[y, x] == 0:
                shapes.append(f'<rect x="{5+x*cell:.8f}" y="{5+y*cell:.8f}" width="{cell:.8f}" height="{cell:.8f}" fill="black"/>')
    label_x = side + 10
    for y, text in [(15, f"ID {reference['marker_id']}"), (25, "Black edge"), (32, f"{side:g} mm"),
                    (50, "Print at 100%"), (65, "Measure the"), (72, "black square"), (79, "after printing"),
                    (95, "Enter its"), (102, "actual size")]:
        shapes.append(f'<text x="{label_x:g}" y="{y}" font-family="sans-serif" font-size="3.5">{text}</text>')
    shapes.append('</svg>')
    return '\n'.join(shapes) + '\n'


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "examples" / "spatial")
    args = parser.parse_args()
    print(build_dataset(args.output))
