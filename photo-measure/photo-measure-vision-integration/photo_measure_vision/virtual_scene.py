"""A deterministic, bounded virtual scene for measurement validation.

This is an authored pinhole raster renderer, not a photorealistic game engine.
Six-faced boxes are rendered with perspective-correct textures and a ray-plane
depth buffer. Exact scene data is returned separately from RGB inference inputs
so a benchmark cannot silently substitute ideal poses, depth, or masks.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .spatial_reference import _cv2, reference_object_points


SCENARIOS = ("baseline", "size_outlier", "blur_noise", "pure_rotation",
             "low_texture", "missing_reference")
SCENE_VERSION = "1.0.0"


CAMERA_PATHS = ("line", "handheld")


def _camera_pose(center, target, roll_rad=0.0):
    center, target = np.asarray(center, float), np.asarray(target, float)
    forward = target - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    if roll_rad:
        c, s = math.cos(roll_rad), math.sin(roll_rad)
        right, down = c*right + s*down, -s*right + c*down
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([right, down, forward])
    transform[:3, 3] = center
    return transform


def _vertical_quad(center, width, height):
    x, y, z = center
    return np.array([[x-width/2, y+height/2, z], [x+width/2, y+height/2, z],
                     [x+width/2, y-height/2, z], [x-width/2, y-height/2, z]])


def _box_faces(center, dimensions):
    """Six quads; vertex order maps a rectangular texture to each face."""
    low = np.asarray(center) - np.asarray(dimensions)/2
    high = np.asarray(center) + np.asarray(dimensions)/2
    x0, y0, z0 = low
    x1, y1, z1 = high
    return [
        ("front", np.array([[x0,y1,z1], [x1,y1,z1], [x1,y0,z1], [x0,y0,z1]])),
        ("back", np.array([[x1,y1,z0], [x0,y1,z0], [x0,y0,z0], [x1,y0,z0]])),
        ("left", np.array([[x0,y1,z0], [x0,y1,z1], [x0,y0,z1], [x0,y0,z0]])),
        ("right", np.array([[x1,y1,z1], [x1,y1,z0], [x1,y0,z0], [x1,y0,z1]])),
        ("top", np.array([[x0,y1,z0], [x1,y1,z0], [x1,y1,z1], [x0,y1,z1]])),
        ("bottom", np.array([[x0,y0,z1], [x1,y0,z1], [x1,y0,z0], [x0,y0,z0]])),
    ]


def _texture(seed, color, *, textured=True, size=256):
    cv2 = _cv2()
    if not textured:
        return np.full((size, size, 3), color, np.uint8)
    rng = np.random.default_rng(seed)
    pattern = rng.integers(40, 225, (16, 16), dtype=np.uint8)
    pattern = cv2.resize(pattern, (size, size), interpolation=cv2.INTER_NEAREST)
    tint = np.asarray(color, float)
    texture = np.clip(pattern[:, :, None] * .65 + tint * .35, 0, 255).astype(np.uint8)
    for _ in range(24):
        x, y = map(int, rng.integers(8, size-8, 2))
        cv2.circle(texture, (x, y), int(rng.integers(2, 7)), (245, 245, 245), 1)
    return texture


def _render_face(rgb, depth, labels, rays_world, pose, intrinsics, quad, texture, label):
    """Project one finite plane and update its exact metric camera-Z depth."""
    cv2 = _cv2()
    camera = (quad-pose[:3, 3]) @ pose[:3, :3]
    # All authored scene faces are in front of every camera. Refuse rather than
    # pretend this simple renderer implements near-plane polygon clipping.
    if np.any(camera[:, 2] <= 1e-6):
        raise ValueError("virtual face crosses the camera plane")
    projected = camera[:, :2] / camera[:, 2, None]
    projected = projected * [intrinsics["fx"], intrinsics["fy"]]
    projected += [intrinsics["cx"], intrinsics["cy"]]
    normal = np.cross(quad[1]-quad[0], quad[3]-quad[0])
    normal /= np.linalg.norm(normal)
    denominator = rays_world @ normal
    numerator = float((quad[0]-pose[:3, 3]) @ normal)
    with np.errstate(divide="ignore", invalid="ignore"):
        face_depth = numerator/denominator
    h, w = texture.shape[:2]
    source = np.array([[0,0], [w-1,0], [w-1,h-1], [0,h-1]], np.float32)
    transform = cv2.getPerspectiveTransform(source, projected.astype(np.float32))
    target_size = (rgb.shape[1], rgb.shape[0])
    warped = cv2.warpPerspective(texture, transform, target_size, flags=cv2.INTER_LINEAR)
    # Evaluate finite face membership in its own two orthogonal axes. This
    # avoids assigning depth just outside a face due to polygon rounding.
    safe_depth = np.where(np.isfinite(face_depth), face_depth, 0.)
    point = pose[:3, 3] + safe_depth[:, :, None] * rays_world
    relative = point-quad[0]
    u, v = quad[1]-quad[0], quad[3]-quad[0]
    u_value, v_value = (relative @ u)/(u @ u), (relative @ v)/(v @ v)
    inside = (u_value >= 0) & (u_value <= 1) & (v_value >= 0) & (v_value <= 1)
    accepted = inside & np.isfinite(face_depth) & (face_depth > 0) & (face_depth < depth)
    rgb[accepted] = warped[accepted]
    depth[accepted] = face_depth[accepted]
    labels[accepted] = label


def make_virtual_scene(scenario="baseline", *, frame_count=8, width=640, height=426,
                       seed=20261120, translation_m=.44, blur_sigma=None,
                       noise_std=None, outlier_scale=1.30, camera_path="line"):
    """Return ``(rgb_frames, intrinsics, reference, separate_truth)``.

    RGB frame dictionaries deliberately contain no ground-truth poses, depth,
    masks, object dimensions, or tracking state. Camera intrinsics and the
    declared known-size marker are legitimate inputs. Scene surfaces use
    marker-world x-right, y-up, z-out coordinates. Truth depth is optical-axis
    Z in metres, not Euclidean range. Zero labels denote the environment or
    marker; object labels are one through three.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown virtual scenario: {scenario}")
    if camera_path not in CAMERA_PATHS:
        raise ValueError(f"camera_path must be one of {CAMERA_PATHS}")
    if type(frame_count) is not int or not 3 <= frame_count <= 12:
        raise ValueError("frame_count must be an integer from 3 to 12")
    if type(width) is not int or type(height) is not int or not (160 <= width <= 960 and 120 <= height <= 640):
        raise ValueError("virtual raster must be 160..960 by 120..640")
    if type(seed) is not int or not 0 <= seed <= 2**32-1:
        raise ValueError("seed must be an unsigned 32-bit integer")
    for name, value, low, high in [("translation_m", translation_m, 0, .6),
                                   ("outlier_scale", outlier_scale, 1, 1.5)]:
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} is outside the supported renderer range")
    blur_sigma = (1.6 if scenario == "blur_noise" else 0.) if blur_sigma is None else blur_sigma
    noise_std = (5. if scenario == "blur_noise" else 0.) if noise_std is None else noise_std
    for name, value, maximum in [("blur_sigma", blur_sigma, 5), ("noise_std", noise_std, 30)]:
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or not 0 <= value <= maximum:
            raise ValueError(f"{name} is outside the supported renderer range")
    cv2 = _cv2()
    intrinsic = {"fx": 600.*width/640, "fy": 600.*width/640,
                 "cx": width/2, "cy": height/2, "width": width, "height": height,
                 "distortion": []}
    reference = {"dictionary": "DICT_4X4_50", "marker_id": 0,
                 "side_length_m": .2, "size_verified": True}
    objects = []
    for index, (x, z) in enumerate([(-.34,.20), (0.,.38), (.34,.55)]):
        dimensions = [.22, .30, .18]
        if scenario == "size_outlier" and index == 2:
            dimensions[0] *= outlier_scale
        center = [x, -.34, z]
        objects.append({"instance_id": f"box-{'abc'[index]}", "label_id": index+1,
                        "family": "virtual-box", "center_m": center, "dimensions_m": dimensions,
                        "bounds_min_m": (np.array(center)-np.array(dimensions)/2).tolist(),
                        "bounds_max_m": (np.array(center)+np.array(dimensions)/2).tolist(),
                        "geometry_variation": "wider" if scenario == "size_outlier" and index == 2 else "nominal"})
    textured = scenario != "low_texture"
    surfaces = []
    surfaces.append((_vertical_quad([0,-.12,-.03], 2.8, 2.),
                     _texture(seed+70, [219,225,232], textured=False), 0))
    floor = np.array([[-1.4,-.50,-.03], [1.4,-.50,-.03], [1.4,-.50,1.30], [-1.4,-.50,1.30]])
    surfaces.append((floor, _texture(seed+80, [183,193,202], textured=textured), 0))
    surfaces.append((_vertical_quad([0,0,-.001], .25, .25), np.full((128,128,3),255,np.uint8), 0))
    if scenario != "missing_reference":
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 0, 600)
        surfaces.append((reference_object_points(.2), cv2.cvtColor(marker,cv2.COLOR_GRAY2RGB), 0))
    colors = [[95,165,209], [212,164,93], [149,187,123]]
    for index, obj in enumerate(objects):
        for face_index, (name, quad) in enumerate(_box_faces(obj["center_m"], obj["dimensions_m"])):
            texture = _texture(seed+100+index*17+face_index, colors[index], textured=textured)
            # Constant face shading gives six-sided solids a readable shape.
            texture = np.clip(texture.astype(float)*([1,.72,.84,.9,1.08,.65][face_index]),0,255).astype(np.uint8)
            surfaces.append((quad, texture, obj["label_id"]))
    yy, xx = np.mgrid[:height, :width]
    rays_camera = np.stack([(xx-intrinsic["cx"])/intrinsic["fx"],
                            (yy-intrinsic["cy"])/intrinsic["fy"], np.ones_like(xx)], axis=-1)
    frames, truth_frames, camera_centers = [], [], []
    # "handheld": the same sideways sweep with a seeded vertical/depth wobble,
    # aiming jitter and roll, so epipolar geometry is not one shared plane.
    path_rng = np.random.default_rng(seed + 20000)
    phase = path_rng.uniform(0, 2*math.pi, 2)
    for index, x in enumerate(np.linspace(-translation_m/2, translation_m/2, frame_count)):
        t = index / max(frame_count-1, 1)
        if scenario == "pure_rotation":
            pose = _camera_pose([0,.28,1.65], [float(x)*.5,-.27,.2])
        elif camera_path == "handheld":
            center = [float(x) + path_rng.normal(0, .008),
                      .28 + .06*math.sin(2*math.pi*1.3*t + phase[0]) + path_rng.normal(0, .008),
                      1.65 + .08*math.cos(2*math.pi*t + phase[1]) + path_rng.normal(0, .008)]
            target = [path_rng.normal(0, .04), -.27 + path_rng.normal(0, .03), .2]
            pose = _camera_pose(center, target, roll_rad=math.radians(path_rng.uniform(-6, 6)))
        else:
            pose = _camera_pose([float(x),.28,1.65], [0,-.27,.2])
        camera_centers.append(pose[:3,3])
        rgb = np.full((height,width,3), [235,239,243], np.uint8)
        depth = np.full((height,width), np.inf, np.float64)
        labels = np.zeros((height,width), np.uint16)
        rays_world = rays_camera @ pose[:3,:3].T
        for quad, texture, label in surfaces:
            _render_face(rgb, depth, labels, rays_world, pose, intrinsic, quad, texture, label)
        if blur_sigma:
            rgb = cv2.GaussianBlur(rgb, (0,0), float(blur_sigma))
        if noise_std:
            rng = np.random.default_rng(seed+10000+index)
            rgb = np.clip(rgb.astype(float)+rng.normal(0,noise_std,rgb.shape),0,255).astype(np.uint8)
        depth[~np.isfinite(depth)] = np.nan
        frames.append({"image": Image.fromarray(rgb), "frame_index": index,
                       "timestamp_s": index*.5, "orientation_normalized": True,
                       "intrinsics": intrinsic.copy()})
        truth_frames.append({"frame_index": index, "world_from_camera": pose.tolist(),
                             "depth_z_m": depth.astype(np.float32), "instance_labels": labels})
    centers = np.asarray(camera_centers)
    baseline = float(np.max(np.linalg.norm(centers[:,None,:]-centers[None,:,:],axis=-1)))
    truth = {"schema": "diamond-virtual-scene-truth/1", "generator_version": SCENE_VERSION,
             "scenario": scenario, "seed": seed, "synthetic": True,
             "renderer": "pinhole_textured_quads_with_metric_z_buffer",
             "limitations": ["No photorealistic materials or lighting", "No rolling shutter or lens distortion",
                             "No physical phone or defect-detector accuracy claim", "Textures are authored to support tracking"],
             "coordinate_convention": "marker_x_right_y_up_z_out_camera_x_right_y_down_z_forward",
             "depth_convention": "optical_axis_z_m_not_range", "environment_label_id": 0,
             "objects": objects, "frames": truth_frames,
             "expected_camera_baseline_m": baseline,
             "settings": {"frame_count": frame_count, "width": width, "height": height,
                          "translation_m": float(translation_m), "blur_sigma": float(blur_sigma),
                          "noise_std": float(noise_std), "outlier_scale": float(outlier_scale),
                          "camera_path": camera_path},
             "expected_geometry_outliers": ["box-c"] if scenario == "size_outlier" else []}
    return frames, intrinsic, reference, truth


def write_virtual_scene(output, scenario="baseline", **kwargs):
    """Write input-only RGB/config and a physically separate truth directory."""
    output = Path(output)
    frames, intrinsic, reference, truth = make_virtual_scene(scenario, **kwargs)
    inputs, truth_dir = output/"inputs", output/"truth"
    inputs.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)
    frame_records = []
    for frame in frames:
        filename = f"frame-{frame['frame_index']:03d}.png"
        frame["image"].save(inputs/filename)
        frame_records.append({"file": filename, "frame_index": frame["frame_index"],
                              "timestamp_s": frame["timestamp_s"], "orientation_normalized": True})
    (inputs/"frames.json").write_text(json.dumps(frame_records,indent=2)+"\n")
    (inputs/"config.json").write_text(json.dumps({"intrinsics":intrinsic, "reference":reference,
                                                 "static_scene":True, "synthetic":True},indent=2)+"\n")
    serializable_truth = deepcopy({key:value for key,value in truth.items() if key != "frames"})
    serializable_truth["frames"] = []
    for frame in truth["frames"]:
        filename = f"frame-{frame['frame_index']:03d}.npz"
        np.savez_compressed(truth_dir/filename, depth_z_m=frame["depth_z_m"],
                            instance_labels=frame["instance_labels"])
        serializable_truth["frames"].append({"frame_index": frame["frame_index"],
                                             "world_from_camera": frame["world_from_camera"],
                                             "arrays_file": filename})
    (truth_dir/"truth.json").write_text(json.dumps(serializable_truth,indent=2,allow_nan=False)+"\n")
    (output/"README.txt").write_text(
        "Controlled virtual measurement scene\n\n"
        "Only inputs/ is passed to RGB reference reconstruction. truth/ is read afterwards by the scorer. "
        "Do not add ground-truth camera poses, masks, or depth to inference frames. Known marker size and exact "
        "camera calibration are legitimate inputs.\n\n"
        "Depth maps contain optical-axis Z in metres; labels 1, 2, and 3 identify the boxes, while 0 denotes "
        "the environment or marker. NPZ files must be loaded with allow_pickle=False.\n\n"
        "This authored pinhole raster renderer includes finite solid boxes, perspective, occlusion, "
        "and a metric z buffer. It is not a photorealistic simulator or a validation of phone accuracy.\n")
    return output
