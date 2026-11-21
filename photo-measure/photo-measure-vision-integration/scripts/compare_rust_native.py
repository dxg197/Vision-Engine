"""Native-pose path: compare the Rust core with the Python pipeline.

This is NOT the virtual benchmark. Phones supply metric camera poses from
ARKit/ARCore, so this test gives both implementations the rendered RGB frames
plus the scene's true camera poses perturbed by seeded noise (an AR stand-in;
default 5 mm and 0.3 degrees per frame). Both reports are scored with the same
truth-separated evaluator and the surface-distance scorer.

Usage:
  python scripts/compare_rust_native.py <pm-reconstruct binary> <out dir> <case dir>...
"""
from pathlib import Path
import json
import subprocess
import sys
import time
import zlib

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from photo_measure_vision.spatial_reconstruction import reconstruct_frames  # noqa: E402
from photo_measure_vision.virtual_benchmark import evaluate_reconstruction  # noqa: E402
from score_surface_distance import load_truth, point_errors  # noqa: E402

import os

# PM_NOISE=jitter: independent per-frame noise (5 mm, 0.3 deg).
# PM_NOISE=drift: random walk, 3 mm and 0.15 deg per frame (closer to AR odometry).
NOISE = os.environ.get("PM_NOISE", "jitter")
# PM_NOISE=none: exact poses (refinement must not make them worse).
POSE_NOISE_M, POSE_NOISE_DEG = {"jitter": (0.005, 0.3), "drift": (0.003, 0.15), "none": (0.0, 0.0)}[NOISE]
RUST_OPTIONS = json.loads(os.environ.get("PM_RUST_OPTIONS", "null"))
# PM_SKIP_PYTHON=1: run only the Rust core (the Python columns repeat the Rust result's status only).
SKIP_PYTHON = os.environ.get("PM_SKIP_PYTHON") == "1"
# PM_AR_SCALE=1.05: the AR world is 5% too large (camera centres scaled about the origin).
AR_SCALE = float(os.environ.get("PM_AR_SCALE", "1"))
# PM_REFERENCE=1: pass the scene's printed marker (DICT_4X4_50 id 0, 0.2 m) for the scale check.
REFERENCE = {"dictionary": "DICT_4X4_50", "marker_id": 0, "side_length_m": 0.2} if os.environ.get("PM_REFERENCE") == "1" else None


def rotation_noise(rng, sigma_deg):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = np.radians(rng.normal(0, sigma_deg))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def noisy_poses(truth_frames, rng):
    """AR stand-in poses: jitter (independent) or drift (accumulated random walk)."""
    out, walk_r, walk_t = {}, np.eye(3), np.zeros(3)
    for frame in truth_frames:
        pose = np.asarray(frame["world_from_camera"], float).copy()
        if NOISE == "drift":
            if out:  # the first frame defines the AR world; error accumulates after it
                walk_r = rotation_noise(rng, POSE_NOISE_DEG) @ walk_r
                walk_t = walk_t + rng.normal(0, POSE_NOISE_M, 3)
            pose[:3, :3] = walk_r @ pose[:3, :3]
            pose[:3, 3] += walk_t
        elif NOISE == "jitter":
            pose[:3, :3] = rotation_noise(rng, POSE_NOISE_DEG) @ pose[:3, :3]
            pose[:3, 3] += rng.normal(0, POSE_NOISE_M, 3)
        pose[:3, 3] *= AR_SCALE
        out[frame["frame_index"]] = pose
    return out


def truth_with_arrays(case):
    truth = json.loads((case / "truth" / "truth.json").read_text())
    for frame in truth["frames"]:
        arrays = np.load(case / "truth" / f"frame-{frame['frame_index']:03d}.npz", allow_pickle=False)
        frame["depth_z_m"], frame["instance_labels"] = arrays["depth_z_m"], arrays["instance_labels"]
    return truth


def score(report, case, truth_frames):
    evaluation = evaluate_reconstruction(report, truth_with_arrays(case))
    depth = evaluation["metrics"]["object_depth_absolute_error_m"]
    surface = np.array([r["err"] for r in point_errors(report, truth_frames)]) if report["points"] else np.array([])
    spans = [o["visible_feature_span"]["relative_error"] for o in evaluation["metrics"]["objects"] if o["visible_feature_span"]]
    return {"status": report["status"], "released": len(report["points"]),
            "withheld": len(report.get("withheld_points", [])),
            "off_surface_gt_50mm": float(np.mean(surface > .05)) if len(surface) else None,
            "worst_surface_mm": float(1000 * surface.max()) if len(surface) else None,
            "object_median_mm": None if depth["median"] is None else 1000 * depth["median"],
            "object_max_mm": None if depth["maximum"] is None else 1000 * depth["maximum"],
            "span_error_max": max(spans) if spans else None,
            "refinement": report.get("quality", {}).get("pose_refinement"),
            "scale_check": report.get("quality", {}).get("scale_check")}


def main(binary, out_dir, cases):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in map(Path, cases):
        name = f"{case.parent.name}/{case.name}"
        config = json.loads((case / "inputs" / "config.json").read_text())
        frames_meta = json.loads((case / "inputs" / "frames.json").read_text())
        truth = json.loads((case / "truth" / "truth.json").read_text())
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        poses = noisy_poses(truth["frames"], rng)
        request = {"schema_version": "photo-measure-reconstruct-request/1", "world_id": f"virtual:{name}",
                   **({"options": RUST_OPTIONS} if RUST_OPTIONS else {}),
                   **({"reference": REFERENCE} if REFERENCE else {}),
                   "frames": [{"frame_index": m["frame_index"], "timestamp_s": m["timestamp_s"],
                               "image": str((case / "inputs" / m["file"]).resolve()),
                               "intrinsics": config["intrinsics"],
                               "world_from_camera": poses[m["frame_index"]].tolist(),
                               "tracking_state": "normal"} for m in frames_meta]}
        target = out_dir / case.parent.name / case.name
        target.mkdir(parents=True, exist_ok=True)
        (target / "request.json").write_text(json.dumps(request))
        started = time.monotonic()
        rust = json.loads(subprocess.run([binary, "run", str(target / "request.json")], capture_output=True,
                                         check=True, text=True).stdout)
        rust_s = time.monotonic() - started
        frames = [{"image": Image.open(case / "inputs" / m["file"]).convert("RGB"), "frame_index": m["frame_index"],
                   "timestamp_s": m["timestamp_s"], "orientation_normalized": True, "intrinsics": config["intrinsics"],
                   "world_from_camera": poses[m["frame_index"]].tolist(), "pose_units": "m",
                   "world_id": f"virtual:{name}", "tracking_state": "normal"} for m in frames_meta]
        started = time.monotonic()
        python = None if SKIP_PYTHON else reconstruct_frames(frames, pose_source="native")
        python_s = time.monotonic() - started
        (target / "rust_report.json").write_text(json.dumps(rust))
        if python is not None:
            (target / "python_report.json").write_text(json.dumps(python, default=float))
        else:
            python = {"status": "skipped", "points": []}
        _, truth_frames = load_truth(case)
        if case.name in ("pure_rotation", "missing_reference"):
            rows.append((name, {"status": rust["status"], "refinement": rust.get("quality", {}).get("pose_refinement"),
                                "scale_check": rust.get("quality", {}).get("scale_check")},
                         {"status": python["status"]}, rust_s, python_s))
            continue
        rows.append((name, score(rust, case, truth_frames),
                     {"status": "skipped"} if SKIP_PYTHON else score(python, case, truth_frames), rust_s, python_s))
    fmt = lambda v, f: "-" if v is None else format(v, f)
    print(f"Native-pose path, AR stand-in = true pose + {NOISE} noise ({POSE_NOISE_M*1000:.0f} mm, {POSE_NOISE_DEG} deg),"
          f" AR scale {AR_SCALE}; rust options {RUST_OPTIONS}; reference {REFERENCE}\n")
    print(f"{'case':34s} {'impl':6s} {'status':13s} {'rel/wh':>9s} {'off>50mm':>8s} {'worst':>6s} {'obj med':>7s} {'obj max':>7s} {'span':>6s} {'secs':>5s}")
    for name, r, p, rs, ps in rows:
        for label, s, secs in (("rust", r, rs), ("python", p, ps)):
            print(f"{name:34s} {label:6s} {s['status']:13s} "
                  f"{(str(s.get('released','-')) + '/' + str(s.get('withheld','-'))):>9s} "
                  f"{fmt(s.get('off_surface_gt_50mm'), '.1%'):>8s} {fmt(s.get('worst_surface_mm'), '.0f'):>6s} "
                  f"{fmt(s.get('object_median_mm'), '.1f'):>7s} {fmt(s.get('object_max_mm'), '.0f'):>7s} "
                  f"{fmt(s.get('span_error_max'), '.1%'):>6s} {secs:5.1f}")
    json.dump([{"case": n, "rust": r, "python": p, "rust_s": rs, "python_s": ps} for n, r, p, rs, ps in rows],
              open(out_dir / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
