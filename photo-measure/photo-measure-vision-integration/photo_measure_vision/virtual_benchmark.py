"""Truth-separated virtual-world evaluation of the RGB marker scan pipeline.

The estimator receives rendered RGB rasters, matched intrinsics, and a verified
marker specification. Simulator poses, depths, and labels enter only this
module's *evaluation* path after estimation. We never align, rescale, or fit a
reconstruction to ground truth. These development targets were fixed before
the first suite run; they are not customer tolerances or phone certification.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image


DEFAULT_SCENARIOS = ("baseline", "size_outlier", "blur_noise", "low_texture",
                     "pure_rotation", "missing_reference")
TARGETS_VERSION = "frozen-before-first-run/1"
DEVELOPMENT_TARGETS = {
    "minimum_sparse_points": 50,
    "minimum_registered_fraction": 0.75,
    "maximum_baseline_relative_error": 0.10,
    "maximum_camera_center_rmse_m": 0.075,
    "maximum_median_object_depth_error_m": 0.025,
    "minimum_object_points_for_depth_evaluation": 10,
}
_FRAME_FIELDS = {"image", "frame_index", "timestamp_s", "orientation_normalized", "intrinsics"}
_FRAME_RECORD_FIELDS = {"file", "frame_index", "timestamp_s", "orientation_normalized"}


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _safe_child(directory, filename):
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise ValueError("Dataset entries must name a file directly inside their own directory")
    path = Path(directory) / filename
    if path.is_symlink() or path.resolve().parent != Path(directory).resolve():
        raise ValueError("Dataset entries cannot escape their own directory")
    return path


def inference_frames_only(frames):
    """Copy an explicit inference allowlist; reject simulator truth in inputs."""
    result = []
    for frame in frames:
        if not isinstance(frame, dict) or set(frame) - _FRAME_FIELDS:
            raise ValueError("RGB inference frame contains unexpected fields or simulator truth")
        if not {"image", "frame_index", "timestamp_s", "orientation_normalized"}.issubset(frame):
            raise ValueError("RGB inference frame is missing capture fields")
        if frame["orientation_normalized"] is not True:
            raise ValueError("RGB inference frames must be orientation-normalized")
        image = frame["image"]
        if isinstance(image, Image.Image):
            image = image.convert("RGB").copy()
        else:
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("RGB inference expects RGB uint8 images")
            image = Image.fromarray(image.copy(), "RGB")
        copied = {k: deepcopy(v) for k, v in frame.items() if k != "image"}
        copied["image"] = image
        result.append(copied)
    return result


def load_inference_inputs(input_directory):
    """Read inputs/ only. No truth path is accepted or opened by this function."""
    directory = Path(input_directory)
    config = json.loads((directory / "config.json").read_text())
    if set(config) != {"intrinsics", "reference", "static_scene", "synthetic"}:
        raise ValueError("Inference configuration must contain only calibration, reference, and capture assertions")
    if config["static_scene"] is not True or config["synthetic"] is not True:
        raise ValueError("Virtual benchmark requires explicit static-scene and synthetic assertions")
    records = json.loads((directory / "frames.json").read_text())
    if not isinstance(records, list) or not 2 <= len(records) <= 30:
        raise ValueError("Virtual inference requires 2 to 30 frame records")
    frames = []
    for record in records:
        if not isinstance(record, dict) or set(record) != _FRAME_RECORD_FIELDS:
            raise ValueError("Inference manifest contains unexpected fields or simulator truth")
        image_path = _safe_child(directory, record["file"])
        with Image.open(image_path) as image:
            frame = {key: value for key, value in record.items() if key != "file"}
            frame["image"] = image.convert("RGB").copy()
        frames.append(frame)
    return inference_frames_only(frames), config


def run_rgb_inference(frames, config):
    """Run the actual public pipeline, with no oracle masks, depth, or poses."""
    from .spatial import analyze_spatial_frames
    if set(config) != {"intrinsics", "reference", "static_scene", "synthetic"}:
        raise ValueError("Only RGB calibration and reference configuration is allowed")
    if config["static_scene"] is not True or config["synthetic"] is not True:
        raise ValueError("Virtual benchmark requires static synthetic captures")
    clean_frames = inference_frames_only(frames)
    return analyze_spatial_frames(clean_frames, intrinsics=deepcopy(config["intrinsics"]),
        reference=deepcopy(config["reference"]), pose_source="reference", static_scene=True,
        synthetic=True, dense=False, foreground_baseline=False)


def input_digest(frames, config):
    digest = hashlib.sha256(_json_bytes(config))
    for frame in inference_frames_only(frames):
        metadata = {key: value for key, value in frame.items() if key != "image"}
        metadata["image_size"] = list(frame["image"].size)
        digest.update(_json_bytes(metadata))
        digest.update(frame["image"].tobytes())
    return digest.hexdigest()


def load_evaluation_truth(truth_directory):
    """Evaluator-only truth loader. Call after the estimator has returned."""
    directory = Path(truth_directory)
    truth = json.loads((directory / "truth.json").read_text())
    if truth.get("schema") != "diamond-virtual-scene-truth/1":
        raise ValueError("Unsupported virtual truth schema")
    for frame in truth["frames"]:
        path = _safe_child(directory, frame["arrays_file"])
        with np.load(path, allow_pickle=False) as arrays:
            if set(arrays.files) != {"depth_z_m", "instance_labels"}:
                raise ValueError("Truth raster archive has unexpected arrays")
            frame["depth_z_m"] = arrays["depth_z_m"].copy()
            frame["instance_labels"] = arrays["instance_labels"].copy()
    return truth


def truth_digest(truth):
    metadata = deepcopy({key: value for key, value in truth.items() if key != "frames"})
    metadata["frames"] = []
    for frame in truth["frames"]:
        entry = {key: value for key, value in frame.items()
                 if key not in {"depth_z_m", "instance_labels"}}
        for key in ("depth_z_m", "instance_labels"):
            array = np.ascontiguousarray(frame[key])
            entry[key] = {"dtype": str(array.dtype), "shape": list(array.shape),
                          "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
        metadata["frames"].append(entry)
    return hashlib.sha256(_json_bytes(metadata)).hexdigest()


def _statistics(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "median": None, "p90": None, "rmse": None, "maximum": None}
    return {"count": int(len(values)), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "rmse": float(np.sqrt(np.mean(values ** 2))), "maximum": float(np.max(values))}


def _maximum_baseline(centers):
    if len(centers) < 2:
        return None
    centers = np.asarray(centers, float)
    return float(np.max(np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)))


def _truth_surface_at_pixel(frame, intrinsic, pixel):
    """Bilinear axial depth, excluding background and object boundary mixtures."""
    depth = np.asarray(frame["depth_z_m"])
    labels = np.asarray(frame["instance_labels"])
    if depth.shape != labels.shape or depth.shape != (intrinsic["height"], intrinsic["width"]):
        raise ValueError("Truth rasters must match the exact inference raster")
    x, y = map(float, pixel)
    if not np.isfinite([x, y]).all() or x < 0 or y < 0 or x >= depth.shape[1] - 1 or y >= depth.shape[0] - 1:
        return None
    ix, iy = int(np.floor(x)), int(np.floor(y))
    patch = depth[iy:iy+2, ix:ix+2].astype(float)
    label_patch = labels[iy:iy+2, ix:ix+2]
    label = int(label_patch[0, 0])
    # Treat environmental surfaces separately; marker/environment cannot make
    # the object-depth target pass by themselves. Reject occlusion edges.
    if label <= 0 or not np.all(label_patch == label) or not np.isfinite(patch).all() or np.any(patch <= 0):
        return None
    if np.ptp(patch) > 0.03:
        return None
    dx, dy = x - ix, y - iy
    weights = np.array([[(1-dx)*(1-dy), dx*(1-dy)], [(1-dx)*dy, dx*dy]])
    z = float(np.sum(patch * weights))
    ray = np.array([(x-intrinsic["cx"])/intrinsic["fx"],
                    (y-intrinsic["cy"])/intrinsic["fy"], 1.0])
    if any(intrinsic.get("distortion", [])):
        raise ValueError("Virtual evaluator requires the renderer's undistorted pinhole calibration")
    pose = np.asarray(frame["world_from_camera"], float)
    return {"label": label, "depth_z_m": z,
            "point_world_m": pose[:3, :3] @ (ray * z) + pose[:3, 3]}


def _withheld_depth_errors(report, truth_frames, predicted_frames):
    """Score withheld points exactly like released ones, for transparency only."""
    errors = []
    for point in report.get("withheld_points", []):
        predicted_point = np.asarray(point["point_world_m"], float)
        values = []
        for observation in point.get("observations", []):
            frame_id = observation["frame_id"]
            surface = _truth_surface_at_pixel(truth_frames[frame_id],
                                              predicted_frames[frame_id]["intrinsics"], observation["pixel"])
            if surface is None:
                continue
            pose = np.asarray(truth_frames[frame_id]["world_from_camera"], float)
            values.append(abs(float((pose[:3, :3].T @ (predicted_point - pose[:3, 3]))[2]) - surface["depth_z_m"]))
        if values:
            errors.append(float(np.median(values)))
    return errors


def evaluate_reconstruction(report, truth):
    """Measure absolute metric error in the marker world, without truth fitting."""
    from .spatial_geometry import validate_pose
    if truth.get("schema") != "diamond-virtual-scene-truth/1":
        raise ValueError("Unsupported virtual truth schema")
    truth_frames = {frame["frame_index"]: frame for frame in truth["frames"]}
    if len(truth_frames) != len(truth["frames"]):
        raise ValueError("Duplicate truth frame IDs")
    for frame in truth_frames.values():
        validate_pose(frame["world_from_camera"])
    predicted_frames = {frame["frame_id"]: frame for frame in report["frames"]}
    if len(predicted_frames) != len(report["frames"]) or set(predicted_frames) != set(truth_frames):
        raise ValueError("Report frame IDs must match the rendered capture exactly")
    camera_errors, rotation_errors, predicted_centers, true_centers = [], [], [], []
    for frame_id, predicted in predicted_frames.items():
        if predicted.get("world_from_camera") is None:
            continue
        actual = validate_pose(truth_frames[frame_id]["world_from_camera"])
        estimated = validate_pose(predicted["world_from_camera"])
        camera_errors.append(np.linalg.norm(estimated[:3, 3] - actual[:3, 3]))
        rotation_errors.append(np.degrees(np.arccos(np.clip((np.trace(estimated[:3, :3].T @ actual[:3, :3])-1)/2, -1, 1))))
        predicted_centers.append(estimated[:3, 3])
        true_centers.append(actual[:3, 3])
    baseline_estimated = _maximum_baseline(predicted_centers)
    baseline_true = _maximum_baseline(true_centers)
    baseline_error = (abs(baseline_estimated-baseline_true)
                      if baseline_estimated is not None and baseline_true is not None else None)
    baseline_relative = baseline_error / baseline_true if baseline_error is not None and baseline_true > 1e-8 else None
    point_depth_errors, point_world_errors = [], []
    supported = {}
    evaluated_observations = 0
    for point in report.get("points", []):
        predicted_point = np.asarray(point["point_world_m"], float)
        if predicted_point.shape != (3,) or not np.isfinite(predicted_point).all():
            raise ValueError("Reconstructed point must be a finite xyz coordinate")
        observation_errors, observation_world_errors, surfaces = [], [], []
        for observation in point.get("observations", []):
            frame_id = observation["frame_id"]
            if frame_id not in truth_frames:
                raise ValueError("Point refers to an unknown observation frame")
            intrinsic = predicted_frames[frame_id]["intrinsics"]
            surface = _truth_surface_at_pixel(truth_frames[frame_id], intrinsic, observation["pixel"])
            if surface is None:
                continue
            actual_pose = np.asarray(truth_frames[frame_id]["world_from_camera"], float)
            predicted_camera_point = actual_pose[:3, :3].T @ (predicted_point-actual_pose[:3, 3])
            observation_errors.append(abs(float(predicted_camera_point[2])-surface["depth_z_m"]))
            observation_world_errors.append(float(np.linalg.norm(predicted_point-surface["point_world_m"])))
            surfaces.append(surface)
            evaluated_observations += 1
        if surfaces:
            # Give every reconstructed point equal weight, rather than letting
            # longer tracks dominate the reported depth distribution.
            point_depth_errors.append(float(np.median(observation_errors)))
            point_world_errors.append(float(np.median(observation_world_errors)))
        if len(surfaces) >= 2 and len({s["label"] for s in surfaces}) == 1:
            label = surfaces[0]["label"]
            supported.setdefault(label, []).append({"point_id": point["point_id"],
                "estimated": predicted_point,
                "actual": np.median([s["point_world_m"] for s in surfaces], axis=0)})
    object_rows = []
    for obj in truth.get("objects", []):
        points = supported.get(obj["label_id"], [])
        row = {"instance_id": obj["instance_id"], "label_id": obj["label_id"],
               "true_dimensions_m": obj["dimensions_m"], "supported_points": len(points),
               "visible_feature_span": None, "complete_dimensions_measured": False}
        if len(points) >= 2:
            actual = np.asarray([p["actual"] for p in points])
            # Select one reproducible long *observed-feature* span. It does not
            # assert that a sparse feature lies on a complete object endpoint.
            distances = np.linalg.norm(actual[:, None, :] - actual[None, :, :], axis=2)
            i, j = np.unravel_index(np.argmax(distances), distances.shape)
            truth_span = float(distances[i, j])
            estimated_span = float(np.linalg.norm(points[i]["estimated"]-points[j]["estimated"]))
            row["visible_feature_span"] = {"point_ids": [points[i]["point_id"], points[j]["point_id"]],
                "true_m": truth_span, "estimated_m": estimated_span,
                "absolute_error_m": abs(estimated_span-truth_span),
                "relative_error": abs(estimated_span-truth_span)/truth_span if truth_span > 1e-8 else None,
                "selection": "farthest_supported_true_observed_features_evaluator_only"}
        object_rows.append(row)
    eligible = report.get("status") == "reconstructed" and report.get("quality", {}).get("measurement_eligible") is True
    metrics = {"registered_frames": len(predicted_centers), "input_frames": len(truth_frames),
        "registered_fraction": len(predicted_centers)/len(truth_frames),
        "sparse_points": len(report.get("points", [])),
        "camera_center_error_m": _statistics(camera_errors),
        "camera_rotation_error_deg": _statistics(rotation_errors),
        "baseline_estimated_m": baseline_estimated, "baseline_true_registered_m": baseline_true,
        "baseline_absolute_error_m": baseline_error, "baseline_relative_error": baseline_relative,
        "true_full_capture_baseline_m": truth.get("expected_camera_baseline_m"),
        "object_depth_absolute_error_m": _statistics(point_depth_errors),
        "object_world_position_error_m": _statistics(point_world_errors),
        "withheld_points": len(report.get("withheld_points", [])),
        "withheld_object_depth_absolute_error_m": _statistics(
            _withheld_depth_errors(report, truth_frames, predicted_frames)),
        "evaluated_object_observations": evaluated_observations,
        "objects_with_at_least_six_supported_points": sum(row["supported_points"] >= 6 for row in object_rows),
        "object_count_in_truth": len(object_rows), "objects": object_rows,
        "processing_seconds": report.get("processing_seconds")}
    scenario = truth["scenario"]
    checks = []

    def check(name, passed, actual, target):
        checks.append({"name": name, "passed": bool(passed), "actual": actual, "target": target})

    targets = deepcopy(DEVELOPMENT_TARGETS)
    if scenario in {"baseline", "size_outlier"}:
        expectation = "metric_reconstruction_targets"
        check("measurement_eligible", eligible, eligible, True)
        check("minimum_sparse_points", metrics["sparse_points"] >= targets["minimum_sparse_points"],
              metrics["sparse_points"], targets["minimum_sparse_points"])
        check("registered_fraction", metrics["registered_fraction"] >= targets["minimum_registered_fraction"],
              metrics["registered_fraction"], targets["minimum_registered_fraction"])
        check("baseline_relative_error", baseline_relative is not None and baseline_relative <= targets["maximum_baseline_relative_error"],
              baseline_relative, targets["maximum_baseline_relative_error"])
        camera_rmse = metrics["camera_center_error_m"]["rmse"]
        check("camera_center_rmse_m", camera_rmse is not None and camera_rmse <= targets["maximum_camera_center_rmse_m"],
              camera_rmse, targets["maximum_camera_center_rmse_m"])
        depth = metrics["object_depth_absolute_error_m"]
        check("object_depth_support", depth["count"] >= targets["minimum_object_points_for_depth_evaluation"],
              depth["count"], targets["minimum_object_points_for_depth_evaluation"])
        check("median_object_depth_error_m", depth["median"] is not None and depth["median"] <= targets["maximum_median_object_depth_error_m"],
              depth["median"], targets["maximum_median_object_depth_error_m"])
    elif scenario in {"pure_rotation", "missing_reference"}:
        expectation = "retake_required"
        check("retake_and_measurements_withheld", report.get("status") == "retake" and not eligible,
              {"status": report.get("status"), "measurement_eligible": eligible},
              {"status": "retake", "measurement_eligible": False})
    else:
        expectation = "exploratory_degradation_no_pass_threshold"
    decision = ("pass" if all(item["passed"] for item in checks) else "fail") if checks else "observed"
    return {"schema": "diamond-virtual-evaluation/1", "scenario": scenario,
        "validation_scope": "controlled_synthetic_renderer_only", "status": report.get("status"),
        "measurement_eligible": eligible, "expectation": expectation, "decision": decision,
        "targets_version": TARGETS_VERSION, "development_targets": targets, "checks": checks,
        "failed_checks": [item["name"] for item in checks if not item["passed"]], "metrics": metrics,
        "pipeline_failure_reasons": report.get("quality", {}).get("failure_reasons", []),
        "truth_sha256": truth_digest(truth),
        "evaluation_method": {"world_frame": "known_reference_marker",
            "truth_alignment": "none", "truth_scale_fitting": False,
            "surface_sampling": "bilinear_axial_depth_at_actual_feature_observations_boundary_mixtures_excluded",
            "depth_aggregation": "median_per_point_then_distribution_over_points",
            "pose_depth_and_labels_supplied_to_estimator": False,
            "instance_or_defect_model_evaluated": False,
            "full_object_dimensions_claimed": False},
        "limitations": ["These targets are development checks, not product tolerances or release certification.",
            "Renderer lighting and materials are simplified; phone accuracy is untested.",
            "Oracle object labels are used only to score reconstructed observations.",
            "Size-outlier is a geometry scenario; no automatic defect detector is evaluated.",
            "Feature spans are partial observed geometry, not complete object dimensions."]}


def run_case(output_directory, scenario, *, frame_count=8, width=640, height=426, seed=20261120,
             camera_path="line"):
    """Generate, estimate from inputs, then open separate truth for evaluation."""
    from .virtual_scene import write_virtual_scene
    output = Path(output_directory)
    write_virtual_scene(output, scenario=scenario, frame_count=frame_count,
                        width=width, height=height, seed=seed, camera_path=camera_path)
    frames, config = load_inference_inputs(output / "inputs")
    digest = input_digest(frames, config)
    started = time.monotonic()
    report = run_rgb_inference(frames, config)
    inference_seconds = time.monotonic()-started
    _write_json(output / "reconstruction.json", report)
    # The truth loader is intentionally after the completed inference call.
    truth = load_evaluation_truth(output / "truth")
    evaluation = evaluate_reconstruction(report, truth)
    evaluation["input_sha256"] = digest
    evaluation["inference_wall_seconds"] = round(inference_seconds, 3)
    evaluation["model"] = report.get("model")
    evaluation["generator_seed"] = seed
    _write_json(output / "evaluation.json", evaluation)
    return evaluation


def write_suite_summary(output_directory, cases, *, total_seconds=None):
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    targeted = [case for case in cases if case["decision"] in {"pass", "fail"}]
    summary = {"schema": "diamond-virtual-benchmark/1", "targets_version": TARGETS_VERSION,
        "development_targets": deepcopy(DEVELOPMENT_TARGETS),
        "cases": cases, "total_seconds": total_seconds,
        "counts": {name: sum(case["decision"] == name for case in cases) for name in ("pass", "fail", "observed")},
        "targeted_case_count": len(targeted),
        "all_targeted_cases_passed": all(case["decision"] == "pass" for case in targeted) if targeted else None,
        "is_full_default_suite": {case["scenario"] for case in cases} == set(DEFAULT_SCENARIOS),
        "claim": "Controlled virtual-scene functional evaluation only; no physical phone accuracy or defect-certification claim."}
    _write_json(output / "benchmark.json", summary)
    columns = ["scenario", "decision", "status", "measurement_eligible", "registered_frames", "sparse_points",
               "baseline_relative_error", "camera_center_rmse_m", "median_object_depth_error_m",
               "p90_object_depth_error_m", "maximum_object_depth_error_m",
               "object_points_scored", "processing_seconds", "failed_checks"]
    with (output / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            metrics = case["metrics"]
            writer.writerow({"scenario": case["scenario"], "decision": case["decision"], "status": case["status"],
                "measurement_eligible": case["measurement_eligible"], "registered_frames": metrics["registered_frames"],
                "sparse_points": metrics["sparse_points"], "baseline_relative_error": metrics["baseline_relative_error"],
                "camera_center_rmse_m": metrics["camera_center_error_m"]["rmse"],
                "median_object_depth_error_m": metrics["object_depth_absolute_error_m"]["median"],
                "p90_object_depth_error_m": metrics["object_depth_absolute_error_m"]["p90"],
                "maximum_object_depth_error_m": metrics["object_depth_absolute_error_m"]["maximum"],
                "object_points_scored": metrics["object_depth_absolute_error_m"]["count"],
                "processing_seconds": metrics["processing_seconds"], "failed_checks": ";".join(case["failed_checks"])})
    lines = ["# Virtual-world benchmark", "", summary["claim"], "",
        "The estimator saw only RGB, exact camera intrinsics, and a known marker specification. "
        "Ground-truth camera poses, depth maps, and object labels were loaded by the evaluator after reconstruction. "
        "No rigid alignment or scale fitting to truth was performed.", "",
        "Development targets were frozen before the first run. They are engineering targets, not customer tolerances.", "",
        "| Scene | Outcome | Registered views | Points | Baseline error | Median object depth error |",
        "|---|---|---:|---:|---:|---:|"]
    for case in cases:
        metrics = case["metrics"]
        baseline = metrics["baseline_relative_error"]
        depth = metrics["object_depth_absolute_error_m"]["median"]
        baseline_text = f"{100*baseline:.2f}%" if baseline is not None else "—"
        depth_text = f"{1000*depth:.2f} mm" if depth is not None else "—"
        lines.append(f"| {case['scenario']} | {case['decision']} / {case['status']} | {metrics['registered_frames']} / {metrics['input_frames']} | {metrics['sparse_points']} | {baseline_text} | {depth_text} |")
    lines += ["", "## Interpretation", "",
        "A passed retake case means the pipeline correctly withheld measurements. Exploratory degradation cases "
        "have no pass/fail threshold. Size-outlier tests geometric recovery; this suite does not evaluate an automatic defect model.", "",
        "Depth errors apply only to reconstructed points with valid visible object-surface truth. They exclude "
        "environment/reference-only points and boundary mixtures, and do not establish accuracy on unobserved surfaces. "
        "Feature-span results are partial visible measurements, not complete object dimensions.", "",
        "## Error tails and measurement eligibility", "",
        "A median-based development target can pass while individual accepted points remain wrong. "
        "The following tail errors must be considered before releasing measurements or inspection decisions:", ""]
    for case in cases:
        depth = case["metrics"]["object_depth_absolute_error_m"]
        if depth["count"]:
            lines.append(f"- {case['scenario']}: measurement eligible={case['measurement_eligible']}; "
                         f"depth error median {1000*depth['median']:.2f} mm, "
                         f"90th percentile {1000*depth['p90']:.2f} mm, "
                         f"maximum {1000*depth['maximum']:.2f} mm across {depth['count']} scored points.")
    lines += ["", "Robust point-level uncertainty, outlier rejection, and capture quality gating remain "
              "development work. A reconstructed status is not evidence of an accuracy bound.", "",
              "## Failed development checks", ""]
    failures = [case for case in cases if case["decision"] == "fail"]
    lines.extend([f"- {case['scenario']}: {', '.join(case['failed_checks'])}." for case in failures] or ["None in this run."])
    lines += ["", "## Reproduction", "", "From the source project with requirements-spatial.txt installed:", "",
              "```bash", "python scripts/run_virtual_benchmark.py --output local-output/virtual-world", "```", "",
              "See benchmark.json for exact targets, runtime/model identity, input/truth hashes, "
              "per-object observed-feature spans, and individual checks.", ""]
    (output / "BENCHMARK.md").write_text("\n".join(lines), encoding="utf-8")
    return summary

