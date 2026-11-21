"""Conservative peer comparison for controlled, comparable views.

Scores are distances between engineered features, never defect probabilities.
This module does not train a model and does not designate peers as good parts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from numbers import Real
from typing import Any

import numpy as np

ALGORITHM_VERSION = "0.1.0"
FEATURE_SCHEMA = "photo-measure-features/1"
MAX_OBJECTS = 128
DEFAULT_THRESHOLDS = {
    "width": 0.12,
    "height": 0.12,
    "area": 0.22,
    "aspect_ratio": 0.15,
    "fill_ratio": 0.12,
    "mean_rgb": 0.14,
    "grid_rms": 0.07,
    "grid_peak": 0.22,
    "hole_ratio": 0.08,
    "edge_energy": 0.10,
}


def _finite_number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{label} must be {'positive and ' if positive else ''}finite")
    return number


def resolve_thresholds(thresholds: dict | None = None) -> dict[str, float]:
    if thresholds is not None and not isinstance(thresholds, dict):
        raise ValueError("thresholds must be a dictionary")
    supplied = thresholds or {}
    unknown = set(supplied) - set(DEFAULT_THRESHOLDS)
    if unknown:
        raise ValueError(f"Unknown feature thresholds: {', '.join(sorted(unknown))}")
    result = dict(DEFAULT_THRESHOLDS)
    for key, value in supplied.items():
        result[key] = _finite_number(value, f"threshold {key}", positive=True)
    return result


def validate_observations(objects: list[dict]) -> list[dict]:
    """Reject malformed input; unusable but well-formed observations can abstain."""
    if not isinstance(objects, list) or len(objects) > MAX_OBJECTS:
        raise ValueError(f"objects must be a list containing at most {MAX_OBJECTS} observations")
    seen: set[str] = set()
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError("Every observation must be a dictionary")
        identity = obj.get("instance_id")
        if not isinstance(identity, str) or not identity.strip() or len(identity) > 256:
            raise ValueError("Every observation needs a nonempty instance_id of at most 256 characters")
        if identity in seen:
            raise ValueError(f"Duplicate instance_id: {identity}")
        seen.add(identity)
        family = obj.get("family", "default")
        if not isinstance(family, str) or not family.strip() or len(family) > 256:
            raise ValueError("family must be a nonempty string of at most 256 characters")
        quality = obj.get("quality")
        if not isinstance(quality, dict) or not isinstance(quality.get("usable"), bool):
            raise ValueError(f"{identity}: quality.usable must be explicit")
        if not isinstance(quality.get("reasons", []), list) or any(not isinstance(reason, str) for reason in quality.get("reasons", [])):
            raise ValueError(f"{identity}: quality.reasons must be a list of strings")
        metrics = obj.get("metrics")
        features = obj.get("features")
        if not isinstance(metrics, dict) or not isinstance(features, dict):
            raise ValueError(f"{identity}: metrics and features are required")
        for key in ("width_px", "height_px", "area_px2"):
            _finite_number(metrics.get(key), f"{identity}.{key}", positive=True)
        for key in ("width_m", "height_m", "area_m2"):
            if key in metrics:
                _finite_number(metrics[key], f"{identity}.{key}", positive=True)
        for key in ("aspect_ratio", "fill_ratio", "hole_ratio", "edge_energy"):
            value = _finite_number(features.get(key), f"{identity}.{key}")
            if value < 0 or (key in ("fill_ratio", "hole_ratio", "edge_energy") and value > 1.000001):
                raise ValueError(f"{identity}.{key} is outside its feature range")
        for key, count in (("mean_rgb", 3), ("gray_grid", 64)):
            values = features.get(key)
            if not isinstance(values, (list, tuple)) or len(values) != count:
                raise ValueError(f"{identity}.{key} must contain {count} values")
            for value in values:
                number = _finite_number(value, f"{identity}.{key}")
                if number < 0 or number > 1:
                    raise ValueError(f"{identity}.{key} values must be between 0 and 1")
    return objects


def has_metric_dimensions(obj: dict) -> bool:
    return all(key in obj["metrics"] for key in ("width_m", "height_m", "area_m2"))


def _relative(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def feature_distance(a: dict, b: dict, *, dimension_space: str = "pixel", thresholds: dict | None = None) -> dict:
    """Return the largest threshold-normalized difference and its components.

    Inputs are expected to have passed validate_observations. A score greater
    than one means at least one configured feature tolerance was exceeded.
    """
    limits = resolve_thresholds(thresholds)
    if dimension_space not in ("pixel", "metric"):
        raise ValueError("dimension_space must be pixel or metric")
    keys = ("width_m", "height_m", "area_m2") if dimension_space == "metric" else ("width_px", "height_px", "area_px2")
    if any(key not in obj["metrics"] for obj in (a, b) for key in keys):
        raise ValueError("Metric dimensions are missing for reference comparison")
    differences = {
        name: _relative(float(a["metrics"][key]), float(b["metrics"][key]))
        for name, key in zip(("width", "height", "area"), keys)
    }
    fa, fb = a["features"], b["features"]
    differences["aspect_ratio"] = _relative(float(fa["aspect_ratio"]), float(fb["aspect_ratio"]))
    for key in ("fill_ratio", "hole_ratio", "edge_energy"):
        differences[key] = abs(float(fa[key]) - float(fb[key]))
    rgb = np.asarray(fa["mean_rgb"], dtype=float) - np.asarray(fb["mean_rgb"], dtype=float)
    grid = np.asarray(fa["gray_grid"], dtype=float) - np.asarray(fb["gray_grid"], dtype=float)
    differences["mean_rgb"] = float(np.sqrt(np.mean(rgb * rgb)))
    differences["grid_rms"] = float(np.sqrt(np.mean(grid * grid)))
    differences["grid_peak"] = float(np.max(np.abs(grid)))
    normalized = {key: float(value / limits[key]) for key, value in differences.items()}
    return {
        "score": max(normalized.values()),
        "deviations": normalized,
        "exceeded_features": sorted(key for key, value in normalized.items() if value > 1.0),
        "dimension_space": dimension_space,
    }


def _consistent_candidate(distances: np.ndarray) -> list[int]:
    """Find a conservative pairwise-consistent cluster, without transitive chaining.

    Greedy candidates from every seed are bounded polynomial work. A missed
    majority makes the algorithm abstain; it never relaxes mutual consistency.
    """
    count = len(distances)
    best: list[int] = []
    for seed in range(count):
        candidates = [j for j in range(count) if j != seed and distances[seed, j] <= 1]
        # Prefer highly connected neighbors, then nearest to the seed.
        candidates.sort(key=lambda j: (-int(np.sum(distances[j] <= 1)), float(distances[seed, j]), j))
        cluster = [seed]
        for index in candidates:
            if all(distances[index, member] <= 1 for member in cluster):
                cluster.append(index)
        cluster.sort()
        if len(cluster) > len(best) or (len(cluster) == len(best) and cluster < best):
            best = cluster
    return best


def _summary(by_id: dict[str, dict], **extra: Any) -> dict:
    counts = Counter(value["status"] for value in by_id.values())
    return {"total": len(by_id), "status_counts": dict(sorted(counts.items())), "review_required": True, **extra}


def compare_objects(objects: list[dict], *, comparable_pose: bool = False, minimum_group: int = 3, thresholds: dict | None = None) -> dict:
    """Compare all eligible objects by family against a strict majority group."""
    validate_observations(objects)
    limits = resolve_thresholds(thresholds)
    if isinstance(minimum_group, bool) or not isinstance(minimum_group, int) or minimum_group < 3:
        raise ValueError("minimum_group must be an integer of at least three")
    if not isinstance(comparable_pose, bool):
        raise ValueError("comparable_pose must be a boolean")
    warnings = [
        "Peer consistency does not establish that an item is good; a whole group can share the same defect.",
        "Scores are unvalidated feature distances, not defect probabilities. Appearance requires consistent orientation, viewpoint and lighting.",
    ]
    by_id: dict[str, dict] = {}
    groups: dict[str, list[dict]] = defaultdict(list)
    for obj in objects:
        identity = obj["instance_id"]
        if not comparable_pose:
            by_id[identity] = {"status": "unassessed", "reasons": ["Comparable pose, lighting and physical/image scale were not asserted."], "review_required": True}
        elif not obj["quality"]["usable"]:
            by_id[identity] = {"status": "unassessed", "reasons": ["Observation did not pass image or mask quality gates.", *obj["quality"].get("reasons", [])], "review_required": True}
        else:
            groups[obj.get("family", "default")].append(obj)
    group_reports = []
    for family, members in sorted(groups.items()):
        members.sort(key=lambda obj: obj["instance_id"])
        count = len(members)
        dimension_space = "metric" if all(has_metric_dimensions(obj) for obj in members) else "pixel"
        distances = np.zeros((count, count), dtype=float)
        comparisons: dict[tuple[int, int], dict] = {}
        for i in range(count):
            for j in range(i + 1, count):
                comparison = feature_distance(members[i], members[j], dimension_space=dimension_space, thresholds=limits)
                comparisons[(i, j)] = comparison
                distances[i, j] = distances[j, i] = comparison["score"]
        cluster = _consistent_candidate(distances)
        dominant = len(cluster) >= minimum_group and len(cluster) > count / 2
        cluster_ids = [members[i]["instance_id"] for i in cluster] if dominant else []
        group_reports.append({"family": family, "eligible_count": count, "dimension_space": dimension_space, "dominant_count": len(cluster_ids), "dominant_ids": cluster_ids})
        for i, obj in enumerate(members):
            base = {"review_required": True, "family": family, "dimension_space": dimension_space}
            if not dominant:
                by_id[obj["instance_id"]] = {**base, "status": "ambiguous", "reasons": [f"No mutually consistent strict majority with at least {minimum_group} items; the group cannot identify a reliable peer baseline."]}
                continue
            if i in cluster:
                by_id[obj["instance_id"]] = {**base, "status": "peer-consistent", "reasons": ["Features are consistent with the dominant peer group; this is not a quality approval."], "peer_ids": [identity for identity in cluster_ids if identity != obj["instance_id"]]}
                continue
            nearest = min(cluster, key=lambda j: float(distances[i, j]))
            comparison = comparisons[(min(i, nearest), max(i, nearest))]
            if comparison["score"] <= 1:
                by_id[obj["instance_id"]] = {**base, "status": "ambiguous", "reasons": ["Item overlaps part of the peer group but is not mutually consistent with all members."], "distance_score": comparison["score"], "reference_peer_id": members[nearest]["instance_id"]}
            else:
                by_id[obj["instance_id"]] = {**base, "status": "different", "reasons": ["Item exceeds configured feature differences from every dominant-group item; inspect it before assigning a defect."], "distance_score": comparison["score"], "reference_peer_id": members[nearest]["instance_id"], "exceeded_features": comparison["exceeded_features"], "feature_deviations": comparison["deviations"]}
    return {"by_id": by_id, "summary": _summary(by_id, groups=group_reports), "warnings": warnings}
