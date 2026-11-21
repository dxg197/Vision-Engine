"""Associate visible 3D samples with several objects and compare explicit landmarks.

These functions never turn a partial point cloud into a complete object model.
The Vision provider supplies per-frame masks, while shared reconstructed tracks
provide conservative cross-view association. Frame-local detector IDs need not
match between frames. Ambiguous associations stay unassigned.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import math

import numpy as np

from .spatial_geometry import observed_extents, measure_segment


def _validated_masks(entries, size):
    if not isinstance(entries, list) or len(entries) > 60:
        raise ValueError("Spatial instance masks must be a list of at most 60 items")
    width, height = size
    occupied = np.zeros((height, width), dtype=bool)
    result, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each spatial instance must be an object")
        identity, family = entry.get("instance_id"), entry.get("family", "default")
        if not isinstance(identity, str) or not 1 <= len(identity) <= 128 or identity in seen:
            raise ValueError("Frame-local instance IDs must be unique nonempty strings")
        if not isinstance(family, str) or not 1 <= len(family) <= 128:
            raise ValueError("Each instance family must be a nonempty string")
        mask = np.asarray(entry.get("mask"))
        if mask.dtype != np.bool_ or mask.shape != (height, width) or not mask.any():
            raise ValueError("Spatial masks must be nonempty full-raster boolean arrays")
        if np.any(mask & occupied):
            raise ValueError("Spatial instance masks overlap; resolve ownership first")
        seen.add(identity)
        occupied |= mask
        result.append({"instance_id": identity, "family": family, "mask": mask})
    return result


def associate_instances(report, masks_by_frame, *, min_shared_tracks=3, min_points=6):
    """Group masks through mutually consistent shared 3D tracks.

    Input frame IDs are exact reconstruction frame IDs. Objects need at least
    two supporting frames. Ambiguous merges/splits, disagreeing families and
    points assigned to multiple objects are excluded, not guessed.
    """
    if type(min_shared_tracks) is not int or not 3 <= min_shared_tracks <= 50:
        raise ValueError("min_shared_tracks must be from 3 through 50")
    if type(min_points) is not int or not 3 <= min_points <= 100:
        raise ValueError("min_points must be from 3 through 100")
    if not isinstance(masks_by_frame, dict):
        raise ValueError("masks_by_frame must map exact frame IDs to instance masks")
    frames = {f["frame_id"]: f for f in report["frames"]}
    nodes, membership, point_nodes = {}, defaultdict(set), defaultdict(set)
    for frame_id, entries in masks_by_frame.items():
        if frame_id not in frames:
            raise ValueError("Instance masks refer to an absent reconstruction frame")
        frame = frames[frame_id]
        checked = _validated_masks(entries, (frame["width"], frame["height"]))
        for entry in checked:
            key = (frame_id, entry["instance_id"])
            nodes[key] = entry
    for point in report["points"]:
        pid = point["point_id"]
        for obs in point["observations"]:
            frame_id = obs["frame_id"]
            if frame_id not in masks_by_frame:
                continue
            u, v = obs["pixel"]
            x, y = int(math.floor(u + .5)), int(math.floor(v + .5))
            for key, entry in nodes.items():
                if key[0] != frame_id:
                    continue
                mask = entry["mask"]
                if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]:
                    membership[key].add(pid)
                    point_nodes[pid].add(key)
    parent = {key: key for key in nodes}
    component_frames = {key: {key[0]} for key in nodes}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    # A link must be the unique strongest overlap in both directions between
    # the particular pair of frames. Equal candidates remain ambiguous.
    links, ambiguous_links = [], 0
    frame_ids = sorted(masks_by_frame)
    for i, a_frame in enumerate(frame_ids):
        left = [key for key in nodes if key[0] == a_frame]
        for b_frame in frame_ids[i + 1:]:
            right = [key for key in nodes if key[0] == b_frame]
            scores = {(a, b): len(membership[a] & membership[b])
                      for a in left for b in right
                      if nodes[a]["family"] == nodes[b]["family"]}
            for (a, b), count in scores.items():
                if count < min_shared_tracks:
                    continue
                best_a = max((value for (x, _), value in scores.items() if x == a), default=0)
                best_b = max((value for (_, y), value in scores.items() if y == b), default=0)
                if count != best_a or count != best_b:
                    continue
                tied_a = sum(value == count for (x, _), value in scores.items() if x == a)
                tied_b = sum(value == count for (_, y), value in scores.items() if y == b)
                if tied_a > 1 or tied_b > 1:
                    ambiguous_links += 1
                    continue
                links.append((count, a, b))
    for _, a, b in sorted(links, reverse=True):
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        if component_frames[ra] & component_frames[rb]:
            ambiguous_links += 1
            continue
        parent[rb] = ra
        component_frames[ra] |= component_frames[rb]
    grouped_nodes = defaultdict(list)
    for key in nodes:
        grouped_nodes[root(key)].append(key)
    grouped_points = defaultdict(list)
    for point in report["points"]:
        keys = point_nodes.get(point["point_id"], set())
        groups = {root(key) for key in keys}
        # One view alone does not establish physical instance ownership.
        if len(groups) == 1 and len({key[0] for key in keys}) >= 2:
            grouped_points[next(iter(groups))].append(point)
    objects = []
    for group, keys in sorted(grouped_nodes.items()):
        points = grouped_points[group]
        if len(points) < min_points or len({key[0] for key in keys}) < 2:
            continue
        xyz = np.asarray([p["point_world_m"] for p in points], dtype=float)
        metrics = observed_extents(xyz)
        center = np.asarray(metrics["centroid_world_m"])
        ranges = []
        for frame_id in sorted({key[0] for key in keys}):
            matrix = frames[frame_id].get("world_from_camera")
            if matrix is None:
                continue
            matrix = np.asarray(matrix, dtype=float)
            cam_point = matrix[:3, :3].T @ (center - matrix[:3, 3])
            ranges.append({"frame_id": frame_id,
                           "range_to_observed_centroid_m": float(np.linalg.norm(cam_point)),
                           "optical_depth_to_observed_centroid_m": float(cam_point[2])})
        objects.append({
            "object_id": f"spatial-item-{len(objects)+1:03d}",
            "family": nodes[keys[0]]["family"],
            "association": "shared-reconstructed-tracks",
            "association_verified": False,
            "views": [{"frame_id": key[0], "instance_id": key[1]} for key in sorted(keys)],
            "point_ids": [p["point_id"] for p in points],
            "metrics": metrics,
            "ranges": ranges,
            "assessment": {"status": "visible-geometry-estimate", "review_required": True},
        })
    return {"objects": objects, "quality": {"ambiguous_links": ambiguous_links,
              "associated_objects": len(objects), "input_regions": len(nodes)},
            "warnings": ["Object associations are provisional and require review.",
                         "Extents describe reconstructed visible samples; hidden surfaces and full dimensions are unknown."]}


def measure_landmarks(report, recipes):
    """Measure named distances between actual reconstructed point IDs.

    Explicit min/max limits describe the named landmark distance only. They
    never authorize an overall product pass/fail or infer unseen endpoints.
    """
    if report.get("status") != "reconstructed" or report.get("quality", {}).get("measurement_eligible") is not True:
        raise ValueError("Landmark measurements require an eligible reconstruction")
    if not isinstance(recipes, list) or len(recipes) > 100:
        raise ValueError("Landmark recipes must be a list of at most 100 measurements")
    points = {p["point_id"]: p for p in report["points"]}
    result, seen = [], set()
    for recipe in recipes:
        if not isinstance(recipe, dict):
            raise ValueError("Each landmark recipe must be an object")
        name, a, b = recipe.get("name"), recipe.get("a"), recipe.get("b")
        if not isinstance(name, str) or not 1 <= len(name) <= 128 or name in seen:
            raise ValueError("Landmark measurement names must be unique nonempty strings")
        seen.add(name)
        if a == b or a not in points or b not in points:
            raise ValueError("Choose two distinct reconstructed points from this report")
        value = measure_segment(points[a]["point_world_m"], points[b]["point_world_m"])
        limits = recipe.get("limits_m")
        status = "estimated"
        if limits is not None:
            if not isinstance(limits, dict) or set(limits) != {"min", "max"}:
                raise ValueError("limits_m requires min and max")
            if any(isinstance(limits[k], bool) or not isinstance(limits[k], (int, float)) or
                   not math.isfinite(limits[k]) for k in limits):
                raise ValueError("Landmark limits must be finite real metre values")
            if not 0 <= limits["min"] <= limits["max"]:
                raise ValueError("Landmark limits must satisfy 0 <= min <= max")
            status = "within-requested-range-estimate" if limits["min"] <= value <= limits["max"] else "outside-requested-range-estimate"
        result.append({"name": name, "point_ids": [a, b], "distance_m": value,
                       "limits_m": deepcopy(limits), "status": status,
                       "review_required": True, "uncertainty_m": None,
                       "uncertainty_note": "Physical uncertainty is not calibrated; reprojection error is not a millimetre accuracy guarantee."})
    return result


def compare_visible_geometry(objects, *, comparable_coverage=False, relative_tolerance=0.12):
    """Flag observed-extent differences within a strict majority of >=3 peers.

    This optional diagnostic requires an explicit assertion of comparable
    object orientation and visible surface coverage. An entire batch can share
    a defect. It is not a substitute for a validated product inspection recipe.
    """
    if type(comparable_coverage) is not bool:
        raise ValueError("comparable_coverage must be boolean")
    if isinstance(relative_tolerance, bool) or not isinstance(relative_tolerance, (int, float)) or not .01 <= relative_tolerance <= .5:
        raise ValueError("relative_tolerance must be between .01 and .5")
    result = deepcopy(objects)
    families = defaultdict(list)
    for item in result:
        item["assessment"] = {"status": "unassessed", "review_required": True,
                              "reason": "Comparable orientation and visible coverage are required."}
        families[item["family"]].append(item)
    if not comparable_coverage:
        return result
    for family_items in families.values():
        if len(family_items) < 3:
            continue
        vectors = np.array([o["metrics"]["observed_extent_m"] for o in family_items])
        # Ignore nearly planar thickness directions: sparse sampling cannot
        # distinguish material thickness from triangulation noise.
        active = np.median(vectors, axis=0) > .05 * np.max(np.median(vectors, axis=0))
        if not active.any():
            continue
        vectors = vectors[:, active]
        neighbors = []
        for vector in vectors:
            difference = np.max(np.abs(vectors - vector) / np.maximum(np.maximum(vectors, vector), 1e-9), axis=1)
            neighbors.append(set(np.flatnonzero(difference <= relative_tolerance).tolist()))
        candidates = {tuple(sorted(s)) for s in neighbors if len(s) >= 3 and len(s) > len(family_items)/2
                      and all(s <= neighbors[i] for i in s)}
        if len(candidates) != 1:
            for item in family_items:
                item["assessment"]["reason"] = "No unique consistent majority of at least three comparable items."
            continue
        majority = set(next(iter(candidates)))
        for i, item in enumerate(family_items):
            item["assessment"] = {"status": "observed-geometry-consistent" if i in majority else "observed-geometry-difference",
                                  "review_required": True,
                                  "reason": "Compared reconstructed visible extents in the same world axes.",
                                  "relative_tolerance": relative_tolerance,
                                  "defect_decision": None}
    return result
