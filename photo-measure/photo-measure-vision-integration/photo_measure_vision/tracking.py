"""Bounded visual continuity tracking, not physical item identification.

No appearance training, identity guarantee or statistical confidence accumulation
is performed. Ambiguity, missed detections and long gaps retire prior identities.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .comparison import _finite_number, validate_observations


class TrackManager:
    def __init__(self, max_motion_px: float = 80, max_gap_s: float = 1.0, ambiguity_ratio: float = 0.8):
        self.max_motion_px = _finite_number(max_motion_px, "max_motion_px", positive=True)
        self.max_gap_s = _finite_number(max_gap_s, "max_gap_s", positive=True)
        self.ambiguity_ratio = _finite_number(ambiguity_ratio, "ambiguity_ratio", positive=True)
        if self.ambiguity_ratio >= 1:
            raise ValueError("ambiguity_ratio must be between zero and one")
        self._previous: list[dict] = []
        self._timestamp: float | None = None
        self._next_id = 1

    def _new_id(self) -> str:
        identity = f"track-{self._next_id:04d}"
        self._next_id += 1
        return identity

    @staticmethod
    def _point(obj: dict) -> np.ndarray:
        point = obj.get("centroid_px")
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Tracking requires centroid_px as two finite coordinates")
        return np.asarray([_finite_number(value, "centroid_px") for value in point], dtype=float)

    def update(self, objects: list[dict], timestamp_s: float) -> dict:
        validate_observations(objects)
        time = _finite_number(timestamp_s, "timestamp_s")
        if time < 0 or (self._timestamp is not None and time <= self._timestamp):
            raise ValueError("Frame timestamps must be nonnegative and strictly increasing")
        result = deepcopy(objects)
        for obj in result:
            self._point(obj)
        warnings = ["Track IDs indicate provisional visual continuity, not verified physical item identity; repeated frames are correlated observations."]
        eligible = [obj for obj in result if obj["quality"]["usable"]]
        previous = self._previous
        if self._timestamp is not None and time - self._timestamp > self.max_gap_s:
            previous = []
            warnings.append("Frame gap exceeded the continuity limit; previous track IDs were retired.")
        ambiguous_new: set[int] = set()
        ambiguous_old: set[int] = set()
        assignments: dict[int, int] = {}
        if previous and eligible:
            distances = np.full((len(previous), len(eligible)), np.inf)
            for i, old in enumerate(previous):
                for j, new in enumerate(eligible):
                    if old.get("family", "default") != new.get("family", "default"):
                        continue
                    old_area, new_area = old["metrics"]["area_px2"], new["metrics"]["area_px2"]
                    if min(old_area, new_area) / max(old_area, new_area) < 0.5:
                        continue
                    distance = float(np.linalg.norm(self._point(old) - self._point(new)))
                    if distance <= self.max_motion_px:
                        distances[i, j] = distance
            # Near-tied associations on either side are not forced through an assignment.
            for j in range(len(eligible)):
                finite = sorted((float(distances[i, j]), i) for i in range(len(previous)) if math.isfinite(distances[i, j]))
                if len(finite) >= 2 and (finite[1][0] == 0 or finite[0][0] / finite[1][0] >= self.ambiguity_ratio):
                    ambiguous_new.add(j)
                    ambiguous_old.update(i for _, i in finite)
            for i in range(len(previous)):
                finite = sorted((float(distances[i, j]), j) for j in range(len(eligible)) if math.isfinite(distances[i, j]))
                if len(finite) >= 2 and (finite[1][0] == 0 or finite[0][0] / finite[1][0] >= self.ambiguity_ratio):
                    ambiguous_old.add(i)
                    ambiguous_new.update(j for _, j in finite)
            safe = distances.copy()
            for i in ambiguous_old:
                safe[i, :] = np.inf
            for j in ambiguous_new:
                safe[:, j] = np.inf
            rows, columns = linear_sum_assignment(np.where(np.isfinite(safe), safe, 1e12))
            for i, j in zip(rows, columns):
                if math.isfinite(safe[i, j]):
                    assignments[int(j)] = int(i)
            if ambiguous_new or ambiguous_old:
                warnings.append("Ambiguous or crossing candidates were not linked; affected items received new provisional track IDs.")
        for j, obj in enumerate(eligible):
            if j in assignments:
                obj["track_id"] = previous[assignments[j]]["track_id"]
                obj["track_status"] = "matched"
            else:
                obj["track_id"] = self._new_id()
                obj["track_status"] = "ambiguous-reset" if j in ambiguous_new else "new"
        for obj in result:
            if not obj["quality"]["usable"]:
                obj["track_id"] = None
                obj["track_status"] = "untracked"
        matched_previous = set(assignments.values())
        if previous and len(matched_previous) < len(previous):
            warnings.append("Unmatched prior tracks were retired; occluded or missed items are not automatically reidentified.")
        self._previous = deepcopy(eligible)
        self._timestamp = time
        return {"objects": result, "warnings": warnings, "active_tracks": len(eligible)}
