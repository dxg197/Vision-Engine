"""One-call operations that return a validated gg-spatial-result/1 dict.

  register_clouds(source, target, ...)    -> result                   operation "register_clouds"
  compare_reference(source, target, ...)  -> (result, distances_m)    operation "compare_reference"
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .geometry import validate_transform
from .ingest import Cloud
from .registration import Outcome, RegistrationParams, distance_stats, register, unsigned_distances
from .result import ResultError, build_result, validate_result
from .signing import GENESIS, sign_result


def _finish(res: dict, sign_key) -> dict:
    if sign_key is not None:
        res = sign_result(res, sign_key)
    errs = validate_result(res)
    if errs:
        raise ResultError("invalid result after signing (bug): " + "; ".join(errs))
    return res


def register_clouds(source: Cloud, target: Cloud, *, station_id: str, source_frame: str, target_frame: str,
                    params: Optional[RegistrationParams] = None, sku_id: Optional[str] = None,
                    part_id: Optional[str] = None, calibration_id: Optional[str] = None,
                    request_id: Optional[str] = None, previous_audit_hash: str = GENESIS, seq: int = 1,
                    sign_key=None) -> dict:
    out = register(source, target, params)
    res = build_result(operation="register_clouds", outcome=out, source=source, target=target,
                       station_id=station_id, source_frame=source_frame, target_frame=target_frame, sku_id=sku_id,
                       part_id=part_id, calibration_id=calibration_id, request_id=request_id,
                       previous_audit_hash=previous_audit_hash, seq=seq)
    return _finish(res, sign_key)


def compare_reference(source: Cloud, target: Cloud, *, station_id: str, source_frame: str, target_frame: str,
                      params: Optional[RegistrationParams] = None, transform_result: Optional[dict] = None,
                      sku_id: Optional[str] = None, part_id: Optional[str] = None,
                      calibration_id: Optional[str] = None, request_id: Optional[str] = None,
                      previous_audit_hash: str = GENESIS, seq: int = 1,
                      sign_key=None) -> Tuple[dict, Optional[np.ndarray]]:
    """Unsigned per-point distance from the aligned source to the reference (target).

    With ``transform_result`` (a prior register_clouds result for these SAME files and frames) its
    transform is reused, after checking hashes, frames and transform validity; otherwise the clouds
    are registered first. No distances are computed when registration abstains."""
    p = params or RegistrationParams()
    extra_prov = {"distance": "unsigned nearest-point distance, aligned source -> reference; no sign"}
    if transform_result is not None:
        errs = validate_result(transform_result)
        if errs:
            raise ResultError("transform result is invalid: " + "; ".join(errs[:5]))
        if transform_result["input_hashes"].get("source") != source.sha256 or \
                transform_result["input_hashes"].get("target") != target.sha256:
            raise ResultError("transform result was computed for different input files (hash mismatch)")
        if (transform_result["source_frame"], transform_result["target_frame"]) != (source_frame, target_frame):
            raise ResultError("transform result is for different frames")
        if transform_result["T_source_to_target"] is None:
            raise ResultError(f"transform result has no transform (status {transform_result['status']!r})")
        T = validate_transform(transform_result["T_source_to_target"])
        out = Outcome(transform_result["status"], T, list(transform_result["quality_flags"]),
                      {"n_source_points": source.n, "n_target_points": target.n}, p,
                      "transform reused from a prior register_clouds result")
        extra_prov["transform_from_record_hash"] = transform_result["record_hash"]
    else:
        out = register(source, target, p)
    dists = None
    extra = {}
    if out.T is not None and out.status != "insufficient_data":
        dists = unsigned_distances(source, target, out.T)
        extra = distance_stats(dists)
    res = build_result(operation="compare_reference", outcome=out, source=source, target=target,
                       station_id=station_id, source_frame=source_frame, target_frame=target_frame, sku_id=sku_id,
                       part_id=part_id, calibration_id=calibration_id, request_id=request_id,
                       previous_audit_hash=previous_audit_hash, seq=seq, extra_measurements=extra,
                       extra_provenance=extra_prov)
    return _finish(res, sign_key), dists
