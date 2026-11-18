"""Build, validate, load and write gg-spatial-result/1 records (schema_spatial_result_v1.json).

Every record this package emits is validated (schema + the semantic rules below) before it is
returned for writing; ``write_result`` refuses an invalid one.

Semantic rules on top of the schema:
  * T_source_to_target, when present, is a proper rigid transform (det +1, orthonormal, last row
    [0,0,0,1], finite). A reflection fails validation.
  * status "ok" or "review_required" from this engine carries a transform; "insufficient_data"
    carries none.
  * input_hashes / model_hash look like "sha256:<64 hex>" (file / parameter identity).
  * record_hash equals evidence.record_hash of the record (RFC 8785); seq 1 <=> previous_audit_hash
    "genesis"; signature null or a well-formed {"alg": "ed25519", "key_id", "value"} (verifying it
    needs the public key: signing.verify_result).
  * review_status is "review_required" on everything this engine emits (a person reviews later).
"""
from __future__ import annotations

import json
import math
import os
import platform
import re
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from ._version import __version__
from .geometry import TransformError, validate_transform
from .ingest import Cloud, IngestError, read_regular_file
from .registration import Outcome, model_hash, model_id_for
from .schema import load_schema, validate
from .signing import GENESIS, SignatureError, parse_signature, record_hash, seal

SCHEMA_ID = "gg-spatial-result/1"
ENGINE_VERSION = f"vision_engine.spatial {__version__}"
_SHA = re.compile(r"^sha256:[0-9a-f]{64}$")
MAX_RESULT_BYTES = 1024 * 1024
UNCERTAINTY_NOT_CALIBRATED = {"translation_std_m": "not_calibrated", "rotation_std_deg": "not_calibrated"}
NOT_MEASURED_BASE = ["absolute_pose_accuracy", "sensor_calibration", "uncertainty_calibration",
                     "signed_surface_deviation"]


class ResultError(ValueError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _py(v):
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, (np.integer,)):
        v = int(v)
    if isinstance(v, (np.bool_,)):
        v = bool(v)
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def transform_to_list(T) -> Optional[List[List[float]]]:
    if T is None:
        return None
    T = validate_transform(T)
    rows = [[float(x) for x in T[i]] for i in range(3)]
    return rows + [[0.0, 0.0, 0.0, 1.0]]


def build_result(*, operation: str, outcome: Outcome, source: Cloud, target: Cloud, station_id: str,
                 source_frame: str, target_frame: str, sku_id: Optional[str] = None, part_id: Optional[str] = None,
                 calibration_id: Optional[str] = None, request_id: Optional[str] = None,
                 previous_audit_hash: str = GENESIS, seq: int = 1, extra_measurements: Optional[Dict] = None,
                 extra_flags: Optional[List[str]] = None, extra_provenance: Optional[Dict] = None,
                 status_override: Optional[str] = None, transform_override=None) -> dict:
    meas = {k: _py(v) for k, v in outcome.measurements.items()}
    if extra_measurements:
        meas.update({k: _py(v) for k, v in extra_measurements.items()})
    flags = sorted(set(outcome.flags) | set(extra_flags or []))
    status = status_override or outcome.status
    T = transform_override if transform_override is not None else outcome.T
    if status == "insufficient_data":
        T = None
    not_measured = list(NOT_MEASURED_BASE)
    if operation != "compare_reference":
        not_measured.append("surface_deviation")
    prov = {
        "engine": ENGINE_VERSION,
        "source_uri": source.source_uri,
        "target_uri": target.source_uri,
        "solver": outcome.solver,
        "hardware": f"{platform.machine() or 'unknown'} {platform.system() or 'unknown'}; CPU only",
        "source_units_declared": source.units_declared,
        "target_units_declared": target.units_declared,
        "unit_conversion": "explicit: declared unit x factor to meters; never inferred",
        "seed": outcome.params.seed,
    }
    if outcome.notes:
        prov["notes"] = list(outcome.notes)
    if extra_provenance:
        prov.update(extra_provenance)
    res = {
        "schema": SCHEMA_ID,
        "request_id": request_id or f"req-{uuid.uuid4()}",
        "result_id": f"result-{uuid.uuid4()}",
        "seq": int(seq),
        "operation": operation,
        "created_at": _utc_now(),
        "station_id": station_id,
        "part_id": part_id,
        "sku_id": sku_id,
        "engine_version": ENGINE_VERSION,
        "model_id": model_id_for(outcome.params),
        "model_hash": model_hash(outcome.params),
        "input_hashes": {"source": source.sha256, "target": target.sha256},
        "calibration_id": calibration_id,
        "source_frame": source_frame,
        "target_frame": target_frame,
        "units": "m",
        "status": status,
        "T_source_to_target": transform_to_list(T),
        "measurements": meas,
        "quality_flags": flags,
        "uncertainty": dict(UNCERTAINTY_NOT_CALIBRATED),
        "not_measured": not_measured,
        "review_status": "review_required",
        "operator_id": None,
        "previous_audit_hash": previous_audit_hash,
        "signature": None,
        "provenance": prov,
    }
    res = seal(res)
    errs = validate_result(res)
    if errs:
        raise ResultError("built an invalid result (bug): " + "; ".join(errs))
    return res


def validate_result(res) -> List[str]:
    """Schema errors + semantic errors. Empty list = valid."""
    errs = validate(res, load_schema())
    if errs or not isinstance(res, dict):
        return errs
    try:
        json.dumps(res, allow_nan=False)
    except (ValueError, TypeError) as e:
        errs.append(f"$: not strict JSON ({e})")
    T = res.get("T_source_to_target")
    if T is not None:
        try:
            validate_transform(T)
        except TransformError as e:
            errs.append(f"$.T_source_to_target: {e}")
    if res["status"] in ("ok",) and T is None:
        errs.append("$.status: 'ok' requires a T_source_to_target")
    if res["status"] == "insufficient_data" and T is not None:
        errs.append("$.T_source_to_target: must be null when status is insufficient_data")
    for k, v in res["input_hashes"].items():
        if not _SHA.match(v):
            errs.append(f"$.input_hashes.{k}: not 'sha256:<64 hex>'")
    if not _SHA.match(res["model_hash"]):
        errs.append("$.model_hash: not 'sha256:<64 hex>'")
    try:
        if res["record_hash"] != record_hash(res):
            errs.append("$.record_hash: does not match the record (it was changed after sealing)")
    except (TypeError, ValueError) as e:
        errs.append(f"$: cannot be canonicalised ({e})")
    if (res["seq"] == 1) != (res["previous_audit_hash"] == GENESIS):
        errs.append("$.seq: seq 1 and previous_audit_hash 'genesis' go together (a station's first result)")
    if res.get("signature") is not None:
        try:
            parse_signature(res["signature"])
        except SignatureError as e:
            errs.append(f"$.signature: {e}")
    return errs


def load_result(path) -> dict:
    try:
        data = read_regular_file(path, MAX_RESULT_BYTES)
    except IngestError as e:
        raise ResultError(f"result file refused: {e}") from None
    try:
        res = json.loads(data.decode("utf-8"), parse_constant=_no_constants)
    except (ValueError, UnicodeDecodeError) as e:
        raise ResultError(f"result file is not valid JSON: {e}") from None
    return res


def _no_constants(name):
    raise ValueError(f"non-standard JSON constant {name}")


def chain_from(previous_path, station_id: str) -> Tuple[str, int]:
    """(previous_audit_hash, seq) for the next result after a previous VALID result of the SAME
    station: its record_hash and its seq + 1. An audit chain never crosses stations."""
    prev = load_result(previous_path)
    errs = validate_result(prev)
    if errs:
        raise ResultError("previous result is invalid: " + "; ".join(errs[:5]))
    if prev["station_id"] != station_id:
        raise ResultError(f"previous result belongs to station {prev['station_id']!r}, not {station_id!r}; "
                          "an audit chain never crosses stations")
    return prev["record_hash"], int(prev["seq"]) + 1


def to_json(res: dict) -> str:
    return json.dumps(res, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def write_result(res: dict, path) -> None:
    """Validate, then write to a NEW file (refuses to overwrite an existing record)."""
    errs = validate_result(res)
    if errs:
        raise ResultError("refusing to write an invalid result: " + "; ".join(errs))
    p = os.fspath(path)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(to_json(res))
