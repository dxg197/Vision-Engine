"""Spatial core: gg-spatial-result/1 records validate (schema + semantics). Each pass has a planted fail."""
import copy
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine.spatial import synthetic as sy  # noqa: E402
from vision_engine.spatial.ingest import cloud_from_array  # noqa: E402
from vision_engine.spatial.pipeline import register_clouds  # noqa: E402
from vision_engine.spatial.registration import RegistrationParams, model_hash  # noqa: E402
from vision_engine.spatial.result import (ResultError, chain_from, load_result, validate_result,  # noqa: E402
                                          write_result)
from vision_engine.spatial.schema import SchemaUnsupported, load_schema, validate  # noqa: E402
from vision_engine.spatial.signing import record_hash  # noqa: E402

KW = dict(station_id="station-7", source_frame="camera_A", target_frame="reference", sku_id="SKU-1")

# The handoff's synthetic example, verbatim except formatting.
DEMO = {
    "schema": "gg-spatial-result/1", "request_id": "req-demo-0001", "result_id": "result-demo-0001",
    "operation": "register_clouds", "created_at": "2026-11-18T18:00:00Z", "station_id": "station-demo",
    "part_id": "part-0001", "sku_id": "sku-demo", "engine_version": "0.1.0-demo", "model_id": "classical-fpfh-icp",
    "model_hash": "sha256:demo00000001",
    "input_hashes": {"source": "sha256:example-source", "target": "sha256:example-target"},
    "calibration_id": "cal-demo-01", "source_frame": "camera_A", "target_frame": "reference", "units": "m",
    "status": "ok", "T_source_to_target": [[0, -1, 0, 0.2], [1, 0, 0, 0.1], [0, 0, 1, 0], [0, 0, 0, 1]],
    "measurements": {"inlier_ratio": 0.92, "overlap_estimate": 0.81, "rmse_m": 0.0017}, "quality_flags": [],
    "uncertainty": {"translation_std_m": "not_calibrated", "rotation_std_deg": "not_calibrated"},
    "not_measured": ["absolute_pose_accuracy"], "review_status": "review_required", "operator_id": None,
    "previous_audit_hash": None, "signature": None,
    "provenance": {"engine": "Open3D reference baseline", "source_uri": "local-fixture://registration-001",
                   "solver": "FPFH/RANSAC/ICP", "hardware": "synthetic example; no real measurement"},
}


@pytest.fixture(scope="module")
def results():
    a, b = sy.blob(20000, seed=1), sy.blob(20000, seed=2)
    ok = register_clouds(cloud_from_array(b + [0.01, 0.0, 0.0], "m"), cloud_from_array(a, "m"), **KW)
    abst = register_clouds(cloud_from_array(sy.plane(3000, seed=1), "m"), cloud_from_array(sy.plane(3000, seed=2), "m"),
                           **KW)
    return ok, abst


def test_emitted_results_validate_and_follow_the_contract(results):
    ok, abst = results
    for r in results:
        assert validate_result(r) == []
        assert r["schema"] == "gg-spatial-result/1" and r["units"] == "m"
        assert r["review_status"] == "review_required" and r["signature"] is None
        assert r["seq"] == 1 and r["previous_audit_hash"] == "genesis" and r["record_hash"] == record_hash(r)
        assert r["uncertainty"] == {"translation_std_m": "not_calibrated", "rotation_std_deg": "not_calibrated"}
        assert r["model_id"] == "classical-fpfh-ransac-icp" and r["model_hash"] == model_hash(RegistrationParams())
        assert set(r["input_hashes"]) == {"source", "target"}
        assert "absolute_pose_accuracy" in r["not_measured"] and "surface_deviation" in r["not_measured"]
        assert "frame_source" not in r and r["source_frame"] == "camera_A"
        json.dumps(r, allow_nan=False)
    assert ok["status"] == "ok" and ok["T_source_to_target"][3] == [0.0, 0.0, 0.0, 1.0]
    assert abst["status"] == "insufficient_data" and abst["T_source_to_target"] is None
    assert "degenerate_planar" in abst["quality_flags"]


def test_model_hash_changes_with_any_parameter():
    assert model_hash(RegistrationParams()) == model_hash(RegistrationParams())
    assert model_hash(RegistrationParams(seed=1)) != model_hash(RegistrationParams())
    assert model_hash(RegistrationParams(icp_method="point_to_point")) != model_hash(RegistrationParams())


@pytest.mark.parametrize("mutate, why", [
    (lambda r: r.update(extra=1), "unexpected field"),
    (lambda r: r.update(frame_source=r.pop("source_frame")), "source_frame"),
    (lambda r: r.update(schema="gg-spatial-result/2"), "must equal"),
    (lambda r: r.update(units="mm"), "units"),
    (lambda r: r.pop("model_hash"), "model_hash"),
    (lambda r: r.update(status="great"), "status"),
    (lambda r: r.update(review_status="auto_accept"), "review_status"),
    (lambda r: r.update(created_at="yesterday"), "date-time"),
    (lambda r: r["T_source_to_target"].pop(), "T_source_to_target"),
    (lambda r: [row.__setitem__(0, -row[0]) for row in r["T_source_to_target"][:3]], "reflection"),
    (lambda r: r["T_source_to_target"][0].__setitem__(3, float("nan")), "T_source_to_target"),
    (lambda r: r["measurements"].update(curve=[1, 2]), "measurements"),
    (lambda r: r["quality_flags"].extend(["x", "x"]), "unique"),
    (lambda r: r["input_hashes"].update(source="md5:abc"), "input_hashes"),
    (lambda r: r.update(previous_audit_hash="sha256:" + "0" * 64), "previous_audit_hash"),
    (lambda r: r.update(previous_audit_hash=None), "previous_audit_hash"),
    (lambda r: r.update(previous_audit_hash="0" * 63 + "\n"), "previous_audit_hash"),
    (lambda r: r.update(previous_audit_hash="0" * 64), "seq"),                 # seq 1 must be genesis
    (lambda r: r.update(seq=0), "seq"),
    (lambda r: r.update(seq=True), "seq"),
    (lambda r: r.pop("seq"), "seq"),
    (lambda r: r.pop("record_hash"), "record_hash"),
    (lambda r: r.update(record_hash="A" * 64), "record_hash"),
    (lambda r: r.update(record_hash="0" * 64), "record_hash"),                 # well-formed, wrong
    (lambda r: r["measurements"].update(rmse_m=0.0), "record_hash"),           # edited after sealing
    (lambda r: r.update(signature="ed25519:0123456789abcdef:" + "A" * 86 + "=="), "signature"),  # old format
    (lambda r: r.update(signature={"alg": "hmac-sha256", "key_id": "0" * 16, "value": "AA=="}), "signature"),
    (lambda r: r.update(signature={"alg": "ed25519", "key_id": "0" * 16, "value": "AA=="}), "signature"),
    (lambda r: r.update(signature={"alg": "ed25519", "key_id": "0" * 16, "value": "A" * 86 + "==", "x": 1}),
     "signature"),
    (lambda r: r.update(T_source_to_target=None), "requires"),
    (lambda r: r["provenance"].pop("source_uri"), "source_uri"),
])
def test_planted_corruptions_are_rejected(results, mutate, why):
    r = copy.deepcopy(results[0])
    assert validate_result(r) == []
    mutate(r)
    errs = validate_result(r)
    assert errs and any(why in e for e in errs), errs


def test_handoff_demo_predates_the_chain_fields():
    errs = validate(DEMO, load_schema())
    assert any("seq" in e for e in errs) and any("record_hash" in e for e in errs)
    assert any("previous_audit_hash" in e for e in errs)                     # null is no longer allowed
    fixed = dict(DEMO, seq=1, previous_audit_hash="genesis")
    fixed["record_hash"] = record_hash(fixed)
    assert validate(fixed, load_schema()) == []
    errs = validate_result(fixed)                                           # placeholder file hashes
    assert any("input_hashes" in e for e in errs) and any("model_hash" in e for e in errs)


def test_validator_refuses_unknown_schema_keywords():
    with pytest.raises(SchemaUnsupported):
        validate(1, {"type": "integer", "maximum": 3})
    assert not validate("ab", {"pattern": "^a"}) and validate("ba", {"pattern": "^a"})
    assert validate("abc\n", {"pattern": "^abc$"})                           # ECMA $: no trailing newline
    assert validate(0, {"minimum": 1}) and not validate(1, {"minimum": 1})
    assert validate(True, {"type": "integer"})                              # booleans are not integers
    assert not validate(2.0, {"type": "integer"})


def test_write_validates_and_never_overwrites(tmp_path, results):
    ok = results[0]
    write_result(ok, tmp_path / "r.json")
    assert load_result(tmp_path / "r.json") == ok
    assert record_hash(load_result(tmp_path / "r.json")) == ok["record_hash"]   # JSON round trip is exact
    with pytest.raises(FileExistsError):
        write_result(ok, tmp_path / "r.json")
    bad = copy.deepcopy(ok)
    bad["units"] = "mm"
    with pytest.raises(ResultError):
        write_result(bad, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


def test_audit_chain_is_per_station(tmp_path, results):
    ok = results[0]
    write_result(ok, tmp_path / "prev.json")
    assert chain_from(tmp_path / "prev.json", "station-7") == (ok["record_hash"], 2)
    with pytest.raises(ResultError, match="never crosses stations"):
        chain_from(tmp_path / "prev.json", "station-8")
    (tmp_path / "nan.json").write_text('{"a": NaN}')
    with pytest.raises(ResultError):
        load_result(tmp_path / "nan.json")
