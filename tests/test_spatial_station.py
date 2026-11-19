"""Spatial results signed with the Inspection Station's own identity (--station-root), chained in
<root>/spatial_results.jsonl, verified with verify-log and with an independent re-implementation of
Diamond's check. Each test plants the failure it guards against."""
import base64
import hashlib
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision_engine import evidence  # noqa: E402
from vision_engine.spatial import synthetic as sy  # noqa: E402
from vision_engine.spatial.cli import main  # noqa: E402
from vision_engine.spatial.geometry import axis_angle_matrix  # noqa: E402
from vision_engine.spatial.ingest import cloud_from_array, write_ply  # noqa: E402
from vision_engine.spatial.pipeline import register_clouds  # noqa: E402
from vision_engine.spatial.result import ResultError  # noqa: E402
from vision_engine.spatial.signing import crypto_available  # noqa: E402
from vision_engine.spatial.station_log import (LOG_NAME, SpatialStationLog, StationIdentityError,  # noqa: E402
                                               init_station, verify_spatial_log)

pytestmark = pytest.mark.skipif(not crypto_available(), reason="cryptography not installed: station signing untested")
R = axis_angle_matrix([0.3, 1.0, 0.2], 0.7)


@pytest.fixture(scope="module")
def clouds(tmp_path_factory):
    d = tmp_path_factory.mktemp("clouds")
    write_ply(d / "scan.ply", (sy.blob(6000, seed=2) - [0.02, 0.01, -0.03]) @ R * 1000.0)   # millimeters
    write_ply(d / "ref.ply", sy.blob(6000, seed=1))
    return d


@pytest.fixture()
def station(tmp_path):
    root = tmp_path / "line1"
    root.mkdir()
    info = init_station(root)
    assert info["alg"] == "ed25519"
    return root


def _args(d, root, out=None, request_id=None):
    a = ["--source", str(d / "scan.ply"), "--source-units", "mm", "--target", str(d / "ref.ply"),
         "--target-units", "m", "--source-frame", "camera_A", "--target-frame", "reference",
         "--sku-id", "BRK-4471", "--station-root", str(root)]
    if out:
        a += ["--out", str(out)]
    if request_id:
        a += ["--request-id", request_id]
    return a


def _lines(root):
    return (root / LOG_NAME).read_text().splitlines()


def _template(station_id):
    return register_clouds(cloud_from_array(sy.blob(3000, seed=2), "m"), cloud_from_array(sy.blob(3000, seed=1), "m"),
                           station_id=station_id, source_frame="camera_A", target_frame="reference")


def _with_request(res, i):
    return dict(res, request_id=f"req-{i}", result_id=f"result-{i}")


def diamond_check(lines, station_id, public_key_b64):
    """Independent re-implementation of what Diamond checks: sha256 of the canonical record without
    record_hash/signature, Ed25519 over the 32 hash bytes, key_id, seq 1.. and previous_audit_hash chain."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    raw = base64.b64decode(public_key_b64)
    pub, kid = Ed25519PublicKey.from_public_bytes(raw), hashlib.sha256(raw).hexdigest()[:16]
    prev = "genesis"
    for n, line in enumerate(lines, 1):
        r = json.loads(line)
        assert r["schema"] == "gg-spatial-result/1" and r["station_id"] == station_id
        h = hashlib.sha256(evidence.canonical({k: v for k, v in r.items()
                                               if k not in ("record_hash", "signature")})).hexdigest()
        assert h == r["record_hash"]
        assert r["seq"] == n and r["previous_audit_hash"] == prev
        sig = r["signature"]
        assert sig["alg"] == "ed25519" and sig["key_id"] == kid
        pub.verify(base64.b64decode(sig["value"], validate=True), bytes.fromhex(h))   # raises if forged
        prev = h
    return len(lines)


def test_end_to_end_two_results_pass_an_independent_diamond_check(clouds, station, tmp_path, capsys):
    assert main(["register"] + _args(clouds, station, tmp_path / "r.json")) == 0
    assert main(["compare"] + _args(clouds, station, tmp_path / "c.json") + ["--transform", str(tmp_path / "r.json")]) == 0
    capsys.readouterr()
    assert main(["station-key", "--station-root", str(station)]) == 0
    key = json.loads(capsys.readouterr().out)
    assert set(key) == {"station_id", "alg", "key_id", "public_key"} and key["alg"] == "ed25519"
    lines = _lines(station)
    assert diamond_check(lines, key["station_id"], key["public_key"]) == 2
    assert json.loads(lines[0]) == json.loads((tmp_path / "r.json").read_text())        # --out = the logged record
    assert json.loads(lines[1])["operation"] == "compare_reference"
    for line in lines:                                                                    # Station's own verifier too
        r = json.loads(line)
        meta = json.loads((station / "station.json").read_text())
        assert evidence.verify_signature(r["record_hash"], r["signature"], meta)
    # planted: a forged record (re-hashed, old signature) fails the independent check
    forged = json.loads(lines[1])
    forged["measurements"]["rmse_m"] = 0.0
    forged["record_hash"] = evidence.record_hash(forged)
    with pytest.raises(Exception):
        diamond_check([lines[0], json.dumps(forged)], key["station_id"], key["public_key"])


def test_chain_across_several_registers_and_verify_log(clouds, station, capsys):
    for i in range(3):
        assert main(["register"] + _args(clouds, station, request_id=f"job-{i}")) == 0
    recs = [json.loads(x) for x in _lines(station)]
    assert [r["seq"] for r in recs] == [1, 2, 3]
    assert recs[0]["previous_audit_hash"] == "genesis"
    assert recs[1]["previous_audit_hash"] == recs[0]["record_hash"]
    assert recs[2]["previous_audit_hash"] == recs[1]["record_hash"]
    assert not (station / "results.jsonl").exists()                                       # a separate chain
    capsys.readouterr()
    assert main(["verify-log", "--station-root", str(station)]) == 0
    assert json.loads(capsys.readouterr().out)["records"] == 3


def test_same_request_id_returns_the_stored_record_and_writes_nothing(clouds, station, tmp_path, capsys):
    assert main(["register"] + _args(clouds, station, tmp_path / "a.json", request_id="job-7")) == 0
    before = (station / LOG_NAME).read_bytes()
    capsys.readouterr()
    assert main(["register"] + _args(clouds, station, request_id="job-7")) == 0
    out = capsys.readouterr()
    assert "already recorded" in out.err
    assert json.loads(out.out) == json.loads((tmp_path / "a.json").read_text())
    assert main(["register"] + _args(clouds, station, tmp_path / "a.json", request_id="job-7")) == 0   # retry, same out
    assert (station / LOG_NAME).read_bytes() == before
    log = SpatialStationLog(station)
    stored = json.loads(before.decode().splitlines()[0])
    rec, created = log.append(dict(_template(log.station_id), request_id="job-7"))
    assert not created and rec == stored and (station / LOG_NAME).read_bytes() == before


def test_hmac_station_is_refused(clouds, tmp_path, capsys):
    root = tmp_path / "hmac"
    root.mkdir()
    key = os.urandom(32)
    (root / "station.key").write_bytes(key)
    (root / "station.json").write_text(json.dumps({"station_id": "stn-h", "signing": {
        "alg": "hmac-sha256", "public_key": None, "key_id": hashlib.sha256(key).hexdigest()[:16]}}))
    assert main(["register"] + _args(clouds, root, tmp_path / "h.json")) == 2
    err = capsys.readouterr().err
    assert "hmac-sha256" in err and "Diamond can't verify" in err
    assert not (root / LOG_NAME).exists() and not (tmp_path / "h.json").exists()
    assert main(["station-key", "--station-root", str(root)]) == 2


def test_missing_identity_is_refused_and_never_created(clouds, tmp_path, capsys):
    root = tmp_path / "empty"
    root.mkdir()
    assert main(["register"] + _args(clouds, root, tmp_path / "x.json")) == 2
    err = capsys.readouterr().err
    assert "station.json is missing" in err and "station-init" in err
    assert sorted(os.listdir(root)) == []                                                  # nothing created
    assert main(["verify-log", "--station-root", str(root)]) == 2
    assert sorted(os.listdir(root)) == []
    # public identity only (no station.key): cannot sign, never writes unsigned
    init_station(root)
    os.remove(root / "station.key")
    with pytest.raises(StationIdentityError, match="cannot sign"):
        SpatialStationLog(root)
    assert main(["register"] + _args(clouds, root)) == 2
    assert not (root / LOG_NAME).exists()
    with pytest.raises(StationIdentityError, match="already exists"):
        init_station(root)                                                                 # never a second identity


def test_station_root_excludes_the_old_flags(clouds, station, tmp_path):
    for extra in (["--station-id", "x"], ["--sign-key", str(tmp_path / "k")], ["--previous", str(tmp_path / "p")]):
        with pytest.raises(SystemExit) as e:
            main(["register"] + _args(clouds, station) + extra)
        assert e.value.code == 2
    a = _args(clouds, station)
    i = a.index("--station-root")
    with pytest.raises(SystemExit) as e:
        main(["register"] + a[:i] + a[i + 2:])                                             # neither given
    assert e.value.code == 2


def test_tampered_line_fails_verify_log_at_that_line(station, capsys):
    log = SpatialStationLog(station)
    t = _template(log.station_id)
    for i in range(3):
        log.append(_with_request(t, i))
    assert verify_spatial_log(station)["ok"]
    lines = _lines(station)
    r = json.loads(lines[1])
    r["sku_id"] = "OTHER-SKU"                                                              # planted edit
    lines[1] = json.dumps(r)
    (station / LOG_NAME).write_text("\n".join(lines) + "\n")
    capsys.readouterr()
    assert main(["verify-log", "--station-root", str(station)]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["first_error"]["line"] == 2 and "record_hash" in rep["first_error"]["reason"]
    with pytest.raises(ResultError, match="broken chain"):
        log.append(_with_request(t, 9))                                                    # never appends onto it
    # planted: re-hashed after the edit, so only the signature catches it
    r["record_hash"] = evidence.record_hash(r)
    lines[1] = json.dumps(r)
    (station / LOG_NAME).write_text("\n".join(lines[:2]) + "\n")
    rep = verify_spatial_log(station)
    assert rep["first_error"]["line"] == 2 and "signature" in rep["first_error"]["reason"]
    # planted: a deleted first line breaks the chain
    (station / LOG_NAME).write_text("\n".join(_lines(station)[1:]) + "\n")
    assert verify_spatial_log(station)["first_error"]["line"] == 1


def test_an_inspection_record_replayed_into_the_spatial_log_is_refused(station):
    ident = evidence.StationIdentity(station)                         # existing identity: loaded, not created
    insp = evidence.ResultLog(station / "results.jsonl", ident).append(
        {"schema": evidence.SCHEMA, "request_id": "r-1", "result_id": "res-1", "station_id": ident.station_id})
    assert insp["signature"]["alg"] == "ed25519"                      # same key, so the signature alone would verify
    log = SpatialStationLog(station)
    t = _template(log.station_id)
    log.append(_with_request(t, 1))
    with open(station / LOG_NAME, "a") as f:
        f.write(json.dumps(insp) + "\n")
    rep = verify_spatial_log(station)
    assert not rep["ok"] and rep["first_error"]["line"] == 2 and "gg-spatial-result/1" in rep["first_error"]["reason"]
    with pytest.raises(ResultError):
        log.append(_with_request(t, 2))
    with pytest.raises(ResultError, match="only gg-spatial-result/1"):
        log.append(dict(insp, record_hash=None))


def test_station_key_prints_public_material_only(station, capsys):
    assert main(["station-key", "--station-root", str(station)]) == 0
    out = capsys.readouterr()
    seed = (station / "station.key").read_bytes()
    for enc in (base64.b64encode(seed).decode(), seed.hex()):
        assert enc not in out.out and enc not in out.err
    info = json.loads(out.out)
    meta = json.loads((station / "station.json").read_text())
    assert info["public_key"] == meta["signing"]["public_key"] and info["key_id"] == meta["signing"]["key_id"]
    assert f"gg-llm inspection spatial-trust {info['station_id']} --key {info['public_key']}" in out.err
    assert oct(os.stat(station / "station.key").st_mode & 0o777) == "0o600"


def test_a_key_that_does_not_match_station_json_is_refused(station, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    init_station(other)
    os.replace(other / "station.key", station / "station.key")        # planted: wrong private key
    log = SpatialStationLog(station)
    with pytest.raises(Exception, match="does not match"):
        log.append(_with_request(_template(log.station_id), 1))
    assert not (station / LOG_NAME).exists()


CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from vision_engine.spatial.station_log import SpatialStationLog
root, tag, n = sys.argv[2], sys.argv[3], int(sys.argv[4])
t = json.load(open(sys.argv[5]))
log = SpatialStationLog(root)
for i in range(n):
    log.append(dict(t, request_id=f"{tag}-{i}", result_id=f"result-{tag}-{i}"))
"""


def test_concurrent_appends_from_two_processes_serialize(station, tmp_path):
    log = SpatialStationLog(station)
    (tmp_path / "t.json").write_text(json.dumps(_template(log.station_id)))
    (tmp_path / "child.py").write_text(CHILD)
    n = 12
    procs = [subprocess.Popen([sys.executable, str(tmp_path / "child.py"), ROOT, str(station), tag, str(n),
                               str(tmp_path / "t.json")], stderr=subprocess.PIPE, text=True) for tag in ("a", "b")]
    for p in procs:
        _, err = p.communicate(timeout=300)
        assert p.returncode == 0, err[-2000:]
    rep = verify_spatial_log(station)
    assert rep["ok"] and rep["records"] == 2 * n
    recs = [json.loads(x) for x in _lines(station)]
    assert [r["seq"] for r in recs] == list(range(1, 2 * n + 1))
    assert {r["request_id"] for r in recs} == {f"{t}-{i}" for t in "ab" for i in range(n)}
    key = json.loads((station / "station.json").read_text())["signing"]["public_key"]
    assert diamond_check(_lines(station), log.station_id, key) == 2 * n
