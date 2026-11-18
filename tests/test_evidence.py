"""gg-inspection-result/1: outcomes, abstention, hash chain, signatures, reviews, and hardened imports.
Every property has a planted failure next to it."""
import json
import os
import sys
import zipfile

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine import evidence  # noqa: E402
from vision_engine.baselines import build_baseline  # noqa: E402
from vision_engine.data import synthetic_texture_dataset  # noqa: E402
from vision_engine.station import Embedder, Station, decide  # noqa: E402


def _emb(seed=0):
    torch.manual_seed(seed)
    return Embedder("cnn_w16", size=64, layers=("stage1", "stage2"), model=build_baseline("cnn_w16"))


@pytest.fixture(scope="module")
def data():
    return synthetic_texture_dataset(n_train=20, n_test_good=8, n_test_bad=8, size=64, seed=0)


@pytest.fixture
def station(tmp_path, data):
    st = Station(tmp_path / "stn", _emb())
    st.enroll("A1", data[0].images, bank_budget=400)
    return st


# ------------------------------------------------------------------------------------- canonical numbers ----
@pytest.mark.parametrize("x,js", [(1.0, "1"), (0.1, "0.1"), (123.456, "123.456"), (1e-05, "0.00001"), (1.5e-06, "0.0000015"),
                                  (1e-07, "1e-7"), (1e20, "100000000000000000000"), (1e21, "1e+21"), (-0.0, "0"),
                                  (5e-324, "5e-324"), (-2.5e-08, "-2.5e-8"), (7, "7"), (0.000123, "0.000123")])
def test_numbers_serialise_like_javascript(x, js):
    assert evidence._es_number(x) == js            # what JSON.stringify prints, so JS and Python hashes agree


def test_canonical_form_is_key_order_independent():
    a, b = {"b": 1, "a": [1.0, {"y": None, "x": "é"}]}, {"a": [1, {"x": "é", "y": None}], "b": 1.0}
    assert evidence.canonical(a) == evidence.canonical(b) == '{"a":[1,{"x":"é","y":null}],"b":1}'.encode()
    with pytest.raises(ValueError):
        evidence.canonical({"x": float("nan")})                     # planted: NaN has no canonical form


# ------------------------------------------------------------------------------------------------ outcomes ----
def test_decide_policy():
    assert decide(0.5, 0.2, 60, 0.15) == ("pass", [])
    assert decide(0.9, 0.2, 60, 0.15) == ("review", ["near_threshold"])
    assert decide(1.3, 0.2, 60, 0.15) == ("suspect", [])
    assert decide(0.2, 0.1, 1.0, 0.15)[0] == "abstain"              # blank camera never passes
    assert decide(3.0, 1.6, 60, 0.15) == ("abstain", ["image_unlike_enrolled_product"])   # nor fails


def test_outcomes_on_parts(station, data):
    _, te = data
    v = station.inspect(te.images)
    lab = te.labels.numpy()
    out = np.array([r.outcome for r in v])
    assert (out[lab == 1] == "suspect").mean() >= 0.75
    assert np.isin(out[lab == 0], ["pass", "review"]).mean() >= 0.75
    blank = torch.full((1, 3, 64, 64), 128, dtype=torch.uint8)
    r = station.inspect(blank)[0]
    assert r.outcome == "abstain" and "low_contrast_image" in r.flags and r.record["status"] == "insufficient_data"
    yy, xx = np.mgrid[0:64, 0:64]
    checker = torch.from_numpy(((((yy // 16) + (xx // 16)) % 2) * 255).astype(np.uint8)).expand(3, 64, 64)[None].contiguous()
    r = station.inspect(checker)[0]
    assert r.outcome == "abstain" and "image_unlike_enrolled_product" in r.flags, (r.median_ratio, r.flags)


# ------------------------------------------------------------------------------------------- records/chain ----
def _lines(st):
    return (st.root / "results.jsonl").read_text().splitlines()


def test_records_chain_verify_and_legacy_log_kept(station, data):
    station.inspect(data[1].images[:4])
    assert station.verify_results() == {"ok": True, "records": 4, "first_error": None}
    recs = [json.loads(l) for l in _lines(station)]
    assert recs[0]["previous_audit_hash"] == "genesis" and recs[1]["previous_audit_hash"] == recs[0]["record_hash"]
    r = recs[0]
    assert r["schema"] == "gg-inspection-result/1" and r["station_id"].startswith("stn-") and r["model_hash"]
    assert r["review_status"] == "unreviewed" and "physical_dimensions" in r["not_measured"]
    assert len(r["input_hashes"]["analysed_pixels_sha256"]) == 64
    legacy = [json.loads(l) for l in (station.root / "audit.jsonl").read_text().splitlines()]
    # Diamond's adapter rejects unknown keys, so the legacy lines must keep EXACTLY their old key sets
    assert set(legacy[-1]) == {"t", "event", "sku", "version", "passed", "ratio"}
    station.mark_ok(data[1].images[:1], result_id=recs[0]["result_id"])
    station.mark_defect(data[1].images[1:2], result_id=recs[1]["result_id"])
    tail = [json.loads(l) for l in (station.root / "audit.jsonl").read_text().splitlines()][-2:]
    assert set(tail[0]) == {"t", "event", "sku", "version", "added"} and set(tail[1]) == {"t", "event", "sku", "version", "missed"}


@pytest.mark.parametrize("attack", ["edit", "delete", "swap", "forge"])
def test_tampering_is_detected(station, data, attack):
    station.inspect(data[1].images[:4])
    lines = _lines(station)
    if attack == "edit":                                     # planted: change one measurement
        r = json.loads(lines[1]); r["measurements"]["ratio"] = 0.01; lines[1] = json.dumps(r)
    elif attack == "delete":
        del lines[1]
    elif attack == "swap":
        lines[1], lines[2] = lines[2], lines[1]
    else:                                                    # rewrite a record AND recompute its hash, without the key
        r = json.loads(lines[3]); r["outcome"] = "pass" if r["outcome"] != "pass" else "suspect"; r["record_hash"] = evidence.record_hash(r); lines[3] = json.dumps(r)
    (station.root / "results.jsonl").write_text("\n".join(lines) + "\n")
    v = station.verify_results()
    assert not v["ok"], attack
    reason = v["first_error"]["reason"]
    assert {"edit": "content changed", "delete": "chain broken", "swap": "chain broken", "forge": "signature"}[attack] in reason


def test_request_id_is_idempotent(station, data):
    a = station.inspect(data[1].images[:1], request_ids=["req-fixed"])[0]
    b = station.inspect(data[1].images[:1], request_ids=["req-fixed"])[0]
    assert a.result_id == b.result_id and len(_lines(station)) == 1


def test_reviews_link_to_results(station, data):
    r = station.inspect(data[1].images[:1], operator_id="op-7")[0]
    rec = station.mark_ok(data[1].images[:1], result_id=r.result_id, operator_id="op-7")
    rv = rec["review"]
    assert rv["operation"] == "review" and rv["reviews_result_id"] == r.result_id and rv["review_status"] == "marked_ok"
    assert station.verify_results()["ok"]
    with pytest.raises(ValueError):
        station.mark_defect(data[1].images[:1], result_id="res-does-not-exist")   # planted: dangling reference


def test_cannot_learn_from_a_retake(station):
    blank = torch.full((1, 3, 64, 64), 128, dtype=torch.uint8)
    r = station.inspect(blank)[0]
    assert r.outcome == "abstain"
    v0 = station.active.version
    with pytest.raises(ValueError, match="RETAKE"):
        station.mark_ok(blank, result_id=r.result_id)        # planted: teaching the model from an unjudgeable image
    assert station.active.version == v0                      # SKU model untouched


def test_hmac_fallback_when_no_ed25519(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.asymmetric.ed25519", None)
    ident = evidence.StationIdentity(tmp_path)
    assert ident.meta["signing"]["alg"] == "hmac-sha256" and oct((tmp_path / "station.key").stat().st_mode)[-3:] == "600"
    sig = ident.sign("ab" * 32)
    assert evidence.verify_signature("ab" * 32, sig, ident.meta, (tmp_path / "station.key").read_bytes())
    assert not evidence.verify_signature("ab" * 32, sig, ident.meta, b"x" * 32)    # planted: wrong key


# --------------------------------------------------------------------------------------------- hardening ----
def _bundle(st, tmp_path, rename=None, content_sku=None):
    good = tmp_path / "good.zip"
    st.export_bundle(good, ["A1"])
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(good) as z, zipfile.ZipFile(bad, "w") as w:
        man = json.loads(z.read("manifest.json")); blob = z.read("A1.sku")
        if content_sku:                                     # a file named A1.sku that contains another SKU
            from vision_engine.station import SkuModel
            m = SkuModel.from_bytes(blob); m.sku = content_sku; blob = m.to_bytes()
            man["files"]["A1.sku"]["sha256"] = __import__("hashlib").sha256(blob).hexdigest()
        name = rename or "A1.sku"
        man["files"] = {name: man["files"]["A1.sku"]}
        w.writestr(name, blob); w.writestr("manifest.json", json.dumps(man))
    return bad


def test_bundle_import_rejects_unsafe_entries(station, tmp_path):
    dst = Station(tmp_path / "dst", _emb())
    with pytest.raises(ValueError, match="plain SKU file name"):
        dst.import_bundle(_bundle(station, tmp_path, rename="../evil.sku"))
    with pytest.raises(ValueError, match="contains SKU"):
        dst.import_bundle(_bundle(station, tmp_path, content_sku="B2"))
    assert dst.skus() == []                                  # nothing was written


def test_symlinked_sku_file_is_refused(station, tmp_path):
    target = tmp_path / "elsewhere.sku"
    target.write_bytes((station.root / "skus" / "A1.sku").read_bytes())
    os.symlink(target, station.root / "skus" / "S1.sku")
    fresh = Station(station.root, _emb())
    with pytest.raises(ValueError, match="symlink"):
        fresh.load("S1")


def test_server_refuses_non_loopback(station):
    from vision_engine.station_server import serve
    with pytest.raises(SystemExit, match="loopback-only"):
        serve(station, host="0.0.0.0", port=0)
