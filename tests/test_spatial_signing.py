"""Spatial core: record_hash chain and Ed25519 signatures, the SAME format as the Station evidence log
(vision_engine/evidence.py). Diamond verifies exactly this.

Signing tests are skipped when ``cryptography`` is not installed (the skip reason says so); the
record-hash and chain tests never need it."""
import base64
import copy
import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine import evidence  # noqa: E402
from vision_engine.spatial import synthetic as sy  # noqa: E402
from vision_engine.spatial.ingest import cloud_from_array  # noqa: E402
from vision_engine.spatial.pipeline import register_clouds  # noqa: E402
from vision_engine.spatial.result import validate_result  # noqa: E402
from vision_engine.spatial.signing import (GENESIS, SignatureError, canonical_bytes, crypto_available,  # noqa: E402
                                           generate_keypair, key_id, load_public_key, record_hash, seal,
                                           sign_result, verify_result)

needs_crypto = pytest.mark.skipif(not crypto_available(), reason="cryptography not installed: signing untested here")
KW = dict(station_id="station-7", source_frame="camera_A", target_frame="reference")


def test_record_hash_is_the_station_evidence_hash_rfc8785():
    r = {"signature": {"alg": "ed25519"}, "record_hash": "x", "b": 1.0, "a": "é", "c": [1e21, None, True],
         "d": {"z": 0, "y": 1e-7}}
    expect = '{"a":"é","b":1,"c":[1e+21,null,true],"d":{"y":1e-7,"z":0}}'.encode("utf-8")
    assert canonical_bytes(r) == expect                                   # JCS: ES numbers, no whitespace
    assert record_hash(r) == hashlib.sha256(expect).hexdigest() == evidence.record_hash(r)
    assert GENESIS == evidence.GENESIS == "genesis"
    assert record_hash(dict(r, b=1.5)) != record_hash(r)                  # planted: any change shows
    assert record_hash(dict(r, signature=None, record_hash="y")) == record_hash(r)   # both excluded
    with pytest.raises(ValueError):
        record_hash({"x": float("nan")})


@pytest.fixture(scope="module")
def result():
    a = sy.blob(8000, seed=1)
    return register_clouds(cloud_from_array(sy.blob(8000, seed=2), "m"), cloud_from_array(a, "m"), **KW)


@pytest.fixture()
def keys(tmp_path):
    if not crypto_available():
        pytest.skip("cryptography not installed")
    kid = generate_keypair(tmp_path / "k.pem", tmp_path / "k.pub")
    assert oct(os.stat(tmp_path / "k.pem").st_mode & 0o777) == "0o600"
    return tmp_path / "k.pem", tmp_path / "k.pub", kid


@needs_crypto
def test_sign_verify_round_trip_matches_the_contract_byte_for_byte(result, keys):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    priv, pub, kid = keys
    s = sign_result(result, priv)
    assert result["signature"] is None and validate_result(s) == []
    raw = load_public_key(pub)
    assert kid == key_id(raw) == hashlib.sha256(raw).hexdigest()[:16]
    assert set(s["signature"]) == {"alg", "key_id", "value"}
    assert s["signature"]["alg"] == "ed25519" and s["signature"]["key_id"] == kid
    sig = base64.b64decode(s["signature"]["value"], validate=True)
    assert len(sig) == 64 and base64.b64encode(sig).decode() == s["signature"]["value"]
    # independent check: rebuild the hash by hand from the documented contract
    body = {k: v for k, v in s.items() if k not in ("record_hash", "signature")}
    rh = hashlib.sha256(evidence.canonical(body)).hexdigest()
    assert rh == s["record_hash"] == result["record_hash"]               # signing doesn't change it
    Ed25519PublicKey.from_public_bytes(raw).verify(sig, bytes.fromhex(rh))
    assert verify_result(s, pub) is True
    # the Station's own verifier accepts it too (same format)
    meta = {"signing": {"alg": "ed25519", "key_id": kid, "public_key": base64.b64encode(raw).decode()}}
    assert evidence.verify_signature(rh, s["signature"], meta) is True


@needs_crypto
def test_tampering_is_detected(result, keys, tmp_path):
    priv, pub, _ = keys
    s = sign_result(result, priv)
    t = copy.deepcopy(s)
    t["measurements"]["rmse_m"] = 0.0                                     # edited, old record_hash kept
    assert verify_result(t, pub) is False and validate_result(t)
    t = seal(t)                                                           # edited AND re-hashed
    t["signature"] = s["signature"]
    assert verify_result(t, pub) is False
    t = copy.deepcopy(s)
    t["T_source_to_target"][0][3] += 1e-9
    assert verify_result(t, pub) is False
    t = copy.deepcopy(s)
    t["previous_audit_hash"] = "0" * 64
    assert verify_result(t, pub) is False
    other_kid = generate_keypair(tmp_path / "o.pem", tmp_path / "o.pub")
    with pytest.raises(SignatureError, match="names key"):
        verify_result(s, tmp_path / "o.pub")                              # signed by someone else
    forged = sign_result(result, tmp_path / "o.pem")
    forged["signature"]["key_id"] = keys[2]                               # relabel the key id
    assert other_kid != keys[2] and verify_result(forged, pub) is False
    hm = copy.deepcopy(s)
    hm["signature"]["alg"] = "hmac-sha256"
    with pytest.raises(SignatureError, match="ed25519 only"):
        verify_result(hm, pub)
    with pytest.raises(SignatureError, match="unsigned"):
        verify_result(result, pub)
    unsealed = dict(result, record_hash="0" * 64)
    with pytest.raises(SignatureError, match="seal"):
        sign_result(unsealed, priv)                                       # never signs a stale hash


@needs_crypto
def test_keys_are_only_read_from_the_given_path(tmp_path, keys):
    priv, _, _ = keys
    with pytest.raises(FileExistsError):
        generate_keypair(priv)                                            # never overwrites a key
    os.symlink(priv, tmp_path / "link.pem")
    sealed = seal({"a": 1})
    with pytest.raises(SignatureError, match="symlink"):
        sign_result(sealed, tmp_path / "link.pem")


def test_chain_two_results(result):
    assert result["seq"] == 1 and result["previous_audit_hash"] == GENESIS
    second = register_clouds(cloud_from_array(sy.blob(8000, seed=3), "m"), cloud_from_array(sy.blob(8000, seed=1), "m"),
                             previous_audit_hash=result["record_hash"], seq=2, **KW)
    assert validate_result(second) == []
    assert second["previous_audit_hash"] == result["record_hash"] and second["seq"] == 2
    edited = copy.deepcopy(result)
    edited["status"] = "review_required"                                  # planted: history rewritten
    assert record_hash(edited) != second["previous_audit_hash"]
