"""Tamper-evident inspection results: `gg-inspection-result/1`.

Each inspection, and each operator review, becomes one JSON line in <station>/results.jsonl:

  - The envelope follows the proposed `gg-spatial-result/1` contract (GG Spatial handoff, 2026-11-18): schema,
    request_id, result_id, operation, created_at, station_id, engine_version, model_id, model_hash, input_hashes,
    status, measurements, quality_flags, not_measured, review_status, provenance.
  - It is a separate schema on purpose. A 2D anomaly score is not a physical measurement, so it must never be read as a
    spatial result. `units` says so explicitly.
  - Records form a hash chain. `record_hash` = SHA-256 of the record's canonical JSON, excluding `record_hash` and
    `signature`. `previous_audit_hash` is the record_hash of the line before; the first line uses "genesis". Editing,
    deleting, inserting or reordering any line breaks verification from that point on.
  - Canonical JSON follows RFC 8785 (JCS): keys sorted, no whitespace, numbers in ECMAScript form. The phone app
    (mobile/core.js) produces byte-identical hashes, so either side can verify the other's logs.
  - Signatures: Ed25519 when the `cryptography` package is available, so anyone holding the public key in station.json
    can verify; otherwise HMAC-SHA256 with a station-local key, which only holders of that key can verify. The private
    key file is created with mode 0600 and never leaves the station.
  - A repeated request_id returns the existing record and writes nothing, so retries cannot duplicate results.

A hash proves which record and which inputs were logged. It does not prove the inspection verdict is correct.
"""
from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import json
import math
import os
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Dict, Iterator, List, Optional

SCHEMA = "gg-inspection-result/1"
ENGINE_VERSION = "vision-engine-station/0.2"
GENESIS = "genesis"
NOT_MEASURED_2D = ["physical_dimensions", "defect_type", "pose", "surface_deviation"]


# ------------------------------------------------------------------------------------------ canonical JSON ----
def _es_number(x) -> str:
    """ECMAScript Number::toString, as required by RFC 8785 (and produced by JS JSON.stringify)."""
    if isinstance(x, bool):
        raise TypeError("bool is not a number")
    if isinstance(x, int):
        return str(x)
    if not math.isfinite(x):
        raise ValueError("NaN/Infinity cannot be canonicalised")
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    t = Decimal(repr(abs(x))).normalize().as_tuple()          # Python repr = shortest round-trip digits, as JS
    digits = "".join(map(str, t.digits))
    k = len(digits)
    n = t.exponent + k                                          # value = 0.digits * 10^n
    if k <= n <= 21:
        s = digits + "0" * (n - k)
    elif 0 < n <= 21:
        s = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        s = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        s = digits[0] + ("." + digits[1:] if k > 1 else "") + "e" + ("+" if e >= 0 else "-") + str(abs(e))
    return sign + s


def canonical(obj) -> bytes:
    def enc(o) -> str:
        if o is None:
            return "null"
        if o is True:
            return "true"
        if o is False:
            return "false"
        if isinstance(o, (int, float)):
            return _es_number(o)
        if isinstance(o, str):
            return json.dumps(o, ensure_ascii=False)
        if isinstance(o, (list, tuple)):
            return "[" + ",".join(enc(v) for v in o) + "]"
        if isinstance(o, dict):
            keys = sorted(o, key=lambda k: k.encode("utf-16-be"))  # JCS sorts by UTF-16 code units
            return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + enc(o[k]) for k in keys) + "}"
        raise TypeError(f"cannot canonicalise {type(o).__name__}")
    return enc(obj).encode("utf-8")


def record_hash(rec: Dict) -> str:
    return hashlib.sha256(canonical({k: v for k, v in rec.items() if k not in ("record_hash", "signature")})).hexdigest()


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# ------------------------------------------------------------------------------------------ station identity ----
class StationIdentity:
    """station.json (public: station_id, signing algorithm, public key) + station.key (private, 0600)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        meta_p, key_p = self.root / "station.json", self.root / "station.key"
        if meta_p.exists():
            self.meta = json.loads(meta_p.read_text())
            self._key = key_p.read_bytes() if key_p.exists() else None
        else:
            self.meta, self._key = self._create(meta_p, key_p)

    @staticmethod
    def _create(meta_p: Path, key_p: Path):
        try:
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            sk = Ed25519PrivateKey.generate()
            key = sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
            pub = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
            signing = {"alg": "ed25519", "public_key": base64.b64encode(pub).decode()}
        except ImportError:
            key = os.urandom(32)
            signing = {"alg": "hmac-sha256", "public_key": None}
        signing["key_id"] = hashlib.sha256(key if signing["alg"] != "ed25519" else base64.b64decode(signing["public_key"])).hexdigest()[:16]
        meta = {"station_id": f"stn-{uuid.uuid4()}", "created_at": now_iso(), "signing": signing}
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(key_p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(key)
        meta_p.write_text(json.dumps(meta, indent=1))
        return meta, key

    @property
    def station_id(self) -> str:
        return self.meta["station_id"]

    def sign(self, rhash: str) -> Optional[Dict]:
        s = self.meta["signing"]
        if self._key is None:
            return None
        if s["alg"] == "ed25519":
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            sig = Ed25519PrivateKey.from_private_bytes(self._key).sign(bytes.fromhex(rhash))
        else:
            sig = hmac.new(self._key, bytes.fromhex(rhash), hashlib.sha256).digest()
        return {"alg": s["alg"], "key_id": s["key_id"], "value": base64.b64encode(sig).decode()}


def verify_signature(rhash: str, sig: Dict, station_meta: Dict, key: Optional[bytes] = None) -> bool:
    s = station_meta["signing"]
    if sig.get("alg") != s["alg"] or sig.get("key_id") != s["key_id"]:
        return False
    raw = base64.b64decode(sig["value"])
    if s["alg"] == "ed25519":
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        try:
            Ed25519PublicKey.from_public_bytes(base64.b64decode(s["public_key"])).verify(raw, bytes.fromhex(rhash))
            return True
        except InvalidSignature:
            return False
    if key is None:
        raise ValueError("HMAC signatures need the station key to verify")
    return hmac.compare_digest(raw, hmac.new(key, bytes.fromhex(rhash), hashlib.sha256).digest())


# ---------------------------------------------------------------------------------------------- result log ----
class ResultLog:
    """Append-only, hash-chained, signed JSON-lines log of results and reviews."""

    def __init__(self, path: Path, identity: Optional[StationIdentity]):
        self.path, self.identity = Path(path), identity
        self._last, self._seq, self._by_request, self._by_result = GENESIS, 0, {}, {}
        for rec in self.records():
            self._index(rec)

    def records(self) -> Iterator[Dict]:
        if self.path.exists():
            with open(self.path) as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)

    def _index(self, rec: Dict):
        self._last, self._seq = rec["record_hash"], rec["seq"]
        self._by_request[rec["request_id"]] = rec
        self._by_result[rec["result_id"]] = rec

    def get(self, result_id: str) -> Optional[Dict]:
        return self._by_result.get(result_id)

    def append(self, rec: Dict) -> Dict:
        """Fills seq, previous_audit_hash, record_hash and signature; idempotent on request_id."""
        if rec["request_id"] in self._by_request:
            return self._by_request[rec["request_id"]]
        rec = dict(rec, seq=self._seq + 1, previous_audit_hash=self._last)
        rec["record_hash"] = record_hash(rec)
        rec["signature"] = self.identity.sign(rec["record_hash"]) if self.identity else None
        line = json.dumps(rec, ensure_ascii=False, allow_nan=False)
        with open(self.path, "a") as f:
            f.write(line + "\n"); f.flush(); os.fsync(f.fileno())
        self._index(rec)
        return rec


def verify_export(export: Dict) -> Dict:
    """Verifies a phone export {"station": {...}, "records": [...]} (unsigned chain, signing alg "none")."""
    lines = [json.dumps(r) for r in export["records"]]
    return _verify_lines(lines, export.get("station"), None)


def verify_log(path: Path, station_meta: Optional[Dict] = None, key: Optional[bytes] = None) -> Dict:
    """Walks the chain. Returns {"ok", "records", "first_error": {"line", "reason"} | None}."""
    with open(path) as f:
        return _verify_lines(f, station_meta, key)


def _verify_lines(lines, station_meta: Optional[Dict], key: Optional[bytes]) -> Dict:
    prev, seq, seen, n = GENESIS, 0, set(), 0
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        n += 1
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            return {"ok": False, "records": n, "first_error": {"line": i, "reason": "not valid JSON"}}
        def bad(reason):
            return {"ok": False, "records": n, "first_error": {"line": i, "reason": reason}}
        if rec.get("schema") != SCHEMA:
            return bad(f"unknown schema {rec.get('schema')!r}")
        if rec.get("previous_audit_hash") != prev:
            return bad("chain broken: previous_audit_hash does not match the line before")
        if rec.get("seq") != seq + 1:
            return bad("sequence gap")
        if record_hash(rec) != rec.get("record_hash"):
            return bad("record content changed after it was written")
        if rec["request_id"] in seen:
            return bad("duplicate request_id")
        if station_meta is not None:
            if rec.get("station_id") != station_meta["station_id"]:
                return bad("record is from a different station")
            sig = rec.get("signature")
            if sig is None:
                if station_meta["signing"]["alg"] != "none":
                    return bad("unsigned record")
            elif not verify_signature(rec["record_hash"], sig, station_meta, key):
                return bad("signature does not verify")
        seen.add(rec["request_id"]); prev, seq = rec["record_hash"], rec["seq"]
    return {"ok": True, "records": n, "first_error": None}


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4()}"
