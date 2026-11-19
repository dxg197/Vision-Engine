"""Spatial results signed with an Inspection Station's OWN identity, chained in the Station folder.

    <root>/station.json            the Station's public identity (station_id, signing {alg, public_key, key_id})
    <root>/station.key             its private key (0600), created by the Station, never by this module
    <root>/spatial_results.jsonl   gg-spatial-result/1 records only, one per line: a SEPARATE chain from
                                   results.jsonl (seq 1, 2, 3 ..., previous_audit_hash "genesis" then the
                                   previous spatial record_hash)
    <root>/spatial_results.jsonl.lock   flock target; serialises appends across processes

Rules:
  * The identity is read, never created. A missing station.json or station.key is an error that says
    how to create one (``station-init``, or the Inspection Station itself).
  * Only an ``ed25519`` Station signs spatial results. An ``hmac-sha256`` Station is refused: Diamond
    verifies with the public key and cannot check an HMAC.
  * Every append re-reads and re-verifies the whole chain UNDER the file lock (no per-process cache),
    then re-chains, re-seals and signs the record, checks the signature against station.json, and
    appends one line with O_APPEND + fsync. A request_id already in the log returns the stored record
    and writes nothing.
  * Only gg-spatial-result/1 lines are accepted in this log; an inspection record replayed into it
    fails verification.
"""
from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from .. import evidence
from .result import SCHEMA_ID, ResultError, validate_result
from .signing import GENESIS, SignatureError, SigningUnavailable, crypto_available, seal, sign_result

LOG_NAME = "spatial_results.jsonl"
LOCK_NAME = LOG_NAME + ".lock"
MAX_META_BYTES = 64 * 1024


class StationIdentityError(ValueError):
    """The Station folder has no usable identity for signing spatial results."""


def _how_to_create(root) -> str:
    return (f"create it explicitly with `python3 -m vision_engine.spatial station-init --station-root {root}` "
            "(or run the Inspection Station there once); spatial results never create an identity")


def _regular(p: Path, what: str) -> None:
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        raise
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise StationIdentityError(f"{what} {p} is not a regular file (symlinks are refused)")


def load_station_meta(root) -> Dict:
    """Read and check <root>/station.json. Never creates anything."""
    root = Path(root)
    meta_p = root / "station.json"
    try:
        _regular(meta_p, "station.json")
    except FileNotFoundError:
        raise StationIdentityError(f"no Station identity in {root}: station.json is missing; "
                                   + _how_to_create(root)) from None
    if os.path.getsize(meta_p) > MAX_META_BYTES:
        raise StationIdentityError(f"{meta_p} is too large to be a station.json")
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise StationIdentityError(f"{meta_p} is not valid JSON: {e}") from None
    if not isinstance(meta, dict) or not isinstance(meta.get("station_id"), str) or not meta["station_id"]:
        raise StationIdentityError(f"{meta_p} has no station_id")
    s = meta.get("signing")
    if not isinstance(s, dict):
        raise StationIdentityError(f"{meta_p} has no signing section")
    alg = s.get("alg")
    if alg == "hmac-sha256":
        raise StationIdentityError(
            f"Station {meta['station_id']} signs with hmac-sha256 (its identity was created without the "
            "'cryptography' package). Diamond can't verify HMAC signatures, so this Station cannot sign spatial "
            "results. Use a Station folder whose identity is ed25519.")
    if alg != "ed25519":
        raise StationIdentityError(f"Station signing alg {alg!r} is not accepted for spatial results (ed25519 only)")
    try:
        pub = base64.b64decode(s.get("public_key") or "", validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise StationIdentityError(f"{meta_p}: public_key is not standard base64") from None
    if len(pub) != 32:
        raise StationIdentityError(f"{meta_p}: public_key is not a 32-byte Ed25519 key")
    if s.get("key_id") != hashlib.sha256(pub).hexdigest()[:16]:
        raise StationIdentityError(f"{meta_p}: key_id does not match public_key")
    return meta


def station_key_info(root) -> Dict:
    """What the owner pins in Diamond. Public material only."""
    meta = load_station_meta(root)
    s = meta["signing"]
    return {"station_id": meta["station_id"], "alg": s["alg"], "key_id": s["key_id"], "public_key": s["public_key"]}


def init_station(root) -> Dict:
    """Explicitly create a NEW ed25519 Station identity in an empty-of-identity folder."""
    root = Path(root)
    for name in ("station.json", "station.key"):
        if os.path.lexists(root / name):
            raise StationIdentityError(f"{root / name} already exists; refusing to create a second identity")
    if not crypto_available():
        raise SigningUnavailable("creating an ed25519 Station identity needs the 'cryptography' package; without it "
                                 "the Station would fall back to hmac-sha256, which Diamond can't verify")
    ident = evidence.StationIdentity(root)          # creates station.json + station.key (0600)
    if ident.meta["signing"]["alg"] != "ed25519":  # pragma: no cover - crypto checked above
        raise StationIdentityError("the new identity is not ed25519")
    return station_key_info(root)


# --------------------------------------------------------------------------------------------- verify ----
def _verify_lines(lines: Iterable[str], meta: Dict) -> Tuple[Dict, Dict[str, Dict], str, int]:
    """Returns (report, by_request, last_hash, last_seq). report = {"ok", "records", "first_error"}."""
    prev, seq, n, by_request = GENESIS, 0, 0, {}
    for i, line in enumerate(lines, 1):
        def bad(reason):
            return ({"ok": False, "records": n, "first_error": {"line": i, "reason": reason}}, by_request, prev, seq)
        if not line.endswith("\n"):
            n += 1
            return bad("incomplete last line (no newline): a write was interrupted")
        if not line.strip():
            return bad("blank line")
        n += 1
        try:
            rec = json.loads(line)
        except ValueError:
            return bad("not valid JSON")
        if not isinstance(rec, dict) or rec.get("schema") != SCHEMA_ID:
            return bad(f"not a {SCHEMA_ID} record (schema {rec.get('schema') if isinstance(rec, dict) else None!r})")
        errs = validate_result(rec)
        if errs:
            return bad("invalid record: " + "; ".join(errs[:3]))
        if rec["seq"] != seq + 1:
            return bad(f"sequence gap: seq {rec['seq']}, expected {seq + 1}")
        if rec["previous_audit_hash"] != prev:
            return bad("chain broken: previous_audit_hash does not match the line before")
        if rec["station_id"] != meta["station_id"]:
            return bad(f"record is from station {rec['station_id']!r}, not {meta['station_id']!r}")
        if rec.get("signature") is None:
            return bad("unsigned record")
        if not evidence.verify_signature(rec["record_hash"], rec["signature"], meta):
            return bad("signature does not verify against station.json")
        if rec["request_id"] in by_request:
            return bad("duplicate request_id")
        by_request[rec["request_id"]] = rec
        prev, seq = rec["record_hash"], rec["seq"]
    return {"ok": True, "records": n, "first_error": None}, by_request, prev, seq


def _read_lines(path: Path):
    if not path.exists():
        return []
    _regular(path, LOG_NAME)
    with open(path, encoding="utf-8", newline="") as f:
        return f.readlines()


def verify_spatial_log(root) -> Dict:
    """Walk <root>/spatial_results.jsonl: schema, chain and signature against station.json."""
    if not crypto_available():
        raise SigningUnavailable("verifying Ed25519 signatures needs the 'cryptography' package")
    root = Path(root)
    meta = load_station_meta(root)
    try:
        lock = _locked(root)
        lock.__enter__()
    except OSError:                       # a read-only copy of the folder: verify without the lock
        lock = None
    try:
        report = _verify_lines(_read_lines(root / LOG_NAME), meta)[0]
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)
    report["station_id"] = meta["station_id"]
    return report


# --------------------------------------------------------------------------------------------- append ----
@contextlib.contextmanager
def _locked(root: Path):
    fd = os.open(root / LOCK_NAME, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        try:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
            unlock = lambda: fcntl.flock(fd, fcntl.LOCK_UN)  # noqa: E731
        except ImportError:                                   # Windows
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            unlock = lambda: (os.lseek(fd, 0, 0), msvcrt.locking(fd, msvcrt.LK_UNLCK, 1))  # noqa: E731
        try:
            yield
        finally:
            unlock()
    finally:
        os.close(fd)


class SpatialStationLog:
    """Appends gg-spatial-result/1 records to <root>/spatial_results.jsonl, signed by the Station's key."""

    def __init__(self, root):
        self.root = Path(root)
        if not self.root.is_dir():
            raise StationIdentityError(f"Station folder {self.root} does not exist; " + _how_to_create(self.root))
        self.meta = load_station_meta(self.root)
        self.key_path = self.root / "station.key"
        try:
            _regular(self.key_path, "station.key")
        except FileNotFoundError:
            raise StationIdentityError(
                f"{self.key_path} is missing: this folder holds only the public identity of station "
                f"{self.meta['station_id']}, so it cannot sign. Spatial results are never written unsigned "
                "into a Station's chain.") from None
        if not crypto_available():
            raise SigningUnavailable("signing with the Station's ed25519 key needs the 'cryptography' package")
        self.path = self.root / LOG_NAME

    @property
    def station_id(self) -> str:
        return self.meta["station_id"]

    def _state(self):
        report, by_request, last, seq = _verify_lines(_read_lines(self.path), self.meta)
        if not report["ok"]:
            e = report["first_error"]
            raise ResultError(f"{self.path} fails verification at line {e['line']} ({e['reason']}); "
                              "refusing to append to a broken chain")
        return by_request, last, seq

    def find(self, request_id: str) -> Optional[Dict]:
        with _locked(self.root):
            return self._state()[0].get(request_id)

    def append(self, result: Dict) -> Tuple[Dict, bool]:
        """Chain, seal, sign and append ``result``. Returns (record, created). A request_id already in
        the log returns (stored record, False) and writes nothing."""
        if result.get("schema") != SCHEMA_ID:
            raise ResultError(f"only {SCHEMA_ID} records go into {LOG_NAME}")
        if result.get("station_id") != self.station_id:
            raise ResultError(f"result is for station {result.get('station_id')!r}, not {self.station_id!r}")
        with _locked(self.root):
            by_request, last, seq = self._state()
            existing = by_request.get(result.get("request_id"))
            if existing is not None:
                return existing, False
            rec = seal(dict(result, seq=seq + 1, previous_audit_hash=last))
            rec = sign_result(rec, self.key_path)
            sig = rec["signature"]
            if sig is None or sig["key_id"] != self.meta["signing"]["key_id"]:
                raise SignatureError("station.key does not match the public key in station.json; refusing to sign")
            if not evidence.verify_signature(rec["record_hash"], sig, self.meta):
                raise SignatureError("the new signature does not verify against station.json (bug)")
            errs = validate_result(rec)
            if errs:
                raise ResultError("refusing to append an invalid result: " + "; ".join(errs))
            line = json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            created = not self.path.exists()
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o644)
            try:
                data = line.encode("utf-8")
                while data:
                    data = data[os.write(fd, data):]
                os.fsync(fd)
            finally:
                os.close(fd)
            if created and hasattr(os, "O_DIRECTORY"):
                dfd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            return rec, True
