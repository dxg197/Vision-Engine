"""Hash chain and optional Ed25519 signatures for gg-spatial-result/1, signed EXACTLY like the
Station's evidence log (``vision_engine/evidence.py``, imported, not copied).

The contract (Diamond verifies exactly this; do not change it without changing Diamond):

  record_hash = evidence.record_hash(r): hex SHA-256 of evidence.canonical (RFC 8785 / JCS) of the
                record WITHOUT its "record_hash" and "signature" keys. No prefix.
  previous_audit_hash = the station's previous result's record_hash, or evidence.GENESIS
                ("genesis") for its first result; ``seq`` counts 1, 2, 3 ... per station.
  signature   = {"alg": "ed25519", "key_id": sha256(raw 32-byte public key)[:16],
                 "value": standard base64 of the 64-byte Ed25519 signature over
                 bytes.fromhex(record_hash)}, or null when unsigned. Spatial results are never
                 HMAC-signed (a verifier without the station key could not check them).

Signing needs the ``cryptography`` package. Keys are read only from a path the caller passes,
never generated or stored anywhere else, and a private key is never printed.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
from typing import Optional, Union

from .. import evidence
from .ingest import IngestError, read_regular_file

GENESIS = evidence.GENESIS
MAX_KEY_BYTES = 16 * 1024
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_KEY_ID = re.compile(r"^[0-9a-f]{16}$")


class SigningUnavailable(RuntimeError):
    """``cryptography`` is not installed, so a signature can be neither made nor checked."""


class SignatureError(ValueError):
    pass


def canonical_bytes(result: dict) -> bytes:
    """The exact bytes record_hash is taken over (RFC 8785, without record_hash and signature)."""
    return evidence.canonical({k: v for k, v in result.items() if k not in ("record_hash", "signature")})


def record_hash(result: dict) -> str:
    return evidence.record_hash(result)


def seal(result: dict) -> dict:
    """Return a copy with record_hash set (and any old signature dropped: it signed other bytes)."""
    out = dict(result)
    out["signature"] = None
    out["record_hash"] = record_hash(out)
    return out


def key_id(public_raw: bytes) -> str:
    if len(public_raw) != 32:
        raise SignatureError(f"an Ed25519 public key is 32 raw bytes, got {len(public_raw)}")
    return hashlib.sha256(public_raw).hexdigest()[:16]


def crypto_available() -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519  # noqa: F401
        return True
    except Exception:
        return False


def _crypto():
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except Exception:
        raise SigningUnavailable("Ed25519 signing needs the 'cryptography' package; it is not installed") from None
    return serialization, ed25519


def _raw_public(pub) -> bytes:
    serialization, _ = _crypto()
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def load_private_key(path):
    """PEM PKCS#8 (unencrypted) or a raw 32-byte seed file. The key never leaves this process."""
    serialization, ed25519 = _crypto()
    try:
        data = read_regular_file(path, MAX_KEY_BYTES)
    except IngestError as e:
        raise SignatureError(f"signing key refused: {e}") from None
    if len(data) == 32:
        return ed25519.Ed25519PrivateKey.from_private_bytes(data)
    try:
        key = serialization.load_pem_private_key(data, password=None)
    except Exception:
        raise SignatureError("signing key is neither an unencrypted PEM PKCS#8 key nor a 32-byte raw seed") from None
    if not isinstance(key, ed25519.Ed25519PrivateKey):
        raise SignatureError("signing key is not an Ed25519 key")
    return key


def load_public_key(source: Union[str, bytes, os.PathLike]) -> bytes:
    """Return the raw 32-byte public key from raw bytes, a path to a PEM SubjectPublicKeyInfo file,
    a raw 32-byte file, or a file holding 64 hex characters."""
    if isinstance(source, bytes) and len(source) == 32:
        return source
    data = read_regular_file(source, MAX_KEY_BYTES)
    if len(data) == 32:
        return data
    txt = data.strip()
    if re.fullmatch(rb"[0-9a-fA-F]{64}", txt):
        return binascii.unhexlify(txt)
    serialization, ed25519 = _crypto()
    try:
        pub = serialization.load_pem_public_key(data)
    except Exception:
        raise SignatureError("public key is not PEM, 32 raw bytes or 64 hex characters") from None
    if not isinstance(pub, ed25519.Ed25519PublicKey):
        raise SignatureError("public key is not an Ed25519 key")
    return _raw_public(pub)


def generate_keypair(private_path, public_path=None) -> str:
    """Write a NEW Ed25519 key to ``private_path`` (PEM PKCS#8, mode 0600, refuses to overwrite) and,
    if given, the raw public key as hex to ``public_path``. Returns the key_id only."""
    serialization, ed25519 = _crypto()
    key = ed25519.Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    fd = os.open(os.fspath(private_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    raw = _raw_public(key.public_key())
    if public_path is not None:
        fd = os.open(os.fspath(public_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
        with os.fdopen(fd, "w") as f:
            f.write(raw.hex() + "\n")
    return key_id(raw)


def sign_result(result: dict, private_key_path) -> dict:
    """Return a copy of a SEALED result with its signature set. The signature is over the 32 bytes
    of record_hash, which excludes the signature itself, so signing never changes record_hash."""
    rh = result.get("record_hash")
    if not isinstance(rh, str) or not _HEX64.match(rh) or rh != record_hash(result):
        raise SignatureError("record_hash is missing or does not match the record; seal it before signing")
    key = load_private_key(private_key_path)
    raw_pub = _raw_public(key.public_key())
    out = dict(result)
    out["signature"] = {"alg": "ed25519", "key_id": key_id(raw_pub),
                        "value": base64.b64encode(key.sign(bytes.fromhex(rh))).decode("ascii")}
    return out


def parse_signature(sig):
    """(key_id, 64 raw signature bytes) from a signature object, or SignatureError."""
    if not isinstance(sig, dict) or set(sig) != {"alg", "key_id", "value"}:
        raise SignatureError('signature must be {"alg", "key_id", "value"}')
    if sig["alg"] != "ed25519":
        raise SignatureError(f"signature alg {sig['alg']!r} is not accepted (ed25519 only)")
    if not isinstance(sig["key_id"], str) or not _KEY_ID.match(sig["key_id"]):
        raise SignatureError("signature key_id is not 16 lowercase hex characters")
    try:
        raw = base64.b64decode(sig["value"], validate=True)
    except (binascii.Error, TypeError, ValueError):
        raise SignatureError("signature value is not standard base64") from None
    if len(raw) != 64:
        raise SignatureError("signature value is not 64 bytes")
    return sig["key_id"], raw


def verify_result(result: dict, public_key: Union[str, bytes, os.PathLike]) -> bool:
    """True only if record_hash matches the record AND the signature by exactly this key verifies
    over it. Raises SignatureError when unsigned, malformed, or naming a different key."""
    _, ed25519 = _crypto()
    sig = result.get("signature")
    if sig is None:
        raise SignatureError("result is unsigned")
    kid, raw_sig = parse_signature(sig)
    raw_pub = load_public_key(public_key)
    if kid != key_id(raw_pub):
        raise SignatureError(f"signature names key {kid}, not this key ({key_id(raw_pub)})")
    rh = result.get("record_hash")
    if not isinstance(rh, str) or not _HEX64.match(rh) or rh != record_hash(result):
        return False
    try:
        ed25519.Ed25519PublicKey.from_public_bytes(raw_pub).verify(raw_sig, bytes.fromhex(rh))
        return True
    except Exception:
        return False


def signature_key_id(result: dict) -> Optional[str]:
    sig = result.get("signature")
    return parse_signature(sig)[0] if sig else None
