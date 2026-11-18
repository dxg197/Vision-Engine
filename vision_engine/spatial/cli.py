"""python3 -m vision_engine.spatial {register,compare,validate,keygen}

Exit codes: 0 = a valid result was produced (its "status" may still be an abstention; it is
printed on stderr), 1 = validate found the record invalid / signature bad, 2 = refused (bad input,
units, file, transform, key, or arguments).
"""
from __future__ import annotations

import argparse
import sys

from .geometry import TransformError
from .ingest import UNIT_TO_METERS, IngestError, load_cloud
from .open3d_backend import BackendUnavailable
from .registration import RegistrationParams
from .result import ResultError, chain_from, load_result, to_json, validate_result, write_result
from .signing import GENESIS, SignatureError, SigningUnavailable, generate_keypair, verify_result

UNITS = sorted(UNIT_TO_METERS)


def _add_common(sp):
    sp.add_argument("--source", required=True, help="scan to align (PLY/PCD/XYZ)")
    sp.add_argument("--source-units", required=True, choices=UNITS, help="units the SOURCE file is in (declared)")
    sp.add_argument("--target", required=True, help="reference cloud (PLY/PCD/XYZ)")
    sp.add_argument("--target-units", required=True, choices=UNITS, help="units the TARGET file is in (declared)")
    sp.add_argument("--source-frame", required=True)
    sp.add_argument("--target-frame", required=True)
    sp.add_argument("--station-id", required=True)
    sp.add_argument("--sku-id")
    sp.add_argument("--part-id")
    sp.add_argument("--calibration-id")
    sp.add_argument("--request-id")
    sp.add_argument("--out", help="write the result here (a new file; never overwritten). Default: stdout")
    sp.add_argument("--sign-key", help="Ed25519 private key file (PEM PKCS#8 or 32-byte seed) to sign with")
    sp.add_argument("--previous", help="previous result of this station: its record_hash is chained in, seq = its seq + 1")
    sp.add_argument("--voxel-size-m", type=float, help="fixed voxel size in meters (default: automatic)")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--icp", default="both", choices=["both", "point_to_point", "point_to_plane"])
    sp.add_argument("--backend", default="numpy", choices=["numpy", "open3d"],
                    help="open3d only if installed; requesting it without open3d is a refusal")
    sp.add_argument("--max-points", type=int, default=5_000_000)
    sp.add_argument("--max-mb", type=float, default=512.0, help="largest input file accepted, MiB")


def _params(a) -> RegistrationParams:
    return RegistrationParams(voxel_size_m=a.voxel_size_m, seed=a.seed, icp_method=a.icp, backend=a.backend)


def _load(a):
    mb = int(a.max_mb * 1024 * 1024)
    src = load_cloud(a.source, a.source_units, max_bytes=mb, max_points=a.max_points)
    tgt = load_cloud(a.target, a.target_units, max_bytes=mb, max_points=a.max_points)
    return src, tgt


def _emit(res, out):
    if out:
        write_result(res, out)
    else:
        sys.stdout.write(to_json(res))
    flags = ", ".join(res["quality_flags"]) or "none"
    reason = res["measurements"].get("abstain_reason")
    sys.stderr.write(f"status: {res['status']} (review_status: {res['review_status']}); flags: {flags}"
                     + (f"; {reason}" if reason else "") + "\n")


def _cmd_register(a, compare=False):
    from .pipeline import compare_reference, register_clouds
    src, tgt = _load(a)
    prev, seq = chain_from(a.previous, a.station_id) if a.previous else (GENESIS, 1)
    kw = dict(station_id=a.station_id, source_frame=a.source_frame, target_frame=a.target_frame, params=_params(a),
              sku_id=a.sku_id, part_id=a.part_id, calibration_id=a.calibration_id, request_id=a.request_id,
              previous_audit_hash=prev, seq=seq, sign_key=a.sign_key)
    if compare:
        tr = load_result(a.transform) if a.transform else None
        res, _ = compare_reference(src, tgt, transform_result=tr, **kw)
    else:
        res = register_clouds(src, tgt, **kw)
    _emit(res, a.out)
    return 0


def _cmd_validate(a):
    res = load_result(a.result)
    errs = validate_result(res)
    if errs:
        for e in errs:
            sys.stderr.write(f"invalid: {e}\n")
        return 1
    if a.public_key:
        if res.get("signature") is None:
            sys.stderr.write("invalid: result is unsigned but a public key was given\n")
            return 1
        try:
            good = verify_result(res, a.public_key)
        except SignatureError as e:
            sys.stderr.write(f"invalid: {e}\n")
            return 1
        if not good:
            sys.stderr.write("invalid: signature does not verify (the record was changed or signed by another key)\n")
            return 1
        sys.stderr.write("signature: ok\n")
    elif a.require_signature:
        sys.stderr.write("invalid: --require-signature needs --public-key\n")
        return 1
    sys.stderr.write(f"valid: {res['schema']} {res['result_id']} status={res['status']}\n")
    return 0


def _cmd_keygen(a):
    kid = generate_keypair(a.out, a.public_out)
    sys.stderr.write(f"wrote a new Ed25519 private key to {a.out} (mode 0600); key_id {kid}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python3 -m vision_engine.spatial",
                                 description="Classical, deterministic 3D registration (gg-spatial-result/1).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="align a source cloud to a target cloud")
    _add_common(r)
    c = sub.add_parser("compare", help="align (or reuse a transform) then unsigned distance to the reference")
    _add_common(c)
    c.add_argument("--transform", help="a prior register result for these same files/frames to reuse")
    v = sub.add_parser("validate", help="schema + semantic check of a result file [+ signature]")
    v.add_argument("result")
    v.add_argument("--public-key", help="Ed25519 public key (PEM, 32 raw bytes or 64 hex)")
    v.add_argument("--require-signature", action="store_true")
    k = sub.add_parser("keygen", help="write a NEW Ed25519 signing key to a path you choose")
    k.add_argument("--out", required=True)
    k.add_argument("--public-out")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "register":
            return _cmd_register(a)
        if a.cmd == "compare":
            return _cmd_register(a, compare=True)
        if a.cmd == "validate":
            return _cmd_validate(a)
        if a.cmd == "keygen":
            return _cmd_keygen(a)
    except (IngestError, ResultError, TransformError, SignatureError, SigningUnavailable, BackendUnavailable,
            ValueError, FileExistsError) as e:
        sys.stderr.write(f"refused: {e}\n")
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
