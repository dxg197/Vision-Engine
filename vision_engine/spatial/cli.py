"""python3 -m vision_engine.spatial {register,compare,validate,keygen,station-init,station-key,verify-log}

``--station-root DIR`` (register/compare) signs with that Inspection Station's own identity and appends
to DIR/spatial_results.jsonl (see station_log.py); it replaces --station-id/--sign-key/--previous.

Exit codes: 0 = a valid result was produced (its "status" may still be an abstention; it is
printed on stderr), 1 = validate found the record invalid / signature bad, 2 = refused (bad input,
units, file, transform, key, or arguments).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .geometry import TransformError
from .ingest import UNIT_TO_METERS, IngestError, load_cloud
from .open3d_backend import BackendUnavailable
from .registration import RegistrationParams
from .result import ResultError, chain_from, load_result, to_json, validate_result, write_result
from .signing import GENESIS, SignatureError, SigningUnavailable, generate_keypair, verify_result
from .station_log import (SpatialStationLog, StationIdentityError, init_station, station_key_info,
                          verify_spatial_log)

UNITS = sorted(UNIT_TO_METERS)


def _add_common(sp):
    sp.add_argument("--source", required=True, help="scan to align (PLY/PCD/XYZ)")
    sp.add_argument("--source-units", required=True, choices=UNITS, help="units the SOURCE file is in (declared)")
    sp.add_argument("--target", required=True, help="reference cloud (PLY/PCD/XYZ)")
    sp.add_argument("--target-units", required=True, choices=UNITS, help="units the TARGET file is in (declared)")
    sp.add_argument("--source-frame", required=True)
    sp.add_argument("--target-frame", required=True)
    sp.add_argument("--station-id", help="station id for a result signed with --sign-key (or unsigned)")
    sp.add_argument("--station-root", help="Inspection Station folder: sign with ITS identity and append to "
                                           "spatial_results.jsonl there (excludes --station-id/--sign-key/--previous)")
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


def _out_matches(out, rec) -> bool:
    """True if ``out`` already holds exactly this record (an idempotent retry); False if it is absent."""
    if not out or not os.path.lexists(out):
        return False
    try:
        return load_result(out).get("record_hash") == rec["record_hash"]
    except ResultError:
        return False


def _cmd_register(a, compare=False):
    from .pipeline import compare_reference, register_clouds
    log = None
    if a.station_root:
        log = SpatialStationLog(a.station_root)
        if a.request_id:
            existing = log.find(a.request_id)
            if existing is not None:
                return _emit_logged(existing, a.out, created=False)
        if a.out and os.path.lexists(a.out):
            raise FileExistsError(f"--out {a.out} already exists (results are never overwritten)")
        station_id, prev, seq, sign_key = log.station_id, GENESIS, 1, None
    else:
        station_id, sign_key = a.station_id, a.sign_key
        prev, seq = chain_from(a.previous, station_id) if a.previous else (GENESIS, 1)
    src, tgt = _load(a)
    kw = dict(station_id=station_id, source_frame=a.source_frame, target_frame=a.target_frame, params=_params(a),
              sku_id=a.sku_id, part_id=a.part_id, calibration_id=a.calibration_id, request_id=a.request_id,
              previous_audit_hash=prev, seq=seq, sign_key=sign_key)
    if compare:
        tr = load_result(a.transform) if a.transform else None
        res, _ = compare_reference(src, tgt, transform_result=tr, **kw)
    else:
        res = register_clouds(src, tgt, **kw)
    if log is not None:
        rec, created = log.append(res)          # re-chained, sealed and signed under the file lock
        return _emit_logged(rec, a.out, created)
    _emit(res, a.out)
    return 0


def _emit_logged(rec, out, created):
    if created or not _out_matches(out, rec):
        _emit(rec, out)
    else:
        _emit(rec, None)
    where = f"seq {rec['seq']} in {rec['station_id']}'s spatial_results.jsonl"
    sys.stderr.write(("appended as " if created else
                      f"request_id {rec['request_id']} was already recorded; nothing written to the log. ")
                     + where + "\n")
    return 0


def _cmd_station_init(a):
    info = init_station(a.station_root)
    sys.stdout.write(json.dumps(info, indent=1) + "\n")
    sys.stderr.write(f"created a new ed25519 Station identity in {a.station_root} (station.key mode 0600)\n")
    return 0


def _cmd_station_key(a):
    info = station_key_info(a.station_root)
    sys.stdout.write(json.dumps(info, indent=1) + "\n")
    sys.stderr.write("pin it in Diamond with:\n  gg-llm inspection spatial-trust "
                     f"{info['station_id']} --key {info['public_key']}\n")
    return 0


def _cmd_verify_log(a):
    rep = verify_spatial_log(a.station_root)
    sys.stdout.write(json.dumps(rep, indent=1) + "\n")
    if rep["ok"]:
        sys.stderr.write(f"spatial_results.jsonl: ok, {rep['records']} record(s), station {rep['station_id']}\n")
        return 0
    e = rep["first_error"]
    sys.stderr.write(f"invalid: line {e['line']}: {e['reason']}\n")
    return 1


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
    si = sub.add_parser("station-init", help="create a NEW ed25519 Station identity in a folder that has none")
    si.add_argument("--station-root", required=True)
    sk = sub.add_parser("station-key", help="print the Station's public key (station_id, key_id, base64) for Diamond")
    sk.add_argument("--station-root", required=True)
    vl = sub.add_parser("verify-log", help="check the Station's spatial_results.jsonl: schema, chain, signatures")
    vl.add_argument("--station-root", required=True)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd in ("register", "compare"):
        if a.station_root:
            clash = [f for f, v in (("--station-id", a.station_id), ("--sign-key", a.sign_key),
                                    ("--previous", a.previous)) if v]
            if clash:
                ap.error(f"--station-root cannot be combined with {', '.join(clash)}: the Station's own "
                         "identity, key and chain are used")
        elif not a.station_id:
            ap.error("one of --station-id or --station-root is required")
    try:
        if a.cmd == "register":
            return _cmd_register(a)
        if a.cmd == "compare":
            return _cmd_register(a, compare=True)
        if a.cmd == "validate":
            return _cmd_validate(a)
        if a.cmd == "keygen":
            return _cmd_keygen(a)
        if a.cmd == "station-init":
            return _cmd_station_init(a)
        if a.cmd == "station-key":
            return _cmd_station_key(a)
        if a.cmd == "verify-log":
            return _cmd_verify_log(a)
    except (IngestError, ResultError, TransformError, SignatureError, SigningUnavailable, BackendUnavailable,
            StationIdentityError, ValueError, FileExistsError, OSError) as e:
        sys.stderr.write(f"refused: {e}\n")
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
