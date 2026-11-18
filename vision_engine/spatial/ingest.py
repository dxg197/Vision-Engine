"""Point-cloud ingest: PLY (ascii, binary_little_endian), PCD (ascii), XYZ text.

Rules (handoff section 4 step 1, section 7):
  * units are DECLARED by the caller (m / mm / cm / in) and converted explicitly to meters. They are
    never inferred from the data, and a wrong declaration is never "fixed" here.
  * the file must be a regular file reached without following a symlink (O_NOFOLLOW + fstat), no
    larger than ``max_bytes``, with at most ``max_points`` points, all finite.
  * the sha256 is taken over the exact bytes that were parsed (read once from the opened fd, so the
    hash and the points can't come from two different versions of the file).
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

UNIT_TO_METERS = {"m": 1.0, "mm": 0.001, "cm": 0.01, "in": 0.0254}
DEFAULT_MAX_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_POINTS = 5_000_000
FORMATS = ("ply", "pcd", "xyz")


class IngestError(ValueError):
    """The input was refused. The message says which rule refused it."""


@dataclass
class Cloud:
    points: np.ndarray                     # (N, 3) float64, METERS
    normals: Optional[np.ndarray]          # (N, 3) unit normals from the file, or None
    sha256: str                            # "sha256:<hex>" of the file bytes (or the array, see from_array)
    units_declared: str                    # what the caller said the file is in
    source_uri: str                        # basename only; the hash identifies the content
    fmt: str
    notes: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(len(self.points))


def unit_scale(units: str) -> float:
    if units not in UNIT_TO_METERS:
        raise IngestError(f"units must be declared as one of {sorted(UNIT_TO_METERS)}; got {units!r}. "
                          "Units are never inferred.")
    return UNIT_TO_METERS[units]


def read_regular_file(path, max_bytes: int) -> bytes:
    """Read a regular, non-symlink file of at most max_bytes. Raises IngestError otherwise."""
    p = os.fspath(path)
    try:
        st = os.lstat(p)
    except OSError as e:
        raise IngestError(f"cannot stat {os.path.basename(p)!r}: {e.strerror}") from None
    if stat.S_ISLNK(st.st_mode):
        raise IngestError(f"{os.path.basename(p)!r} is a symlink; refused (pass the real file)")
    if not stat.S_ISREG(st.st_mode):
        raise IngestError(f"{os.path.basename(p)!r} is not a regular file; refused")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(p, flags)
    except OSError as e:
        raise IngestError(f"cannot open {os.path.basename(p)!r}: {e.strerror}") from None
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise IngestError(f"{os.path.basename(p)!r} is not a regular file; refused")
        if fst.st_size > max_bytes:
            raise IngestError(f"{os.path.basename(p)!r} is {fst.st_size} bytes; the limit is {max_bytes}")
        chunks, total = [], 0
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            total += len(b)
            if total > max_bytes:
                raise IngestError(f"{os.path.basename(p)!r} grew past the {max_bytes}-byte limit while reading")
            chunks.append(b)
    finally:
        os.close(fd)
    return b"".join(chunks)


def _detect_format(path: str, fmt: Optional[str]) -> str:
    if fmt:
        if fmt not in FORMATS:
            raise IngestError(f"format must be one of {FORMATS}, got {fmt!r}")
        return fmt
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext in FORMATS:
        return ext
    raise IngestError(f"cannot tell the format of {os.path.basename(path)!r} from its extension; "
                      f"use .ply / .pcd / .xyz or pass fmt=")


# ---------------------------------------------------------------- PLY

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def _split_header(data: bytes, end_marker: bytes, max_header: int = 64 * 1024) -> Tuple[List[str], int]:
    head = data[:max_header]
    m = re.search(rb"(?:^|\n)" + re.escape(end_marker) + rb"[ \t]*\r?\n", head)
    if not m:
        raise IngestError(f"no {end_marker.decode()!r} line in the first {max_header} bytes")
    try:
        text = head[:m.start()].decode("ascii")
    except UnicodeDecodeError:
        raise IngestError("header is not ASCII") from None
    return [ln.strip() for ln in text.splitlines()], m.end()


def _parse_ply(data: bytes) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if not data.startswith(b"ply"):
        raise IngestError("not a PLY file (missing 'ply' magic)")
    lines, body = _split_header(data, b"end_header")
    fmt = None
    elements: List[dict] = []
    for ln in lines[1:]:
        if not ln or ln.startswith(("comment", "obj_info")):
            continue
        tok = ln.split()
        if tok[0] == "format":
            if len(tok) != 3:
                raise IngestError(f"bad PLY format line: {ln!r}")
            fmt = tok[1]
        elif tok[0] == "element":
            if len(tok) != 3 or not tok[2].isdigit():
                raise IngestError(f"bad PLY element line: {ln!r}")
            elements.append({"name": tok[1], "count": int(tok[2]), "props": []})
        elif tok[0] == "property":
            if not elements:
                raise IngestError("PLY property before any element")
            if tok[1] == "list":
                elements[-1]["props"].append(("list", tok[-1]))
            else:
                if len(tok) != 3 or tok[1] not in _PLY_TYPES:
                    raise IngestError(f"unsupported PLY property: {ln!r}")
                elements[-1]["props"].append((tok[1], tok[2]))
        else:
            raise IngestError(f"unexpected PLY header line: {ln!r}")
    if fmt not in ("ascii", "binary_little_endian"):
        raise IngestError(f"PLY format {fmt!r} is not supported (ascii and binary_little_endian only)")
    if not elements or elements[0]["name"] != "vertex":
        raise IngestError("PLY 'vertex' must be the first element")
    vert = elements[0]
    names = [n for _, n in vert["props"]]
    if any(t == "list" for t, _ in vert["props"]):
        raise IngestError("list properties on 'vertex' are not supported")
    if len(set(names)) != len(names):
        raise IngestError("duplicate PLY vertex property names")
    for need in ("x", "y", "z"):
        if need not in names:
            raise IngestError(f"PLY vertex has no {need!r} property")
    n = vert["count"]
    if fmt == "binary_little_endian":
        dt = np.dtype([(nm, "<" + _PLY_TYPES[t]) for t, nm in vert["props"]])
        need_bytes = n * dt.itemsize
        if len(data) - body < need_bytes:
            raise IngestError(f"PLY body is truncated: {len(data) - body} bytes for {n} vertices "
                              f"of {dt.itemsize} bytes")
        rec = np.frombuffer(data, dtype=dt, count=n, offset=body)
        cols = {nm: rec[nm].astype(np.float64) for nm in names}
    else:
        text = data[body:].decode("ascii", errors="strict") if n else ""
        rows = [ln for ln in text.splitlines() if ln.strip()][:n]
        if len(rows) < n:
            raise IngestError(f"PLY body has {len(rows)} vertex lines; header says {n}")
        cols_arr = _parse_rows(rows, len(names), "PLY vertex")
        cols = {nm: cols_arr[:, i] for i, nm in enumerate(names)}
    pts = np.stack([cols["x"], cols["y"], cols["z"]], axis=1)
    nrm = None
    if all(k in cols for k in ("nx", "ny", "nz")):
        nrm = np.stack([cols["nx"], cols["ny"], cols["nz"]], axis=1)
    return pts, nrm


def _parse_rows(rows: List[str], ncols: int, what: str) -> np.ndarray:
    out = np.empty((len(rows), ncols), dtype=np.float64)
    for i, r in enumerate(rows):
        tok = r.replace(",", " ").split()
        if len(tok) != ncols:
            raise IngestError(f"{what} line {i + 1} has {len(tok)} values, expected {ncols}")
        try:
            out[i] = [float(x) for x in tok]
        except ValueError:
            raise IngestError(f"{what} line {i + 1} is not numeric") from None
    return out


# ---------------------------------------------------------------- PCD

def _parse_pcd(data: bytes) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise IngestError("PCD is not ASCII (only 'DATA ascii' PCD is supported)") from None
    lines = text.splitlines()
    hdr = {}
    body_at = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        tok = s.split()
        key = tok[0].upper()
        hdr[key] = tok[1:]
        if key == "DATA":
            body_at = i + 1
            break
    if body_at is None:
        raise IngestError("PCD has no DATA line")
    if [d.lower() for d in hdr["DATA"]] != ["ascii"]:
        raise IngestError(f"PCD DATA {' '.join(hdr['DATA'])!r} is not supported (ascii only)")
    for k in ("FIELDS", "POINTS"):
        if k not in hdr:
            raise IngestError(f"PCD header has no {k}")
    fields = hdr["FIELDS"]
    counts = [int(c) for c in hdr.get("COUNT", ["1"] * len(fields))]
    if len(counts) != len(fields):
        raise IngestError("PCD COUNT does not match FIELDS")
    try:
        n = int(hdr["POINTS"][0])
    except (ValueError, IndexError):
        raise IngestError("PCD POINTS is not an integer") from None
    col = {}
    c = 0
    for f, k in zip(fields, counts):
        col[f] = c if k == 1 else None
        c += k
    for need in ("x", "y", "z"):
        if col.get(need) is None:
            raise IngestError(f"PCD has no scalar {need!r} field")
    rows = [ln for ln in lines[body_at:] if ln.strip()]
    if len(rows) != n:
        raise IngestError(f"PCD body has {len(rows)} rows; POINTS says {n}")
    arr = _parse_rows(rows, c, "PCD")
    pts = arr[:, [col["x"], col["y"], col["z"]]]
    nrm = None
    if all(col.get(k) is not None for k in ("normal_x", "normal_y", "normal_z")):
        nrm = arr[:, [col["normal_x"], col["normal_y"], col["normal_z"]]]
    return pts, nrm


# ---------------------------------------------------------------- XYZ

def _parse_xyz(data: bytes) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise IngestError("XYZ file is not ASCII") from None
    rows = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not rows:
        raise IngestError("XYZ file has no points")
    ncols = len(rows[0].replace(",", " ").split())
    if ncols not in (3, 6):
        raise IngestError(f"XYZ rows must have 3 (x y z) or 6 (x y z nx ny nz) values, got {ncols}")
    arr = _parse_rows(rows, ncols, "XYZ")
    return arr[:, :3], (arr[:, 3:6] if ncols == 6 else None)


_PARSERS = {"ply": _parse_ply, "pcd": _parse_pcd, "xyz": _parse_xyz}


def _finish(pts, nrm, units, sha, uri, fmt, max_points) -> Cloud:
    scale = unit_scale(units)
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise IngestError(f"points must be (N, 3), got {pts.shape}")
    if len(pts) == 0:
        raise IngestError("the cloud has no points")
    if len(pts) > max_points:
        raise IngestError(f"the cloud has {len(pts)} points; the limit is {max_points}")
    if not np.all(np.isfinite(pts)):
        bad = int((~np.isfinite(pts)).any(axis=1).sum())
        raise IngestError(f"{bad} point(s) have non-finite coordinates (NaN/inf); refused, not dropped")
    notes = []
    if nrm is not None:
        nrm = np.asarray(nrm, dtype=np.float64)
        if not np.all(np.isfinite(nrm)):
            raise IngestError("the file's normals contain non-finite values; refused")
        ln = np.linalg.norm(nrm, axis=1)
        if np.any(ln < 1e-12):
            notes.append("file normals contain zero vectors; file normals ignored")
            nrm = None
        else:
            nrm = nrm / ln[:, None]
    pts_m = pts * scale
    if not np.all(np.isfinite(pts_m)):
        raise IngestError("coordinates overflow after unit conversion")
    return Cloud(points=pts_m, normals=nrm, sha256=sha, units_declared=units, source_uri=uri, fmt=fmt,
                 notes=notes)


def load_cloud(path, units: str, *, fmt: Optional[str] = None, max_bytes: int = DEFAULT_MAX_BYTES,
               max_points: int = DEFAULT_MAX_POINTS) -> Cloud:
    """Load a point cloud in declared ``units`` and return it in meters (see module docstring)."""
    unit_scale(units)                                    # refuse a missing/unknown unit before reading
    p = os.fspath(path)
    kind = _detect_format(p, fmt)
    data = read_regular_file(p, max_bytes)
    sha = "sha256:" + hashlib.sha256(data).hexdigest()
    pts, nrm = _PARSERS[kind](data)
    return _finish(pts, nrm, units, sha, "local-file://" + os.path.basename(p), kind, max_points)


def cloud_from_array(points, units: str, *, normals=None, name: str = "array",
                     max_points: int = DEFAULT_MAX_POINTS) -> Cloud:
    """In-memory cloud. Its hash is sha256 over b"gg-spatial-array/1\\n" + shape + float64-LE bytes
    of the points AS GIVEN (before unit conversion), so the same array always hashes the same."""
    unit_scale(units)
    a = np.ascontiguousarray(np.asarray(points, dtype="<f8"))
    h = hashlib.sha256(b"gg-spatial-array/1\n" + repr(a.shape).encode() + b"\n" + a.tobytes()).hexdigest()
    return _finish(a, normals, units, "sha256:" + h, "array://" + name, "array", max_points)


def write_ply(path, points: np.ndarray, *, binary: bool = True, normals=None) -> None:
    """Small writer for fixtures and the benchmark (float32 x/y/z [+ nx/ny/nz])."""
    pts = np.asarray(points, dtype=np.float32)
    props = ["x", "y", "z"] + (["nx", "ny", "nz"] if normals is not None else [])
    cols = pts if normals is None else np.hstack([pts, np.asarray(normals, dtype=np.float32)])
    head = ["ply", f"format {'binary_little_endian' if binary else 'ascii'} 1.0",
            f"element vertex {len(pts)}"] + [f"property float {p}" for p in props] + ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode("ascii"))
        if binary:
            f.write(np.ascontiguousarray(cols, dtype="<f4").tobytes())
        else:
            for r in cols:
                f.write((" ".join(repr(float(v)) for v in r) + "\n").encode("ascii"))
