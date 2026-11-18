"""Spatial core: file parsers, declared units, hashes and refusals. Each pass has a planted fail."""
import hashlib
import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine.spatial.ingest import IngestError, cloud_from_array, load_cloud, write_ply  # noqa: E402

PTS = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.5, 0.25, 4.0], [10.0, -20.0, 30.5]])
NRM = np.array([[0, 0, 1.0], [0, 1.0, 0], [1.0, 0, 0], [0, 0, -2.0]])


def _pcd(path, pts, nrm=None, data="ascii"):
    fields = "x y z" + (" normal_x normal_y normal_z" if nrm is not None else "")
    k = 6 if nrm is not None else 3
    head = [ "# .PCD v0.7", "VERSION 0.7", f"FIELDS {fields}", "SIZE " + " ".join(["4"] * k),
             "TYPE " + " ".join(["F"] * k), "COUNT " + " ".join(["1"] * k), f"WIDTH {len(pts)}", "HEIGHT 1",
             "VIEWPOINT 0 0 0 1 0 0 0", f"POINTS {len(pts)}", f"DATA {data}"]
    rows = np.hstack([pts, nrm]) if nrm is not None else pts
    with open(path, "w") as f:
        f.write("\n".join(head) + "\n" + "\n".join(" ".join(repr(float(v)) for v in r) for r in rows) + "\n")


def test_all_formats_read_the_same_points(tmp_path):
    write_ply(tmp_path / "a.ply", PTS, binary=False, normals=NRM)
    write_ply(tmp_path / "b.ply", PTS, binary=True, normals=NRM)
    _pcd(tmp_path / "c.pcd", PTS, NRM)
    np.savetxt(tmp_path / "d.xyz", np.hstack([PTS, NRM]))
    np.savetxt(tmp_path / "e.xyz", PTS, delimiter=",")
    for name in ("a.ply", "b.ply", "c.pcd", "d.xyz", "e.xyz"):
        c = load_cloud(tmp_path / name, "m")
        assert c.points.shape == (4, 3)
        assert np.allclose(c.points, PTS, atol=1e-5), name
        if name != "e.xyz":
            assert c.normals is not None and np.allclose(np.linalg.norm(c.normals, axis=1), 1.0)
    assert load_cloud(tmp_path / "e.xyz", "m").normals is None         # planted: no normal columns


def test_declared_units_are_converted_explicitly(tmp_path):
    np.savetxt(tmp_path / "p.xyz", PTS)
    for u, f in (("m", 1.0), ("mm", 0.001), ("cm", 0.01), ("in", 0.0254)):
        assert np.allclose(load_cloud(tmp_path / "p.xyz", u).points, PTS * f)
    for bad in (None, "", "meters", "MM", "auto"):
        with pytest.raises(IngestError, match="declared"):
            load_cloud(tmp_path / "p.xyz", bad)


def test_sha256_is_of_the_exact_file_bytes(tmp_path):
    write_ply(tmp_path / "a.ply", PTS)
    c = load_cloud(tmp_path / "a.ply", "mm")
    assert c.sha256 == "sha256:" + hashlib.sha256((tmp_path / "a.ply").read_bytes()).hexdigest()
    write_ply(tmp_path / "b.ply", PTS + 1e-3)                            # planted: one changed value
    assert load_cloud(tmp_path / "b.ply", "mm").sha256 != c.sha256
    assert cloud_from_array(PTS, "m").sha256 == cloud_from_array(PTS.copy(), "m").sha256
    assert cloud_from_array(PTS, "m").sha256 != cloud_from_array(PTS[::-1], "m").sha256


def test_non_finite_values_are_refused_not_dropped(tmp_path):
    np.savetxt(tmp_path / "ok.xyz", PTS)
    assert load_cloud(tmp_path / "ok.xyz", "m").n == 4
    bad = PTS.copy()
    bad[2, 1] = np.nan
    np.savetxt(tmp_path / "nan.xyz", bad)
    with pytest.raises(IngestError, match="non-finite"):
        load_cloud(tmp_path / "nan.xyz", "m")
    (tmp_path / "inf.xyz").write_text("0 0 0\n1 inf 2\n")
    with pytest.raises(IngestError, match="non-finite"):
        load_cloud(tmp_path / "inf.xyz", "m")
    with pytest.raises(IngestError, match="non-finite"):
        cloud_from_array(bad, "m")


def test_malformed_files_are_refused(tmp_path):
    write_ply(tmp_path / "good.ply", PTS, binary=True)
    data = (tmp_path / "good.ply").read_bytes()
    assert load_cloud(tmp_path / "good.ply", "m").n == 4
    (tmp_path / "trunc.ply").write_bytes(data[:-5])
    (tmp_path / "be.ply").write_bytes(data.replace(b"binary_little_endian", b"binary_big_endian"))
    (tmp_path / "nohdr.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n")
    (tmp_path / "noz.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
                                       b"property float y\nend_header\n1 2\n")
    (tmp_path / "short.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\n"
                                         b"property float y\nproperty float z\nend_header\n1 2 3\n")
    (tmp_path / "text.xyz").write_text("1 2 3\n4 five 6\n")
    (tmp_path / "ragged.xyz").write_text("1 2 3\n4 5\n")
    (tmp_path / "four.xyz").write_text("1 2 3 4\n")
    (tmp_path / "empty.xyz").write_text("# nothing\n")
    _pcd(tmp_path / "bin.pcd", PTS, data="binary")
    (tmp_path / "count.pcd").write_text("FIELDS x y z\nCOUNT 1 1 1\nPOINTS 3\nDATA ascii\n1 2 3\n")
    (tmp_path / "x.stl").write_text("solid x\n")
    for name in ("trunc.ply", "be.ply", "nohdr.ply", "noz.ply", "short.ply", "text.xyz", "ragged.xyz",
                 "four.xyz", "empty.xyz", "bin.pcd", "count.pcd", "x.stl"):
        with pytest.raises(IngestError):
            load_cloud(tmp_path / name, "m")


def test_size_and_point_limits(tmp_path):
    write_ply(tmp_path / "a.ply", PTS)
    size = os.path.getsize(tmp_path / "a.ply")
    assert load_cloud(tmp_path / "a.ply", "m", max_bytes=size).n == 4
    with pytest.raises(IngestError, match="limit"):
        load_cloud(tmp_path / "a.ply", "m", max_bytes=size - 1)
    with pytest.raises(IngestError, match="limit is 3"):
        load_cloud(tmp_path / "a.ply", "m", max_points=3)


def test_symlinks_and_non_regular_files_are_refused(tmp_path):
    write_ply(tmp_path / "real.ply", PTS)
    os.symlink(tmp_path / "real.ply", tmp_path / "link.ply")
    assert load_cloud(tmp_path / "real.ply", "m").n == 4
    with pytest.raises(IngestError, match="symlink"):
        load_cloud(tmp_path / "link.ply", "m")
    os.mkdir(tmp_path / "dir.ply")
    with pytest.raises(IngestError, match="regular"):
        load_cloud(tmp_path / "dir.ply", "m")
    if hasattr(os, "mkfifo"):
        os.mkfifo(tmp_path / "fifo.xyz")
        with pytest.raises(IngestError, match="regular"):
            load_cloud(tmp_path / "fifo.xyz", "m")
    with pytest.raises(IngestError, match="cannot stat"):
        load_cloud(tmp_path / "missing.ply", "m")


def test_binary_ply_with_double_and_extra_properties(tmp_path):
    head = (b"ply\nformat binary_little_endian 1.0\ncomment made by a test\nelement vertex 2\n"
            b"property double x\nproperty double y\nproperty double z\nproperty uchar red\n"
            b"element face 0\nproperty list uchar int vertex_indices\nend_header\n")
    body = struct.pack("<dddB", 1.0, 2.0, 3.0, 255) + struct.pack("<dddB", 4.0, 5.0, 6.0, 0)
    (tmp_path / "d.ply").write_bytes(head + body)
    c = load_cloud(tmp_path / "d.ply", "cm")
    assert np.allclose(c.points, [[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]])
    (tmp_path / "list.ply").write_bytes(head.replace(b"element vertex 2", b"element face 0\nproperty list uchar "
                                                     b"int vertex_indices\nelement vertex 2", 1) + body)
    with pytest.raises(IngestError, match="vertex"):                     # planted: vertex not first
        load_cloud(tmp_path / "list.ply", "cm")
