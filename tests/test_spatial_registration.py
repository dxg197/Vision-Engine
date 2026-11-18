"""Spatial core: planted known-transform registration cases and visible abstention.

Tolerances (stated, not tuned per case): clean data RRE <= 0.5 deg, RTE <= 1 mm; noisy / partial /
outlier data RRE <= 2 deg, RTE <= 5 mm. Test part: a seeded ~10 cm lumpy closed surface
(``synthetic.blob``); sampling of source and target is independent.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision_engine.spatial import synthetic as sy  # noqa: E402
from vision_engine.spatial.geometry import axis_angle_matrix, random_rotation, rre_deg, rte_m  # noqa: E402
from vision_engine.spatial.ingest import IngestError, cloud_from_array, load_cloud, write_ply  # noqa: E402
from vision_engine.spatial.pipeline import compare_reference, register_clouds  # noqa: E402
from vision_engine.spatial.registration import RegistrationParams, register  # noqa: E402
from vision_engine.spatial.result import ResultError, validate_result  # noqa: E402

N = 20000


def _source_from(target_like, R, t):
    """Points in the SOURCE frame such that R @ x_s + t lands them on the target."""
    return (target_like - t) @ R


@pytest.fixture(scope="module")
def target():
    return sy.blob(N, seed=1)


def _check_recovered(out, R, t, rre_tol, rte_tol):
    assert out.T is not None, (out.status, out.flags)
    assert abs(np.linalg.det(out.T[:3, :3]) - 1.0) < 1e-9
    assert rre_deg(out.T[:3, :3], R) <= rre_tol, rre_deg(out.T[:3, :3], R)
    assert rte_m(out.T[:3, 3], t) <= rte_tol, rte_m(out.T[:3, 3], t)


def test_plus_90_degrees_about_z_is_recovered(target):
    R, t = axis_angle_matrix([0, 0, 1], math.pi / 2), np.array([0.2, 0.1, 0.0])
    out = register(cloud_from_array(_source_from(sy.blob(N, seed=2), R, t), "m"), cloud_from_array(target, "m"))
    assert out.status == "ok", out.flags
    _check_recovered(out, R, t, 0.5, 0.001)
    assert out.measurements["rotation_deg"] == pytest.approx(90.0, abs=0.5)
    assert rre_deg(np.eye(3), R) > 89                                    # planted: identity is far off


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_random_se3_is_recovered_within_tolerance(target, seed):
    rng = np.random.default_rng(seed)
    R, t = random_rotation(rng), rng.uniform(-0.5, 0.5, 3)
    src = sy.blob(N, seed=seed) + rng.normal(scale=0.0002, size=(N, 3))   # 0.2 mm sensor noise
    out = register(cloud_from_array(_source_from(src, R, t), "m"), cloud_from_array(target, "m"))
    assert out.status in ("ok", "review_required"), out.flags
    _check_recovered(out, R, t, 2.0, 0.005)
    assert "ambiguous_symmetric_solution" not in out.flags


def test_mm_declared_mm_matches_and_a_wrong_declaration_is_not_fixed(tmp_path, target):
    rng = np.random.default_rng(5)
    R, t = random_rotation(rng), np.array([0.05, -0.02, 0.3])
    src_m = _source_from(sy.blob(N, seed=3), R, t)
    write_ply(tmp_path / "scan_mm.ply", src_m * 1000.0)                    # the scanner writes millimeters
    write_ply(tmp_path / "ref_m.ply", target)
    ref = load_cloud(tmp_path / "ref_m.ply", "m")
    good = register(load_cloud(tmp_path / "scan_mm.ply", "mm"), ref)
    assert good.status == "ok", good.flags
    _check_recovered(good, R, t, 0.5, 0.001)
    wrong = load_cloud(tmp_path / "scan_mm.ply", "m")                     # planted: mm declared as m
    bad = register(wrong, ref)
    assert bad.status == "insufficient_data" and bad.T is None
    assert "scale_mismatch_suspected" in bad.flags
    assert "units" in bad.measurements["abstain_reason"]
    forced = register(wrong, ref, RegistrationParams(scale_ratio_limit=1e9))  # even past the scale check
    assert forced.status != "ok"
    if forced.T is not None:
        assert abs(np.linalg.det(forced.T[:3, :3]) - 1.0) < 1e-9          # never an absorbed scale


def test_a_mirrored_part_never_yields_a_reflection(target):
    out = register(cloud_from_array(sy.blob(N, seed=4) * np.array([-1.0, 1.0, 1.0]), "m"),
                   cloud_from_array(target, "m"))
    if out.T is not None:
        assert np.linalg.det(out.T[:3, :3]) > 0.999999
    assert out.measurements["transform_det"] > 0.999999 if out.T is not None else out.status == "insufficient_data"


def test_non_finite_input_is_refused():
    pts = sy.blob(1000, seed=0)
    cloud_from_array(pts, "m")
    pts[10, 2] = np.inf
    with pytest.raises(IngestError, match="non-finite"):
        cloud_from_array(pts, "m")


def test_too_little_overlap_abstains():
    full_a, full_b = sy.blob(N, seed=6), sy.blob(N, seed=7)
    src = sy.crop(full_a, [1.0, 0.0, 0.0], 0.25)                          # one end of the part
    tgt = sy.crop(full_b, [-1.0, 0.0, 0.0], 0.25)                         # the other end
    out = register(cloud_from_array(src, "m"), cloud_from_array(tgt, "m"))
    assert out.status in ("insufficient_data", "review_required"), out.flags
    assert out.flags


@pytest.mark.parametrize("maker, flag", [
    (lambda s: sy.plane(5000, seed=s), "degenerate_planar"),
    (lambda s: sy.plane(5000, seed=s, thickness=1e-5), "degenerate_planar"),
    (lambda s: sy.line(5000, seed=s), "degenerate_linear"),
])
def test_degenerate_geometry_abstains(maker, flag):
    out = register(cloud_from_array(maker(1), "m"), cloud_from_array(maker(2), "m"))
    assert out.status == "insufficient_data" and out.T is None
    assert flag in out.flags


def test_too_few_points_abstains():
    out = register(cloud_from_array(sy.blob(20, seed=1), "m"), cloud_from_array(sy.blob(20, seed=2), "m"))
    assert out.status == "insufficient_data" and "too_few_points" in out.flags


def test_symmetric_part_is_flagged_ambiguous(target):
    rng = np.random.default_rng(8)
    R, t = random_rotation(rng), rng.uniform(-0.5, 0.5, 3)
    box = register(cloud_from_array(_source_from(sy.box_surface(N, seed=2), R, t), "m"),
                   cloud_from_array(sy.box_surface(N, seed=1), "m"))
    assert box.status == "review_required"
    assert "ambiguous_symmetric_solution" in box.flags
    assert box.measurements["ambiguity_alt_score_ratio"] <= 1.2
    blob = register(cloud_from_array(_source_from(sy.blob(N, seed=9), R, t), "m"), cloud_from_array(target, "m"))
    assert "ambiguous_symmetric_solution" not in blob.flags                # planted: asymmetric part
    assert blob.measurements["ambiguity_alt_score_ratio"] > 1.2


def test_noise_outliers_and_partial_view_are_handled(target):
    rng = np.random.default_rng(10)
    R, t = random_rotation(rng), rng.uniform(-0.5, 0.5, 3)
    part = sy.crop(sy.blob(N, seed=5), [1.0, 0.3, 0.2], 0.6)             # 60 % partial scan
    part = part + rng.normal(scale=0.0003, size=part.shape)
    lo, hi = part.min(0), part.max(0)
    junk = rng.uniform(lo, hi, size=(len(part) // 20, 3))                  # 5 % gross outliers
    out = register(cloud_from_array(_source_from(np.vstack([part, junk]), R, t), "m"),
                   cloud_from_array(target, "m"))
    _check_recovered(out, R, t, 2.0, 0.005)
    assert out.measurements["source_outliers_flagged"] > 0
    assert 0.3 < out.measurements["coverage"] < 0.9                        # partial: target not fully covered


def test_registration_is_deterministic(target):
    rng = np.random.default_rng(3)
    R, t = random_rotation(rng), rng.uniform(-0.5, 0.5, 3)
    src = _source_from(sy.blob(N, seed=14), R, t)
    a = register(cloud_from_array(src, "m"), cloud_from_array(target, "m"))
    b = register(cloud_from_array(src, "m"), cloud_from_array(target, "m"))
    assert np.array_equal(a.T, b.T) and a.flags == b.flags
    shuffled = src[np.random.default_rng(0).permutation(len(src))]
    c = register(cloud_from_array(shuffled, "m"), cloud_from_array(target, "m"))
    assert rre_deg(c.T[:3, :3], a.T[:3, :3]) < 0.01 and rte_m(c.T[:3, 3], a.T[:3, 3]) < 1e-5


def test_compare_reference_reports_unsigned_distances(target):
    rng = np.random.default_rng(21)
    R, t = random_rotation(rng), rng.uniform(-0.5, 0.5, 3)
    scan = sy.blob(N, seed=15)
    dent = np.linalg.norm(scan - scan[np.argmax(scan[:, 2])], axis=1) < 0.01
    scan[dent] *= 0.97                                                     # a ~1.5 mm dent near the top
    src, tgt = cloud_from_array(_source_from(scan, R, t), "m"), cloud_from_array(target, "m")
    kw = dict(station_id="st-1", source_frame="camera_A", target_frame="reference")
    reg = register_clouds(src, tgt, **kw)
    res, d = compare_reference(src, tgt, transform_result=reg, **kw)
    assert res["operation"] == "compare_reference" and not validate_result(res)
    m = res["measurements"]
    assert m["distance_kind"] == "unsigned_nearest_point" and (d >= 0).all()
    assert m["distance_max_m"] > 0.001 > m["distance_mean_m"]
    assert m["distance_p95_m"] <= m["distance_max_m"]
    assert res["provenance"]["transform_from_record_hash"] == reg["record_hash"]
    other = cloud_from_array(_source_from(scan, R, t) + 1e-4, "m")         # planted: different scan file
    with pytest.raises(ResultError, match="hash"):
        compare_reference(other, tgt, transform_result=reg, **kw)
    with pytest.raises(ResultError, match="frames"):
        compare_reference(src, tgt, transform_result=reg, station_id="st-1", source_frame="camera_B",
                          target_frame="reference")


def test_open3d_backend_must_be_installed_to_be_requested():
    try:
        import open3d  # noqa: F401
        pytest.skip("open3d is installed here; the refusal path cannot be exercised")
    except Exception:
        pass
    from vision_engine.spatial.open3d_backend import BackendUnavailable
    a = cloud_from_array(sy.blob(2000, seed=1), "m")
    with pytest.raises(BackendUnavailable):
        register(a, a, RegistrationParams(backend="open3d"))


_BLOCK_TORCH = (
    "import sys, importlib.abc\n"
    "class Block(importlib.abc.MetaPathFinder):\n"
    "    def find_spec(self, name, path, target=None):\n"
    "        if name.split('.')[0] in ('torch', 'open3d', 'torchvision'):\n"
    "            raise ImportError('blocked ' + name)\n"
    "sys.meta_path.insert(0, Block())\n"
    "sys.path.insert(0, sys.argv[1])\n")


def test_spatial_and_evidence_import_without_torch():
    """vision_engine/__init__ resolves its torch-based names lazily, so these need no torch."""
    code = _BLOCK_TORCH + (
        "import vision_engine, vision_engine.evidence\n"
        "from vision_engine.spatial import register, cloud_from_array, synthetic as sy\n"
        "o = register(cloud_from_array(sy.blob(3000, seed=1), 'm'), cloud_from_array(sy.blob(3000, seed=2), 'm'))\n"
        "assert o.T is not None and 'torch' not in sys.modules\n"
        "try:\n"
        "    vision_engine.build_model\n"
        "    raise SystemExit('torch name resolved with torch blocked?')\n"
        "except ImportError:\n"
        "    pass\n"
        "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code, ROOT], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]


def test_spatial_cli_runs_without_torch(tmp_path):
    write_ply(tmp_path / "s.ply", sy.blob(6000, seed=2) * 1000.0)
    write_ply(tmp_path / "t.ply", sy.blob(6000, seed=1))
    code = _BLOCK_TORCH + (
        "import runpy\n"
        "sys.argv = ['vision_engine.spatial'] + sys.argv[2:]\n"
        "try:\n"
        "    runpy.run_module('vision_engine.spatial', run_name='__main__', alter_sys=True)\n"
        "finally:\n"
        "    assert 'torch' not in sys.modules\n")
    args = ["register", "--source", str(tmp_path / "s.ply"), "--source-units", "mm", "--target",
            str(tmp_path / "t.ply"), "--target-units", "m", "--source-frame", "camera_A", "--target-frame",
            "reference", "--station-id", "st-1", "--out", str(tmp_path / "r.json")]
    r = subprocess.run([sys.executable, "-c", code, ROOT] + args, capture_output=True, text=True, timeout=300,
                       cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads((tmp_path / "r.json").read_text())
    assert not validate_result(res) and res["seq"] == 1 and res["previous_audit_hash"] == "genesis"
