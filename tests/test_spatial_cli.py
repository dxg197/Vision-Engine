"""Spatial core CLI: register / compare / validate / keygen, refusals exit nonzero with a message."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision_engine.spatial import synthetic as sy  # noqa: E402
from vision_engine.spatial.cli import main  # noqa: E402
from vision_engine.spatial.geometry import axis_angle_matrix, rre_deg  # noqa: E402
from vision_engine.spatial.ingest import write_ply  # noqa: E402
from vision_engine.spatial.signing import crypto_available  # noqa: E402

R = axis_angle_matrix([0.3, 1.0, 0.2], 1.1)
T_TRUE = np.array([0.05, 0.02, -0.1])


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli")
    src_m = (sy.blob(15000, seed=2) - T_TRUE) @ R
    write_ply(d / "scan.ply", src_m * 1000.0)                 # millimeters
    write_ply(d / "ref.ply", sy.blob(15000, seed=1))          # meters
    return d


def _args(d, out=None, **extra):
    a = ["--source", str(d / "scan.ply"), "--source-units", "mm", "--target", str(d / "ref.ply"),
         "--target-units", "m", "--source-frame", "camera_A", "--target-frame", "reference",
         "--station-id", "line-1", "--sku-id", "BRK-4471"]
    if out:
        a += ["--out", str(out)]
    for k, v in extra.items():
        a += [f"--{k.replace('_', '-')}", str(v)]
    return a


def test_register_writes_a_valid_result_and_validate_accepts_it(files, tmp_path, capsys):
    assert main(["register"] + _args(files, tmp_path / "r.json")) == 0
    res = json.loads((tmp_path / "r.json").read_text())
    assert res["status"] == "ok" and res["sku_id"] == "BRK-4471"
    assert rre_deg(np.array(res["T_source_to_target"])[:3, :3], R) < 0.5
    assert res["provenance"]["source_units_declared"] == "mm"
    assert "status: ok" in capsys.readouterr().err
    assert main(["validate", str(tmp_path / "r.json")]) == 0
    res["units"] = "mm"                                        # planted: an edited record
    (tmp_path / "bad.json").write_text(json.dumps(res))
    assert main(["validate", str(tmp_path / "bad.json")]) == 1


def test_missing_units_and_bad_inputs_are_refused(files, tmp_path, capsys):
    a = _args(files)
    i = a.index("--source-units")
    with pytest.raises(SystemExit) as e:
        main(["register"] + a[:i] + a[i + 2:])                 # no declared source units
    assert e.value.code == 2
    os.symlink(files / "scan.ply", tmp_path / "link.ply")
    a = _args(files)
    a[a.index("--source") + 1] = str(tmp_path / "link.ply")
    assert main(["register"] + a) == 2
    assert "refused" in capsys.readouterr().err
    assert main(["register"] + _args(files, tmp_path / "x.json", max_mb=0.0001)) == 2
    assert not (tmp_path / "x.json").exists()


def test_wrong_unit_declaration_produces_a_visible_abstention(files, tmp_path, capsys):
    a = _args(files, tmp_path / "w.json")
    a[a.index("--source-units") + 1] = "m"                    # the file is in mm
    assert main(["register"] + a) == 0
    res = json.loads((tmp_path / "w.json").read_text())
    assert res["status"] == "insufficient_data" and res["T_source_to_target"] is None
    assert "scale_mismatch_suspected" in res["quality_flags"]
    assert "declared units" in capsys.readouterr().err


def test_compare_reuses_a_transform_and_chains(files, tmp_path):
    assert main(["register"] + _args(files, tmp_path / "r.json")) == 0
    assert main(["compare"] + _args(files, tmp_path / "c.json", transform=tmp_path / "r.json",
                                    previous=tmp_path / "r.json")) == 0
    c = json.loads((tmp_path / "c.json").read_text())
    r = json.loads((tmp_path / "r.json").read_text())
    assert c["operation"] == "compare_reference" and c["measurements"]["distance_kind"] == "unsigned_nearest_point"
    assert c["previous_audit_hash"] == r["record_hash"] and c["seq"] == r["seq"] + 1 == 2
    assert r["previous_audit_hash"] == "genesis"
    assert main(["compare"] + _args(files, tmp_path / "c2.json", transform=tmp_path / "r.json",
                                    previous=tmp_path / "r.json", station_id="line-2")) == 2   # other station
    assert main(["register"] + _args(files, tmp_path / "r.json")) == 2       # never overwrites


def test_open3d_requested_but_missing_is_refused(files, tmp_path):
    try:
        import open3d  # noqa: F401
        pytest.skip("open3d installed")
    except Exception:
        pass
    assert main(["register"] + _args(files, tmp_path / "o.json", backend="open3d")) == 2


@pytest.mark.skipif(not crypto_available(), reason="cryptography not installed: CLI signing untested here")
def test_cli_sign_and_verify(files, tmp_path):
    assert main(["keygen", "--out", str(tmp_path / "k.pem"), "--public-out", str(tmp_path / "k.pub")]) == 0
    assert main(["register"] + _args(files, tmp_path / "s.json", sign_key=tmp_path / "k.pem")) == 0
    assert main(["validate", str(tmp_path / "s.json"), "--public-key", str(tmp_path / "k.pub")]) == 0
    s = json.loads((tmp_path / "s.json").read_text())
    s["measurements"]["rmse_m"] = 0.0
    (tmp_path / "t.json").write_text(json.dumps(s))
    assert main(["validate", str(tmp_path / "t.json"), "--public-key", str(tmp_path / "k.pub")]) == 1
    assert main(["keygen", "--out", str(tmp_path / "k.pem")]) == 2           # never overwrites a key


def test_module_entry_point_runs(files, tmp_path):
    r = subprocess.run([sys.executable, "-m", "vision_engine.spatial", "register"] + _args(files, tmp_path / "m.json"),
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run([sys.executable, "-m", "vision_engine.spatial", "validate", str(tmp_path / "m.json")],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "valid:" in r.stderr
