"""Cross-language parity: a SKU enrolled by the mobile JS core must load and score identically in the Python station.
Runs the Node parity suite first (it writes mobile/tests/js_sku.json). Skips if no Node >= 18 is available
(set VE_NODE to a node binary)."""
import base64, json, os, shutil, subprocess, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_engine.station import Inspector, SkuModel  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _node():
    for n in (os.environ.get("VE_NODE"), shutil.which("node")):
        if n:
            try:
                if int(subprocess.run([n, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v").split(".")[0]) >= 18:
                    return n
            except Exception:
                pass
    return None


@pytest.mark.skipif(_node() is None, reason="needs Node >= 18 (set VE_NODE)")
def test_js_core_parity_and_js_sku_scores_in_python():
    r = subprocess.run([_node(), "--test", os.path.join(ROOT, "mobile/tests/core.test.mjs")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    G = json.load(open(os.path.join(ROOT, "mobile/tests/golden.json")))
    js = SkuModel.from_json(json.load(open(os.path.join(ROOT, "mobile/tests/js_sku.json"))))
    eng = Inspector.__new__(Inspector)
    f32 = lambda s: torch.from_numpy(np.frombuffer(base64.b64decode(s), dtype="<f4").copy()).view(1, -1, G["dim"])
    grid = tuple(G["grid"])
    js_scores = json.load(open(os.path.join(ROOT, "mobile/tests/js_scores.json")))
    for p, ref in zip(G["test_patches"], js_scores):
        s, _, _ = eng._scores(None, js.bank, (f32(p), grid))
        assert abs(float(s) - ref) <= 1e-4 * abs(ref), (float(s), ref)            # same SKU, same score in both languages
    assert js.to_json()["codes"] == json.load(open(os.path.join(ROOT, "mobile/tests/js_sku.json")))["codes"]   # lossless


@pytest.mark.skipif(_node() is None, reason="needs Node >= 18 (set VE_NODE)")
def test_python_verifies_a_chain_written_by_the_phone():
    from vision_engine import evidence
    r = subprocess.run([_node(), "--test", os.path.join(ROOT, "mobile/tests/evidence.test.mjs")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    export = json.load(open(os.path.join(ROOT, "mobile/tests/js_results.json")))
    assert evidence.verify_export(export) == {"ok": True, "records": 4, "first_error": None}
    export["records"][2]["outcome"] = "pass" if export["records"][2]["outcome"] != "pass" else "suspect"   # planted edit
    assert evidence.verify_export(export)["first_error"]["reason"].startswith("record content changed")
