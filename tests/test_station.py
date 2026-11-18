"""Inspection Station: enroll -> inspect -> feedback -> persist -> bundle, each with a planted failure."""
import os
import sys
import zipfile

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine.baselines import build_baseline  # noqa: E402
from vision_engine.data import synthetic_texture_dataset  # noqa: E402
from vision_engine.station import Embedder, SkuModel, Station, _dequantise, _quantise  # noqa: E402


def _emb(seed=0, **kw):
    torch.manual_seed(seed)
    return Embedder("cnn_w16", size=64, layers=("stage1", "stage2"), model=build_baseline("cnn_w16"), **kw)


@pytest.fixture(scope="module")
def data():
    tr, te = synthetic_texture_dataset(n_train=20, n_test_good=12, n_test_bad=12, size=64, seed=0)
    return tr, te


def test_enroll_inspect_separates_defects(tmp_path, data):
    tr, te = data
    st = Station(tmp_path, _emb())
    m = st.enroll("A1", tr.images, bank_budget=400)
    assert m.threshold > 0 and len(m.good_scores) == 20
    v = st.inspect(te.images)
    passed = np.array([r.passed for r in v]); lab = te.labels.numpy()
    ratio = np.array([r.ratio for r in v])
    assert ratio[lab == 1].mean() > ratio[lab == 0].mean()                 # defects score higher
    assert passed[lab == 0].mean() >= 0.75                                 # calibrated from good parts only
    assert v[0].heatmap.shape == (64, 64)


def test_uint8_bank_matches_fp32_and_file_is_small(tmp_path, data):
    tr, te = data
    st = Station(tmp_path, _emb(proj_dim=32))
    m = st.enroll("A1", tr.images, bank_budget=300)
    codes, lo, sc = _quantise(m.bank)
    assert (_dequantise(codes, lo, sc) - m.bank).abs().max() <= sc.max() * 0.51 + 1e-4   # within half a step
    kb = m.summary()["kb"]
    assert kb < 300 * 32 / 1024 + 4                                         # ~1 byte per value + metadata
    st2 = Station(tmp_path, _emb(proj_dim=32))
    m2 = st2.changeover("A1")
    a = [r.score for r in st.inspect(te.images[:4])]
    b = [r.score for r in st2.inspect(te.images[:4])]
    assert np.allclose(a, b, rtol=1e-4) and m2.version == m.version          # reload is exact


def test_mark_ok_fixes_a_false_alarm(tmp_path, data):
    tr, te = data
    st = Station(tmp_path, _emb())
    st.enroll("A1", tr.images[:8], bank_budget=1000)
    goods = te.images[te.labels == 0]
    worst = goods[int(np.argmax([r.ratio for r in st.inspect(goods)]))][None]
    before = st.inspect(worst)[0].ratio
    rec = st.mark_ok(worst)
    assert rec["added_patches"] > 0 and st.active.version == 2
    after = st.inspect(worst)[0].ratio
    assert after <= 0.5 + 0.02 and after < before                            # every novel patch (> 0.5 thr) is now remembered
    assert st.changeover("A1").version == 2                                  # persisted


def test_mark_defect_lowers_threshold_only_on_a_miss(tmp_path, data):
    tr, te = data
    st = Station(tmp_path, _emb())
    m = st.enroll("A1", tr.images, bank_budget=300)
    bad = te.images[te.labels == 1][:1]
    m.threshold = 1e9                                                        # planted: everything passes
    rec = st.mark_defect(bad)
    assert rec["missed"] == 1 and st.active.threshold < 1e9
    t = st.active.threshold
    assert st.mark_defect(bad)["missed"] == 0 and st.active.threshold == t   # caught now: no further change


def test_backbone_fingerprint_is_enforced(tmp_path, data):
    tr, _ = data
    Station(tmp_path, _emb(seed=0)).enroll("A1", tr.images[:5], bank_budget=100)
    other = Station(tmp_path, _emb(seed=1))                                  # different random weights
    with pytest.raises(ValueError):
        other.changeover("A1")


def test_bundle_roundtrip_and_tamper_detection(tmp_path, data):
    tr, _ = data
    src = Station(tmp_path / "src", _emb())
    src.enroll("A1", tr.images[:6], bank_budget=100); src.enroll("B2", tr.images[6:12], bank_budget=100)
    man = src.export_bundle(tmp_path / "b.zip")
    assert set(man["files"]) == {"A1.sku", "B2.sku"}
    dst = Station(tmp_path / "dst", _emb())
    assert sorted(dst.import_bundle(tmp_path / "b.zip")) == ["A1", "B2"]
    with zipfile.ZipFile(tmp_path / "b.zip") as z, zipfile.ZipFile(tmp_path / "bad.zip", "w") as w:
        for n in z.namelist():
            b = z.read(n)
            w.writestr(n, b[:-1] + bytes([b[-1] ^ 1]) if n == "A1.sku" else b)  # planted: flip one bit
    with pytest.raises(ValueError):
        Station(tmp_path / "dst2", _emb()).import_bundle(tmp_path / "bad.zip")


def test_sku_names_are_sanitised(tmp_path):
    st = Station(tmp_path, _emb())
    with pytest.raises(AssertionError):
        st._path("../etc/passwd")


def test_retune_caps_false_alarms():
    """Confirmed defects lower the threshold only while the false-alarm rate on labelled good parts stays <= max_far
    (a count-based rule let ~50 confirmed defects outvote 10 enrolled parts on VisA: shift-2 false alarms ~95%)."""
    from vision_engine.station import Inspector
    m = SkuModel(sku="x", fingerprint="f", spec={}, codes=torch.zeros(1, 1, dtype=torch.uint8), lo=torch.zeros(1),
                 scale=torch.ones(1), threshold=10.0, bank_budget=1, good_scores=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    m.defect_scores = [0.5, 12, 13, 14] + [9.5, 9.6, 9.7] * 20   # many defects just under the top good parts
    Inspector.__new__(Inspector)._retune(m)
    assert 10 <= m.threshold < 12                           # max_far 5% of 10 parts: no good part may fail
    m.max_far = 0.1                                         # the customer accepts 1 in 10
    Inspector.__new__(Inspector)._retune(m)
    assert 9 <= m.threshold < 9.5                           # now one good part fails and 60 defects are caught
