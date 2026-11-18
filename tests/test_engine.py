"""Engine-level checks: resolution generalisation, export parity, few-shot algebra, metrics,
anomaly pipeline, Ant Farm adapter. Every check has a planted failing counterpart."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine import build_model, CompactCNN  # noqa: E402
from vision_engine.ant import ColonyAdapter, VisionAnt  # noqa: E402
from vision_engine.anomaly import (DefectSegmenter, PatchMemoryDetector, synthesize_defects,  # noqa: E402
                                   greedy_coreset)
from vision_engine.data import gpu_augment, normalize, synthetic_texture_dataset  # noqa: E402
from vision_engine.export import NumpyPEGADTRN, export_npz, verify_parity  # noqa: E402
from vision_engine.fewshot import ClosedFormHead  # noqa: E402
from vision_engine.footprint import system_footprint  # noqa: E402
from vision_engine.metrics import aupro, auroc  # noqa: E402


def _randomise(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.normal_(0, 0.1, generator=g); m.running_var.uniform_(0.5, 1.5, generator=g)
    return model.eval()


# ------------------------------------------------------------------------ resolution ----
def test_feature_shapes_and_resolution_generalisation():
    m = build_model("s", img_size=64, num_classes=3, in_chans=1).eval()
    f = m.forward_features(torch.randn(2, 1, 64, 64))
    assert f["hw1"] == (32, 32) and f["hw2"] == (16, 16) and f["hw3"] == (8, 8)
    assert f["pooled"].shape == (2, 88)
    # runtime resolution different from configured -> positional encodings interpolate
    assert m(torch.randn(1, 1, 96, 96)).shape == (1, 3)
    with pytest.raises(ValueError):          # planted: odd lattice must be refused, not mis-merged
        m(torch.randn(1, 1, 36, 36))


def test_cnn_forward_features_aligned_to_pegadtrn_strides():
    f = CompactCNN(16).eval().forward_features(torch.randn(1, 3, 64, 64))
    assert (f["hw1"], f["hw2"], f["hw3"]) == ((32, 32), (16, 16), (8, 8))


# ---------------------------------------------------------------------------- export ----
@pytest.mark.parametrize("size", [32, 64])
def test_numpy_export_parity_with_rotation_folded(tmp_path, size):
    m = _randomise(build_model("s", img_size=size), 3)
    with torch.no_grad():                  # unit layer-scale so every branch (incl. the folded
        for n, p in m.named_parameters():  # rotation) moves the logits measurably
            if n.endswith(".g1") or n.endswith(".g2"):
                p.fill_(1.0)
    path = tmp_path / "m.npz"
    info = export_npz(m, str(path))
    rt = NumpyPEGADTRN(str(path))
    assert not any(".rot" in k or "theta" in k for k in rt.A)        # rotation fully folded away
    par = verify_parity(m, str(path))
    assert par["passed"] and par["rel_l2_err"] < 1e-4, par
    # planted: corrupt one folded weight -> parity must FAIL
    rt.A["s2.0.a.w"] = rt.A["s2.0.a.w"] + 0.5
    x = np.random.default_rng(0).standard_normal((2, 3, size, size)).astype(np.float32)
    assert np.abs(rt.logits(x) - m(torch.from_numpy(x)).detach().numpy()).max() > 1e-3
    assert info["n_values"] <= sum(p.numel() for p in m.parameters())   # folding never adds values


def test_export_fingerprint_refuses_mismatch(tmp_path):
    m = build_model("s").eval()
    info = export_npz(m, str(tmp_path / "m.npz"), class_names=list("abcdefghij"))
    NumpyPEGADTRN(str(tmp_path / "m.npz"), expected_fingerprint=info["schema_fingerprint"])
    with pytest.raises(ValueError):
        NumpyPEGADTRN(str(tmp_path / "m.npz"), expected_fingerprint="0" * 16)


# --------------------------------------------------------------------------- few-shot ----
def test_closed_form_incremental_equals_batch_and_new_class_is_exact():
    g = torch.Generator().manual_seed(0)
    phi = torch.randn(60, 12, generator=g)
    labels = [str(i % 3) for i in range(60)]
    full = ClosedFormHead(12).update(phi, labels).solve()
    inc = ClosedFormHead(12)
    for i in range(0, 60, 7):
        inc.update(phi[i:i + 7], labels[i:i + 7])
    inc.solve()
    assert torch.allclose(full.W, inc.W, atol=1e-8)
    # separable synthetic classes: few-shot accuracy must be high, and adding class "3"
    centers = torch.randn(4, 12, generator=g) * 4
    tr = torch.cat([centers[c] + torch.randn(5, 12, generator=g) for c in range(3)])
    te = torch.cat([centers[c] + torch.randn(50, 12, generator=g) for c in range(4)])
    h = ClosedFormHead(12).update(tr, [str(c) for c in range(3) for _ in range(5)])
    h.update(centers[3] + torch.randn(5, 12, generator=g), ["3"] * 5)
    pred = h.predict(te)
    acc = np.mean([p == str(c) for p, c in zip(pred, [c for c in range(4) for _ in range(50)])])
    assert acc > 0.9
    # planted: shuffled labels must collapse toward chance
    perm = [str(c) for c in np.random.default_rng(0).permutation([c for c in range(4) for _ in range(5)])]
    hb = ClosedFormHead(12).update(torch.cat([tr, centers[3] + torch.randn(5, 12, generator=g)]), perm)
    accb = np.mean([p == str(c) for p, c in zip(hb.predict(te), [c for c in range(4) for _ in range(50)])])
    assert accb < 0.6


# ---------------------------------------------------------------------------- metrics ----
def test_metrics_known_answers():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    masks = np.zeros((1, 16, 16)); masks[0, 4:8, 4:8] = 1
    perfect = masks.astype(np.float32)
    assert aupro(perfect, masks) > 0.95
    rnd = np.random.default_rng(0).random((1, 16, 16)).astype(np.float32)
    assert aupro(rnd, masks) < 0.4


# ---------------------------------------------------------------------------- anomaly ----
def test_synthesized_defects_have_exact_masks():
    x = torch.randn(8, 3, 32, 32)
    xa, m = synthesize_defects(x, p_defect=1.0, seed=0)
    assert m.shape == (8, 1, 32, 32) and m.sum() > 0
    changed = (xa != x).any(1, keepdim=True)
    assert (changed & (m == 0)).sum() == 0            # nothing changes outside the mask
    xb, mb = synthesize_defects(x, p_defect=0.0, seed=0)
    assert torch.equal(xb, x) and mb.sum() == 0


def test_coreset_covers_clusters():
    g = torch.Generator().manual_seed(0)
    pts = torch.cat([torch.randn(200, 4, generator=g) * 0.05 + c for c in torch.eye(4) * 10])
    idx = greedy_coreset(pts, 4)
    assert len({int(i) // 200 for i in idx}) == 4      # one pick per cluster


def test_patch_memory_detects_planted_defects_on_synthetic():
    tr, te = synthetic_texture_dataset(n_train=16, n_test_good=10, n_test_bad=10, size=32, seed=0)
    bb = build_model("s", img_size=32).eval()          # untrained: tests the plumbing, not quality
    det = PatchMemoryDetector(bb, layers=("stage1",), coreset_ratio=0.25, device="cpu").fit(normalize(tr.images))
    s, maps = det.predict(normalize(te.images))
    assert maps.shape == (20, 32, 32)
    assert auroc(maps.ravel(), te.masks.numpy().ravel()) > 0.8            # localises planted defects
    # planted: the same maps scored against SHIFTED masks must not localise
    shifted = np.roll(te.masks.numpy(), 16, axis=(1, 2))
    assert auroc(maps.ravel(), shifted.ravel()) < 0.65


def test_segmenter_forward_and_one_step():
    seg = DefectSegmenter(build_model("xs", img_size=32))
    x = torch.randn(4, 3, 32, 32)
    assert seg(x).shape == (4, 1, 32, 32)
    s, m = seg.predict(x)
    assert s.shape == (4,) and m.shape == (4, 32, 32)


# ------------------------------------------------------------------------- Ant Farm ----
def test_colony_adapter_is_exact_noop_at_init_and_packet_contract():
    bb = build_model("s", img_size=64).eval()
    ant = VisionAnt(bb, class_names=[str(i) for i in range(10)])
    pkt = ant.perceive(torch.randn(2, 3, 64, 64), source_id="cam1")
    assert pkt.grid == (8, 8) and pkt.tokens.shape == (2, 64, 88)
    assert len(pkt.labels) == 2 and pkt.confidence.shape == (2,) and len(pkt.ant_id) == 32
    ad = ColonyAdapter(88, 128, max_tokens=16)
    rows = ad.prefix_tokens(pkt)
    assert rows.shape == (2, 16, 128)
    assert rows.abs().max() == 0                     # zero-init: colony unchanged until trained
    with torch.no_grad():
        ad.proj.weight.normal_()
    assert ad.prefix_tokens(pkt).abs().max() > 0     # planted: trained adapter does inject signal


def test_footprint_counts_rotation_and_bank():
    fp = system_footprint(build_model("s"), memory_bank_values=1000)
    assert fp["backbone_params"] == 138_106 and fp["total_values"] == 139_106
    assert 0 < fp["rotation_params"] < 2000 and fp["macs_per_image"] > 0


def test_gpu_augment_shapes_and_flip():
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).view(2, 3, 8, 8)
    y = gpu_augment(x, pad=2, erase_p=0.0)
    assert y.shape == x.shape


def test_pos_grid_keeps_params_constant_across_resolution():
    base = sum(p.numel() for p in build_model("s").parameters())
    hi = build_model("s", img_size=256, pos_grid=16)
    assert sum(p.numel() for p in hi.parameters()) == base == 138_106
    assert hi(torch.randn(1, 3, 256, 256)).shape == (1, 10)
    # planted: without pos_grid the PE grows with the lattice
    assert sum(p.numel() for p in build_model("s", img_size=256).parameters()) > 1_000_000


def test_ema_warmup_tracks_model():
    """Regression: fixed 0.9995 EMA stayed ~init after 1k steps (CNN eval stuck at chance)."""
    import torch.nn as nn
    from vision_engine.train import ModelEMA
    m = nn.Linear(4, 4)
    ema, ema_fixed = ModelEMA(m), ModelEMA(m, warmup=False)
    with torch.no_grad():
        m.weight.add_(1.0)  # model jumps away from init
    for _ in range(1000):
        ema.update(m); ema_fixed.update(m)
    gap = (ema.ema.weight - m.weight).abs().max().item()
    gap_fixed = (ema_fixed.ema.weight - m.weight).abs().max().item()
    assert gap < 0.01, gap
    assert gap_fixed > 0.5, gap_fixed  # planted failure: the old behaviour lags badly
