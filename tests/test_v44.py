"""v44 RAM-first stems. Each property has a planted failure next to it (style of test_pure.py)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine.baselines import CompactCNN, build_baseline  # noqa: E402
from vision_engine.cli import _backbone  # noqa: E402
from vision_engine.footprint import peak_activation_values  # noqa: E402
from vision_engine.model import build_model, count_params  # noqa: E402
from vision_engine.v44 import (CompactCNNNarrowStem, NarrowStem, PEGADTRNv44, S2DStem, build_v44,  # noqa: E402
                               fold_rotations_, parse_name, peak_activation_values_resid)

torch.manual_seed(0)


def test_v43_stem_is_the_published_model():
    torch.manual_seed(3); ref = build_model("s")
    torch.manual_seed(3); v44 = build_v44("pe44_s_v43")
    assert count_params(v44) == count_params(ref) == 138_106
    x = torch.randn(2, 3, 32, 32)
    ref.eval(); v44.eval()
    assert torch.equal(ref(x), v44(x))                         # same RNG order -> identical weights and outputs
    torch.manual_seed(3); other = build_v44("pe44_s_n8").eval()
    assert not torch.allclose(other(x), ref(x))                 # planted: a different stem is a different model
    assert isinstance(other.stem, NarrowStem) and other.stem.c == 8


def test_narrow_stem_moves_the_peak_into_the_body():
    ref, n8 = build_model("s"), build_v44("pe44_s_n8")
    assert peak_activation_values(ref) == 81_920                # stem.1 / stem.2 on the 32x32x40 map
    assert peak_activation_values(n8) == 20_480                 # the 16x16x40 body pair; stem is below it
    stem_peak = peak_activation_values(n8.stem, (1, 3, 32, 32))
    assert stem_peak == 20_480                                  # its BN/SiLU on the 16x16x40 output = body pair
    full_res = peak_activation_values(n8.stem.net[:3], (1, 3, 32, 32))
    assert full_res == 2 * 32 * 32 * 8 == 16_384 < 20_480       # the full-resolution map no longer dominates
    n16 = build_v44("pe44_s_n16")                               # planted: c=16 at full res re-dominates the body
    assert peak_activation_values(n16) == 32_768 > 20_480
    s2d = build_v44("pe44_s_s2d")
    assert isinstance(s2d.stem, S2DStem) and peak_activation_values(s2d) == 20_480
    assert peak_activation_values(s2d.stem, (1, 3, 32, 32)) == 20_480   # its 16x16 sep-conv equals the body pair


def test_late_wide_body_costs_no_ram():
    s, w = build_v44("pe44_s_n8"), build_v44("pe44_w_n8")
    assert count_params(w) > 2 * count_params(s)                # much bigger in params ...
    assert peak_activation_values(w) == peak_activation_values(s) == 20_480   # ... same RAM
    assert peak_activation_values_resid(w) == peak_activation_values_resid(s) == 30_720
    wide1 = PEGADTRNv44(type(s.cfg)((64, 96, 160), (2, 3, 4), (32, 48, 80)), stem="n8")
    assert peak_activation_values(wide1) == 32_768              # planted: widening STAGE 1 is what costs RAM


def test_residual_estimator_adds_exactly_one_stream_for_pe_and_nothing_for_cnn():
    n8 = build_v44("pe44_s_n8")
    assert peak_activation_values_resid(n8) == peak_activation_values(n8) + 256 * 40
    cnn = build_baseline("cnn_w32")
    assert peak_activation_values_resid(cnn) == peak_activation_values(cnn) == 65_536
    r8 = build_baseline("resnet8")
    assert peak_activation_values_resid(r8) > peak_activation_values(r8)   # planted: ResNet has residuals too


def test_cnn_control_matches_pe_ram_and_cli_routes_it_correctly():
    ctrl = build_v44("cnn_ns_w20")
    assert isinstance(ctrl, CompactCNNNarrowStem) and peak_activation_values(ctrl) == 20_480
    assert peak_activation_values(build_baseline("cnn_w20")) == 40_960     # planted: the plain CNN at w20 is 2x
    f = ctrl.forward_features(torch.randn(2, 3, 32, 32))
    assert f["hw1"] == (16, 16) and f["stage1"].shape == (2, 256, 40) and f["pooled"].shape == (2, 80)
    m = _backbone("cnn_ns_w20", 32)
    assert type(m) is CompactCNNNarrowStem                     # not swallowed by the cnn_w<N> parser
    assert type(_backbone("cnn_w20", 32)) is CompactCNN
    assert isinstance(_backbone("pe44_w_n8_rope", 32), PEGADTRNv44)


def test_name_grammar_and_flags():
    p = parse_name("pe44_w_s2d_rope_norot")
    assert p == {"family": "pe44", "body": "w", "stem": "s2d", "rope": True, "norot": True}
    m = build_v44("pe44_s_n8_norot")
    assert all(t.numel() == 0 for b in m.s1 for t in b.mix.rot.thetas)
    r = build_v44("pe44_s_n8_rope")
    assert r.pos is None and r.cfg.pos_mode == "rope"
    for bad in ("pe44_s", "pe44_zz_n8", "pe44_s_n7x", "pe44_s_n8_fast", "pe_gadtrn_s"):
        with pytest.raises(ValueError):
            parse_name(bad)


def test_v44_trains_every_parameter():
    m = build_v44("pe44_w_n8")
    m(torch.randn(2, 3, 32, 32)).sum().backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None]
    assert not dead, dead
    with torch.no_grad():
        assert build_v44("pe44_s_s2d", img_size=64)(torch.randn(1, 3, 64, 64)).shape == (1, 10)


def test_fold_rotations_is_exact_and_removes_the_rotation_op():
    torch.manual_seed(7); m = build_v44("pe44_s_n8").eval()
    gates = lambda model: [b.mix for st in (model.s1, model.s2, model.s3) for b in st]
    with torch.no_grad():
        for g in gates(m):
            for t in g.rot.thetas:
                t.normal_(0, 0.5)                                  # a real rotation, not the 1e-3 init
            g.out.weight.normal_(0, 0.1)                           # and a non-zero output so the gate matters
        for b in (b for st in (m.s1, m.s2, m.s3) for b in st):
            b.g2.fill_(1.0)                                        # layer-scale 1e-3 would hide the gate entirely
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        ref = m(x)
        before = count_params(m)
        n = fold_rotations_(m)
        out = m(x)
    assert n == 8 and torch.allclose(out, ref, atol=1e-5)          # exact up to float rounding
    assert count_params(m) == before - 552                          # the 552 Givens angles are gone
    assert all(isinstance(g.rot, torch.nn.Identity) for g in gates(m))
    assert fold_rotations_(m) == 0                                  # idempotent
    bad = build_v44("pe44_s_n8").eval(); bad.load_state_dict(sd)
    for g in gates(bad):
        g.rot = torch.nn.Identity()                                  # planted: dropping R without folding changes f
    with torch.no_grad():
        assert not torch.allclose(bad(x), ref, atol=1e-3)
