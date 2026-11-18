"""Activation fake-quantisation: grid, fusion rule, and that it actually changes outputs."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine.actquant import ActQuant, _quantisable, calibrate, fake_quant  # noqa: E402
from vision_engine.baselines import build_baseline  # noqa: E402
from vision_engine.pure import build_pure  # noqa: E402


def test_fake_quant_grid():
    x = torch.linspace(-1, 3, 1000)
    q = fake_quant(x, -1.0, 3.0, 2)
    assert len(torch.unique(q)) == 4                      # 2 bits -> 4 levels
    assert (q - x).abs().max() <= 4 / 3 / 2 + 1e-6        # within half a step
    assert len(torch.unique(fake_quant(x, -1.0, 3.0, 8))) > 200   # planted: 8 bits is much finer


def test_fusion_rule_skips_conv_and_bn_before_activation():
    m = build_baseline("cnn_w8").eval()
    names = _quantisable(m, torch.randn(7, 3, 32, 32))
    assert not any(n.endswith(".conv") or n.endswith(".bn") for n in names), names   # fused into the activation
    assert any(n.endswith(".act") for n in names)


def test_quantisation_changes_outputs_and_8bit_is_close():
    torch.manual_seed(0)
    for m in (build_baseline("cnn_w8").eval(), build_pure("s").eval()):
        x = torch.randn(16, 3, 32, 32)
        r = calibrate(m, x, bits_list=(8, 2))
        with torch.no_grad():
            y = m(x)
            with ActQuant(m, r[8], 8):
                y8 = m(x)
            with ActQuant(m, r[2], 2):
                y2 = m(x)
            assert torch.equal(m(x), y)                   # hooks removed on exit
        assert (y8 - y).abs().mean() < (y2 - y).abs().mean()
        assert not torch.equal(y2, y)                     # planted: quantisation must bite


def test_weight_path_modules_are_not_quantised():
    """The Givens mixer acts on the materialised rotation weight, not on activations: quantising it would quantise weights."""
    names = _quantisable(build_pure("s").eval(), torch.randn(7, 3, 32, 32))
    assert names and not any(n.endswith(".mixer") for n in names), [n for n in names if n.endswith(".mixer")]


def test_edge_layers_cover_first_and_classifier():
    from vision_engine.actquant import edge_layers
    x = torch.randn(7, 3, 32, 32)
    cnn = edge_layers(build_baseline("cnn_w8").eval(), x)
    assert any(n.startswith("net.0") for n in cnn) and any(n.startswith("head") for n in cnn), cnn
    pure = build_pure("s").eval()
    e = edge_layers(pure, x)
    assert any(n.startswith("stem") for n in e) and any(n.startswith("head") for n in e), e
    assert len(e) < len(_quantisable(pure, x)) / 3          # planted: the exemption must stay small
