"""The late-wide CNN control (cnn_lw_*) must sit at the PE body's RAM while matching its parameter count."""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_engine.cli import _backbone  # noqa: E402
from vision_engine.footprint import peak_activation_values  # noqa: E402


def test_late_wide_cnn_costs_params_not_ram():
    small, wide = _backbone("cnn_lw_60_128x2_192x3", 32), _backbone("cnn_lw_60_160x3_256x4", 32)
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(wide) > 2 * n(small)                                            # much bigger later stages ...
    assert peak_activation_values(wide) == peak_activation_values(small)     # ... at the same peak (stage-1 width)
    narrow = _backbone("cnn_lw_30_160x3_256x4", 32)
    assert peak_activation_values(narrow) < peak_activation_values(wide)     # planted: stage-1 width does set RAM
    f = wide.forward_features(torch.randn(2, 3, 32, 32))
    assert f["stage1"].shape == (2, 256, 60) and f["hw3"] == (4, 4) and wide(torch.randn(2, 3, 32, 32)).shape == (2, 10)
