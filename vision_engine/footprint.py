"""Total-system footprint accounting: params, bytes, MACs, latency.

The proposal's rule: compare TOTAL system footprint, including preprocessing, feature
extraction and memory banks — not just the rotation parameters. `system_footprint` therefore
adds anomaly memory banks and heads to the backbone numbers.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .model import count_params


@torch.no_grad()
def count_macs(model: nn.Module, shape=(1, 3, 32, 32), fn=None) -> int:
    """Multiply-accumulates for Conv2d/Linear (+ the Givens rounds, 4 MAC per pair) via hooks."""
    macs = [0]
    hooks = []

    def conv_hook(m, i, o):
        macs[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, i, o):
        macs[0] += o.numel() * m.in_features

    def rot_hook(m, i, o):
        tokens = i[0].numel() // i[0].shape[-1]
        macs[0] += tokens * 4 * sum(t.numel() for t in m.thetas)

    def kron_hook(m, i, o):              # pure DTRN: R_i applied along each mode costs N * d_i per token
        tokens = i[0].numel() // i[0].shape[-1]
        macs[0] += tokens * (m.N * sum(m.dims) + (2 * m.N if m.mixer is not None else 0))   # mode products + Givens mixer

    def ropemix_hook(m, i, o):           # two pair rotations (4 MAC/pair each) + a 3x3 box sum per channel
        x = i[0]
        macs[0] += x.numel() * (2 * 2 + 9)

    from .rotations import FusedSparseGivens
    from .pure import KroneckerRotation, RoPEMixer
    inner = {id(k.mixer) for k in model.modules() if isinstance(k, KroneckerRotation) and k.mixer is not None}
    for m in model.modules():
        if id(m) in inner:               # counted per token in kron_hook (the forward folds it into the weight)
            continue
        if isinstance(m, KroneckerRotation):
            hooks.append(m.register_forward_hook(kron_hook))
        elif isinstance(m, RoPEMixer):
            hooks.append(m.register_forward_hook(ropemix_hook))
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
        elif isinstance(m, FusedSparseGivens):
            hooks.append(m.register_forward_hook(rot_hook))
    model.eval()
    p = next(model.parameters())
    x = torch.randn(*shape, device=p.device)
    (fn or model)(x)
    for h in hooks:
        h.remove()
    return macs[0]


@torch.no_grad()
def peak_activation_values(model: nn.Module, shape=(1, 3, 32, 32)) -> int:
    """Microcontroller RAM proxy: the largest (input + output) element count of any leaf module, batch 1.

    On an MCU the weights sit in flash and activations in SRAM; with layer-by-layer execution the peak SRAM is roughly
    the largest input+output pair (residual streams add one more live tensor, so this is a lower bound). Values, not bytes:
    x1 for int8, x4 for fp32.
    """
    peak = [0]

    def hook(m, i, o):
        if isinstance(i[0], torch.Tensor) and isinstance(o, torch.Tensor):
            peak[0] = max(peak[0], i[0].numel() + o.numel())

    hooks = [m.register_forward_hook(hook) for m in model.modules() if not list(m.children())]
    model.eval()
    p = next(model.parameters())
    model(torch.randn(*shape, device=p.device))
    for h in hooks:
        h.remove()
    return peak[0]


def system_footprint(backbone: nn.Module, img_shape=(1, 3, 32, 32), extra_params: int = 0,
                     memory_bank_values: int = 0, name: str = "") -> Dict[str, object]:
    p = count_params(backbone, trainable_only=False)
    rot = sum(t.numel() for n, t in backbone.named_parameters() if ".rot." in n)
    fwd = backbone.forward_features if hasattr(backbone, "forward_features") else None
    return {"name": name, "backbone_params": p, "rotation_params": rot, "head_params": extra_params,
            "memory_bank_values": memory_bank_values,
            "total_values": p + extra_params + memory_bank_values,
            "total_mb_fp32": round((p + extra_params + memory_bank_values) * 4 / 2**20, 3),
            "total_mb_int8_est": round((p + extra_params + memory_bank_values) / 2**20, 3),
            "macs_per_image": count_macs(backbone, img_shape, fwd) // img_shape[0]}
