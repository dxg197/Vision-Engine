"""Post-training activation fake-quantisation: does a model keep its accuracy with b-bit activations?

Hypothesis under test (RAM gate 4): rotation layers preserve norms, so DTRN activations have bounded ranges and might
tolerate low-bit storage better than an equal-size CNN. Peak activation RAM scales with bits, so 4-bit activations
would halve the int8 RAM.

Rule, applied identically to every architecture:
  * every module output that a deployed graph would store is quantised per tensor, affine, b bits, with the clip
    range calibrated on training images (best of three percentiles by MSE, chosen separately for each bit width);
  * outputs consumed directly by BatchNorm or an activation are NOT quantised (conv+BN+act fuse in int8 runtimes);
  * pass-through modules (Identity, Dropout, Flatten) are skipped;
  * non-leaf modules are included, so residual sums at block outputs are quantised too;
  * weights stay fp32 (this isolates activations), and the input image is already uint8; modules that run on weights
    (the Givens mixer folded into a materialised Kronecker rotation) are excluded by a probe batch-size check.
Known gap: intermediates inside a module's functional forward (e.g. the rotated tensor inside RoPEMixer, or a
residual add that is not a module output) stay fp32. This affects both families; DTRN has more such intermediates.
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

ACTS = (nn.ReLU, nn.ReLU6, nn.SiLU, nn.GELU, nn.Hardswish, nn.Sigmoid, nn.Tanh, nn.LeakyReLU)
PASS = (nn.Identity, nn.Dropout, nn.Dropout2d, nn.Flatten)
PCTS = (99.9, 99.99, 100.0)
PROBE = 7   # odd probe batch size, unlikely to equal any weight dimension


def fake_quant(x: torch.Tensor, lo: float, hi: float, bits: int) -> torch.Tensor:
    n = 2 ** bits - 1
    scale = max(hi - lo, 1e-8) / n
    return (torch.round((x.clamp(lo, hi) - lo) / scale) * scale + lo).to(x.dtype)


def _quantisable(model: nn.Module, x: torch.Tensor, with_ptrs: bool = False):
    """Names of modules whose output a deployed graph stores (see module docstring), in execution order."""
    rec = []    # (name, module, input data_ptrs, output data_ptr)
    alive = []  # hold every output so the allocator cannot reuse a pointer and fake a match

    def mk(name):
        def hook(m, i, o):
            # batch-dim check: modules that run on weights (e.g. the Givens mixer folded into a materialised rotation)
            # produce tensors without the probe batch size, and are not activations
            if isinstance(o, torch.Tensor) and o.dim() > 0 and o.shape[0] == PROBE:
                rec.append((name, m, {t.data_ptr() for t in i if isinstance(t, torch.Tensor)}, o.data_ptr()))
                alive.append(o); alive.extend(t for t in i if isinstance(t, torch.Tensor))
        return hook

    hs = [m.register_forward_hook(mk(n)) for n, m in model.named_modules() if n]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    keep, ptrs = [], []
    for idx, (name, m, ins, out) in enumerate(rec):
        if isinstance(m, PASS) or name in keep:
            continue
        # consumed by a later BN/activation -> fused; inplace activations share the pointer of their input, so only
        # count consumers that run after this module
        later = {p for n2, m2, ins2, _ in rec[idx + 1:] if isinstance(m2, (nn.BatchNorm1d, nn.BatchNorm2d) + ACTS)
                 for p in ins2}
        if out in later:
            continue
        keep.append(name)
        ptrs.append(out)
    return list(zip(keep, ptrs)) if with_ptrs else keep


def edge_layers(model: nn.Module, x: torch.Tensor) -> List[str]:
    """The usual int8-runtime exemption, applied identically to every model: the first layer's output and the last
    layer's input and output stay at 8 bits. In execution order, that is the first distinct stored tensor and the last two
    (classifier input and logits), plus every module name that returns one of those same tensors (e.g. a parent block)."""
    named = _quantisable(model, x, with_ptrs=True)
    order = list(dict.fromkeys(p for _, p in named))
    edge = {order[0], *order[-2:]}
    return [n for n, p in named if p in edge]


@torch.no_grad()
def calibrate(model: nn.Module, x_calib: torch.Tensor, bits_list=(8, 6, 4, 3), bs: int = 250,
              sample: int = 200_000) -> Dict[int, Dict[str, tuple]]:
    """Per-module clip range for each bit width, from normalised calibration images."""
    model.eval()
    names = set(_quantisable(model, x_calib[:PROBE]))
    samples: Dict[str, List[torch.Tensor]] = {n: [] for n in names}
    g = torch.Generator().manual_seed(0)

    def mk(name):
        def hook(m, i, o):
            v = o.detach().flatten().float()
            k = min(v.numel(), sample // max(1, len(x_calib) // bs))
            samples[name].append(v[torch.randint(v.numel(), (k,), generator=g)])
        return hook

    hs = [m.register_forward_hook(mk(n)) for n, m in model.named_modules() if n in names]
    for i in range(0, len(x_calib), bs):
        model(x_calib[i:i + bs])
    for h in hs:
        h.remove()
    ranges: Dict[int, Dict[str, tuple]] = {b: {} for b in bits_list}
    for n, vs in samples.items():
        v = torch.cat(vs)
        cands = [(torch.quantile(v, 1 - p / 100).item() if p < 100 else v.min().item(),
                  torch.quantile(v, p / 100).item() if p < 100 else v.max().item()) for p in PCTS]
        for b in bits_list:
            ranges[b][n] = min(cands, key=lambda c: (fake_quant(v, c[0], c[1], b) - v).pow(2).mean().item())
    return ranges


class ActQuant:
    """Context manager: installs fake-quant hooks with the given ranges. `bits` is one width, or a {name: width} map."""

    def __init__(self, model: nn.Module, ranges: Dict[str, tuple], bits):
        self.model, self.ranges, self.bits, self.hs = model, ranges, bits, []

    def __enter__(self):
        for n, m in self.model.named_modules():
            if n in self.ranges:
                lo, hi = self.ranges[n]
                self.hs.append(m.register_forward_hook(
                    lambda mod, i, o, lo=lo, hi=hi, b=(self.bits[n] if isinstance(self.bits, dict) else self.bits):
                    fake_quant(o, lo, hi, b)))
        return self

    def __exit__(self, *a):
        for h in self.hs:
            h.remove()
