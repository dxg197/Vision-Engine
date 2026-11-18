"""v44: RAM-first PE-GADTRN. The v43 body, re-stemmed so that peak activation RAM is set by the body, not the stem.

Diagnosis (footprint.peak_activation_values, CIFAR 32 px, int8 values = bytes)
-------------------------------------------------------------------------------
    v43 PE-GADTRN-S   peak 81,920  = stem.1/stem.2 (BN, SiLU) on the full-resolution 40-channel map, 32x32x40 in + out
                      body peak 20,480 = any 16x16x40 in+out pair (LayerNorm, depthwise conv, PatchMerge norm)
    CompactCNN-w32    peak 65,536  = first SepConvBlock at full resolution, 32x32x32 in + out

So 75 % of v43-S's RAM buys one 3x3 conv at full resolution. The body that scores 85 % runs in 20 KB (lower
bound: a residual stream adds one more live 16x16x40 tensor, see `peak_activation_values_resid`). The body's RAM is
set by stage 1 alone (256 tokens x 40 ch); stages 2 and 3 are 64x64 and 16x88 values, so widening or deepening them
is free in RAM (not in MACs or params, which the user's criterion does not count).

What is new here (nothing in model.py / baselines.py changes)
------------------------------------------------------------
    NarrowStem      3x3 conv in->c at full resolution (c = 8 default), BN, SiLU, then a dense 3x3 stride-2 conv
                    c->d1, BN, SiLU. Full-res tensor is 32x32x8 = 8,192 values; stem peak = 8,192 + 10,240.
    S2DStem         space-to-depth 2x2 (PixelUnshuffle: 3 -> 12 ch at 16x16) then 3x3 conv 12->d1, BN, SiLU, then
                    a depthwise-separable 3x3 at 16x16. No full-resolution feature map at all; stem peak 13,312.
    "v43"           the published stem, kept so the subclass with stem="v43" IS the published model (asserted).
    bodies          s  = v43-S body (40,64,88)/(2,2,4)/(20,32,44)        20 KB body
                    w  = late-wide (40,96,160)/(2,3,4)/(20,48,80)        20 KB body: stages 2-3 widened for free
                    wd = late-wide and deeper (40,96,160)/(3,3,5)/(20,48,80)
                    xs = v43-XS body (24,40,56)/(1,2,2)/(12,20,28)       12 KB body
    CompactCNNNarrowStem  the SAME stem trick applied to the CNN (conv 3->8 at full res, then straight to the
                    stride-2 2w stage). Mandatory control: MCUNetV2-style early-stage RAM tricks help CNNs too, so a
                    PE-GADTRN gain only counts if it survives this arm at equal RAM.
    peak_activation_values_resid  the leaf in+out peak PLUS the live residual stream inside a residual block.
                    CompactCNN has no residual, so its number is unchanged; PE-GADTRN's rises by one stage-1 tensor.

CLI names (cli._backbone): pe44_<body>_<stem>[_rope][_norot], stem in n8 / n12 / n16 / s2d / v43;  cnn_ns_w<N>.
    pe44_s_n8      v43-S body, narrow stem c=8      peak 20,480 (resid 30,720)
    pe44_w_n8      late-wide body, narrow stem      peak 20,480 (resid 30,720)
    cnn_ns_w20     equal-RAM CNN control            peak 20,480
    cnn_ns_w32     32 KB CNN control                peak 32,768
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .baselines import CompactCNN, ConvBNAct, SepConvBlock
from .model import PEGADTRNBlock, PEGADTRNConfig, PEGADTRNVision, PRESETS as V43_PRESETS, count_params


class NarrowStem(nn.Module):
    """Full-resolution conv with few channels, then a dense stride-2 3x3 conv up to the body width."""

    def __init__(self, in_chans: int, d1: int, c: int = 8):
        super().__init__()
        self.c = int(c)
        self.net = nn.Sequential(
            nn.Conv2d(in_chans, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.SiLU(inplace=True),
            nn.Conv2d(c, d1, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(d1), nn.SiLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class S2DStem(nn.Module):
    """Space-to-depth first: the network never holds a feature map at input resolution."""

    def __init__(self, in_chans: int, d1: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(4 * in_chans, d1, 3, padding=1, bias=False), nn.BatchNorm2d(d1), nn.SiLU(inplace=True),
            nn.Conv2d(d1, d1, 3, padding=1, groups=d1, bias=False), nn.Conv2d(d1, d1, 1, bias=False),
            nn.BatchNorm2d(d1), nn.SiLU(inplace=True))

    def forward(self, x):
        return self.net(x)


BODIES: Dict[str, PEGADTRNConfig] = {
    "s": V43_PRESETS["s"],
    "xs": V43_PRESETS["xs"],
    "m": V43_PRESETS["m"],
    # NEW: stage-1 width fixed at 40 (it alone sets the RAM); stages 2-3 widened / deepened where RAM is free
    "w": PEGADTRNConfig((40, 96, 160), (2, 3, 4), (20, 48, 80), drop=0.05, drop_path=0.08, givens_rounds=2),
    "wd": PEGADTRNConfig((40, 96, 160), (3, 3, 5), (20, 48, 80), drop=0.05, drop_path=0.10, givens_rounds=2),
}

STEMS = ("v43", "n8", "n12", "n16", "s2d")


def make_stem(stem: str, in_chans: int, d1: int) -> Optional[nn.Module]:
    if stem == "v43":
        return None
    if stem == "s2d":
        return S2DStem(in_chans, d1)
    if stem.startswith("n") and stem[1:].isdigit():
        return NarrowStem(in_chans, d1, int(stem[1:]))
    raise ValueError(f"unknown v44 stem {stem!r}; choose from {STEMS}")


class PEGADTRNv44(PEGADTRNVision):
    """PEGADTRNVision with a replaceable stem. stem="v43" leaves the published model untouched (same RNG order,
    so the same seed gives the same weights and outputs as `model.build_model`)."""

    def __init__(self, cfg: PEGADTRNConfig, stem: str = "n8"):
        super().__init__(cfg)
        self.stem_name = stem
        new = make_stem(stem, cfg.in_chans, cfg.dims[0])
        if new is not None:
            new.apply(self._init_weights)
            self.stem = new


class CompactCNNNarrowStem(CompactCNN):
    """CompactCNN with the full-resolution SepConvBlock removed and a c-channel stem conv: the control arm."""

    def __init__(self, width=32, num_classes=10, drop=0.05, in_chans=3, stem_width=8):
        nn.Module.__init__(self)
        w, c = width, stem_width
        self.net = nn.Sequential(
            ConvBNAct(in_chans, c), SepConvBlock(c, 2 * w, 2, drop),
            SepConvBlock(2 * w, 2 * w, 1, drop), SepConvBlock(2 * w, 3 * w, 2, drop),
            SepConvBlock(3 * w, 3 * w, 1, drop), SepConvBlock(3 * w, 4 * w, 2, drop),
            SepConvBlock(4 * w, 4 * w, 1, drop))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop),
                                  nn.Linear(4 * w, num_classes))
        self.feature_dims = (2 * w, 3 * w, 4 * w)

    def forward_features(self, x) -> Dict[str, object]:
        n = self.net
        f1 = n[2](n[1](n[0](x)))      # stride 2
        f2 = n[4](n[3](f1))           # stride 4
        f3 = n[6](n[5](f2))           # stride 8
        tok = lambda f: f.flatten(2).transpose(1, 2)
        return {"stage1": tok(f1), "hw1": tuple(f1.shape[-2:]), "stage2": tok(f2), "hw2": tuple(f2.shape[-2:]),
                "stage3": tok(f3), "hw3": tuple(f3.shape[-2:]), "tokens": tok(f3), "pooled": f3.mean((2, 3))}


class CompactCNNLateWide(CompactCNN):
    """The fair control for pe44_*_n8 at equal RAM AND equal parameters: the same narrow stem, a narrow stride-2 stage
    (which sets peak RAM), and wide, deep stride-4/8 stages (which cost parameters and MACs but no peak RAM), mirroring
    the PE 'w' body. Named cnn_lw_<s1>_<s2>x<n2>_<s3>x<n3>."""

    def __init__(self, s1=60, s2=160, n2=3, s3=256, n3=4, num_classes=10, drop=0.05, in_chans=3, stem_width=8):
        nn.Module.__init__(self)
        layers = [ConvBNAct(in_chans, stem_width), SepConvBlock(stem_width, s1, 2, drop), SepConvBlock(s1, s1, 1, drop)]
        layers += [SepConvBlock(s1, s2, 2, drop)] + [SepConvBlock(s2, s2, 1, drop) for _ in range(n2 - 1)]
        layers += [SepConvBlock(s2, s3, 2, drop)] + [SepConvBlock(s3, s3, 1, drop) for _ in range(n3 - 1)]
        self.net = nn.Sequential(*layers)
        self.cut = (3, 3 + n2)                                       # stage boundaries in self.net
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(s3, num_classes))
        self.feature_dims = (s1, s2, s3)

    def forward_features(self, x) -> Dict[str, object]:
        f1 = self.net[:self.cut[0]](x); f2 = self.net[self.cut[0]:self.cut[1]](f1); f3 = self.net[self.cut[1]:](f2)
        tok = lambda f: f.flatten(2).transpose(1, 2)
        return {"stage1": tok(f1), "hw1": tuple(f1.shape[-2:]), "stage2": tok(f2), "hw2": tuple(f2.shape[-2:]),
                "stage3": tok(f3), "hw3": tuple(f3.shape[-2:]), "tokens": tok(f3), "pooled": f3.mean((2, 3))}


def parse_name(kind: str) -> Dict[str, object]:
    """pe44_<body>_<stem>[_rope][_norot]  |  cnn_ns_w<N>"""
    parts = kind.split("_")
    if parts[0] == "cnn" and parts[1] == "lw":                        # cnn_lw_60_160x3_256x4
        s2, n2 = map(int, parts[3].split("x")); s3, n3 = map(int, parts[4].split("x"))
        return {"family": "cnn_lw", "s1": int(parts[2]), "s2": s2, "n2": n2, "s3": s3, "n3": n3}
    if parts[0] == "cnn" and parts[1] == "ns":
        return {"family": "cnn_ns", "width": int(parts[2][1:])}
    if parts[0] != "pe44" or len(parts) < 3:
        raise ValueError(f"not a v44 model name: {kind!r}")
    body, stem, flags = parts[1], parts[2], set(parts[3:])
    if body not in BODIES:
        raise ValueError(f"unknown v44 body {body!r}; choose from {tuple(BODIES)}")
    if stem not in STEMS:
        raise ValueError(f"unknown v44 stem {stem!r}; choose from {STEMS}")
    bad = flags - {"rope", "norot"}
    if bad:
        raise ValueError(f"unknown v44 flags {sorted(bad)}")
    return {"family": "pe44", "body": body, "stem": stem, "rope": "rope" in flags, "norot": "norot" in flags}


def build_v44(kind: str, img_size: int = 32, in_chans: int = 3, num_classes: int = 10) -> nn.Module:
    p = parse_name(kind)
    if p["family"] == "cnn_ns":
        return CompactCNNNarrowStem(p["width"], num_classes=num_classes, in_chans=in_chans)
    if p["family"] == "cnn_lw":
        return CompactCNNLateWide(p["s1"], p["s2"], p["n2"], p["s3"], p["n3"], num_classes=num_classes, in_chans=in_chans)
    base = BODIES[p["body"]].to_dict()
    base.update(img_size=img_size, in_chans=in_chans, num_classes=num_classes,
                pos_grid=16 if img_size > 32 else None)
    if p["norot"]:
        base["givens_rounds"] = 0
    if p["rope"]:
        base["pos_mode"] = "rope"
    for k in ("dims", "depths", "ranks"):
        base[k] = tuple(base[k])
    return PEGADTRNv44(PEGADTRNConfig(**base), stem=p["stem"])


RESIDUAL_BLOCKS: Tuple[type, ...] = (PEGADTRNBlock,)


@torch.no_grad()
def fold_rotations_(model: nn.Module) -> int:
    """Inference-time restructure, exact: a(Rz) = (A R) z, so fold every LowRankTensorGate's Givens rotation R into
    its `a` and `b` projections and drop the rotation op (what `export.py` does for the NumPy graph).

    Why it matters for RAM: the training-time rotation (`FusedSparseGivens`) rotates pairs into a stacked tensor and
    writes them into a clone, so at that op the arena planner holds residual x + z + y_pair + clone = 4 stage-1
    tensors (40,960 for pe44_s). Folded, the gate's peak is x + z + a(z) + b(z) = 30,720, the same as the
    no-rotation ablation and the same as the geometry branch (x + conv in + conv out). Returns the number of gates
    folded. The model then has 0 rotation parameters (thetas removed), so the deployed figure is also honest in flash.
    """
    from .model import LowRankTensorGate
    from .rotations import FusedSparseGivens, rotation_matrix
    n = 0
    for m in model.modules():
        if isinstance(m, LowRankTensorGate) and isinstance(m.rot, FusedSparseGivens) and m.rot.rounds > 0:
            R = rotation_matrix(m.rot, m.rot.dim)                 # z_rot = z @ R.T  ->  a(z_rot) = z @ (A R).T
            m.a.weight.copy_(m.a.weight @ R)
            m.b.weight.copy_(m.b.weight @ R)
            m.rot = nn.Identity()
            n += 1
    return n


@torch.no_grad()
def peak_activation_values_resid(model: nn.Module, shape=(1, 3, 32, 32)) -> int:
    """`footprint.peak_activation_values` plus the residual stream: inside a residual block the block input stays live
    while its sub-layers run, so the honest layer-by-layer peak is leaf in + leaf out + every enclosing residual input.
    Models without residual blocks (CompactCNN) give exactly the footprint.py number. Still a lower bound for
    functional intermediates (e.g. the gelu(a) * b product inside LowRankTensorGate)."""
    from .baselines import _ResBlock
    resid_types = RESIDUAL_BLOCKS + (_ResBlock,)
    live: List[int] = []
    peak = [0]

    def pre(m, i):
        live.append(i[0].numel())

    def post(m, i, o):
        live.pop()

    def leaf(m, i, o):
        if isinstance(i[0], torch.Tensor) and isinstance(o, torch.Tensor):
            peak[0] = max(peak[0], i[0].numel() + o.numel() + sum(live))

    hooks = []
    for m in model.modules():
        if isinstance(m, resid_types):
            hooks += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
        elif not list(m.children()):
            hooks.append(m.register_forward_hook(leaf))
    model.eval()
    p = next(model.parameters())
    model(torch.randn(*shape, device=p.device))
    for h in hooks:
        h.remove()
    return peak[0]


def footprint_row(kind: str, shape=(1, 3, 32, 32)) -> Dict[str, object]:
    from .footprint import count_macs, peak_activation_values
    m = build_v44(kind) if (kind.startswith(("pe44_", "cnn_ns_", "cnn_lw_"))) else None
    if m is None:
        from .cli import _backbone
        m = _backbone(kind, shape[-1])
    return {"name": kind, "params": count_params(m), "peak_kb": peak_activation_values(m, shape) / 1024,
            "peak_resid_kb": peak_activation_values_resid(m, shape) / 1024,
            "macs": count_macs(m, shape)}
