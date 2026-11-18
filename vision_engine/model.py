"""PE-GADTRN vision model — faithful to the v43 preprint, generalised for inspection imagery.

Provenance
----------
Architecture and presets are taken verbatim from the code behind DTRN_PRX_v43 Table V
(`PE_GADTRN_CIFAR10_3Seed_Colab.ipynb`, cells 5-6). Parameter counts are asserted in tests:

    pe_gadtrn_s   138,106 params   v43: 89.71 ± 0.12 % CIFAR-10 (3 seeds)
    pe_gadtrn_m   211,372 params   v43: 91.09 ± 0.14 % CIFAR-10 (3 seeds)

Module and parameter NAMES match the notebook, so a historical checkpoint loads with
`load_state_dict(strict=True)`. tests/test_model.py proves this against a verbatim copy.

The block (per stage, on a token lattice that is never flattened away)
------------------------------------------------------------------------
    x = x + DropPath(g1 * GeometryTokenMixer(LN(x)))     # "GA": 3x3 depthwise + grouped 1x1 on
                                                         #       the 2-D lattice, BN, SiLU
    x = x + DropPath(g2 * LowRankTensorGate(LN(x)))      # rotation R (sparse Givens), then
                                                         # rank-r gated nonlinearity:
                                                         #   out( gelu(A R x) * (B R x) * scale )
"PE" = learned absolute positional encoding added at each stage entry. Stages are joined by
2x2 PatchMerge (TTN-like multiscale merging). Late mean pooling feeds the head.

Generalisations (all default OFF, so the default model is the published one)
---------------------------------------------------------------------------
    img_size   nominal input size for non-32px inputs (inspection imagery)
    pos_grid   decouples the positional-encoding lattice from img_size (keeps params constant)
    in_chans   1 for grayscale microscopy / X-ray
    pos interpolation at runtime if the input lattice differs from the configured one
    forward_features() exposes the multiscale token maps for anomaly detection,
    localisation, few-shot heads, and Ant Farm perception packets.

Honest caveats carried forward from the archive
-----------------------------------------------
* v43: CNNs still lead at matched params on CIFAR-10 (1.31 pp at 5% fewer params).
* The rotation's contribution is the LEAST established component. `givens_rounds=0` gives the
  no-rotation ablation; run it before claiming the rotation earns its place.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotations import FusedSparseGivens

HW = Tuple[int, int]


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x.div(keep) * (keep + torch.rand(shape, dtype=x.dtype, device=x.device)).floor_()


class LowRankTensorGate(nn.Module):
    """Rotation -> rank-r gated nonlinearity -> project back. The dissipative bottleneck.

    The nonlinearity lives in rank space (gelu(a) * b), never in an expanded FFN space. `out`
    is zero-initialised so every block starts as an exact identity residual.
    """

    def __init__(self, dim: int, rank: int, drop: float = 0.0, givens_rounds: int = 2):
        super().__init__()
        self.rot = FusedSparseGivens(dim, givens_rounds)
        self.a = nn.Linear(dim, rank, bias=False)
        self.b = nn.Linear(dim, rank, bias=False)
        self.out = nn.Linear(rank, dim, bias=False)
        self.scale = nn.Parameter(torch.ones(rank))
        self.drop = nn.Dropout(drop)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.a.weight)
        nn.init.xavier_uniform_(self.b.weight)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        z = self.rot(x)
        h = F.gelu(self.a(z)) * self.b(z)
        return self.drop(self.out(h * self.scale))


class GeometryTokenMixer(nn.Module):
    """Geometry awareness: tokens are reshaped back onto their 2-D lattice and mixed locally."""

    def __init__(self, dim: int, groups: int = 4, drop: float = 0.0):
        super().__init__()
        groups = max(1, min(groups, dim))
        while dim % groups != 0 and groups > 1:
            groups -= 1
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.pw = nn.Conv2d(dim, dim, 1, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x, hw: HW):
        B, N, C = x.shape
        H, W = hw
        y = x.transpose(1, 2).reshape(B, C, H, W).contiguous()
        y = F.silu(self.bn(self.pw(self.dw(y))))
        return self.drop(y.flatten(2).transpose(1, 2).contiguous())


class PEGADTRNBlock(nn.Module):
    def __init__(self, dim, rank, drop=0.0, drop_path=0.0, layer_scale=1e-3, givens_rounds=2):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.geo = GeometryTokenMixer(dim, 4, drop)
        self.n2 = nn.LayerNorm(dim)
        self.mix = LowRankTensorGate(dim, rank, drop, givens_rounds)
        self.dp = DropPath(drop_path)
        self.g1 = nn.Parameter(layer_scale * torch.ones(dim))
        self.g2 = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, x, hw: HW):
        x = x + self.dp(self.g1 * self.geo(self.n1(x), hw))
        x = x + self.dp(self.g2 * self.mix(self.n2(x)))
        return x


class PatchMerge(nn.Module):
    """2x2 token merge (Swin/TTN-style): halves the lattice, concatenates 4C, projects."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * in_dim)
        self.proj = nn.Linear(4 * in_dim, out_dim, bias=False)

    def forward(self, x, hw: HW):
        B, N, C = x.shape
        H, W = hw
        if H % 2 or W % 2:
            raise ValueError(f"PatchMerge needs an even lattice, got {H}x{W}; "
                             "use an input size divisible by 8")
        y = x.reshape(B, H, W, C)
        y = torch.cat([y[:, 0::2, 0::2, :], y[:, 1::2, 0::2, :],
                       y[:, 0::2, 1::2, :], y[:, 1::2, 1::2, :]], dim=-1)
        return self.proj(self.norm(y.reshape(B, -1, 4 * C))), (H // 2, W // 2)


@dataclass
class PEGADTRNConfig:
    dims: Tuple[int, int, int] = (40, 64, 88)
    depths: Tuple[int, int, int] = (2, 2, 4)
    ranks: Tuple[int, int, int] = (20, 32, 44)
    num_classes: int = 10
    drop: float = 0.05
    drop_path: float = 0.08
    givens_rounds: int = 2
    img_size: int = 32            # nominal input size; 32 = published model
    in_chans: int = 3
    pos_grid: Optional[int] = None  # stage-1 PE lattice side; None -> img_size // 2 (published).
                                    # Set 16 for high-res inspection: PEs are interpolated at runtime,
                                    # so params stay constant (otherwise stage-1 PE alone is
                                    # (S/2)^2 * d1 = 655k params at 256 px).
    pos_mode: str = "learned"       # "learned" (published v43), "rope" (parameter-free 2-D RoPE
                                    # applied multiplicatively at each stage entry), "none"
    rope_base: float = 100.0

    def to_dict(self):
        return asdict(self)


PRESETS: Dict[str, PEGADTRNConfig] = {
    # verbatim v43 / notebook presets
    "s": PEGADTRNConfig((40, 64, 88), (2, 2, 4), (20, 32, 44), drop=0.05, drop_path=0.08, givens_rounds=2),
    "m": PEGADTRNConfig((48, 72, 96), (2, 3, 5), (24, 40, 56), drop=0.06, drop_path=0.12, givens_rounds=3),
    # NEW, not in v43: an edge-sized point for the frontier sweep (unvalidated)
    "xs": PEGADTRNConfig((24, 40, 56), (1, 2, 2), (12, 20, 28), drop=0.03, drop_path=0.05, givens_rounds=2),
}


def make_config(preset: str = "s", **overrides) -> PEGADTRNConfig:
    base = PRESETS[preset].to_dict()
    base.update({k: v for k, v in overrides.items() if v is not None})
    for k in ("dims", "depths", "ranks"):
        base[k] = tuple(base[k])
    return PEGADTRNConfig(**base)


def _interp_pos(pos: torch.Tensor, src: HW, dst: HW) -> torch.Tensor:
    if src == dst:
        return pos
    C = pos.shape[-1]
    p = pos.reshape(1, src[0], src[1], C).permute(0, 3, 1, 2)
    p = F.interpolate(p, size=dst, mode="bicubic", align_corners=False)
    return p.permute(0, 2, 3, 1).reshape(1, dst[0] * dst[1], C)


def rope2d(x: torch.Tensor, hw: HW, base: float = 100.0) -> torch.Tensor:
    """Axial 2-D RoPE on tokens x (B, H*W, C), C even: the first half of the channel pairs rotate by
    row index * freq, the second half by column index * freq, freq_k = base^(-k/K).

    There is no attention in PE-GADTRN, so this is RoPE as a *multiplicative absolute* position code:
    it replaces `x + pos` with `R(p) x` at the same three places. No parameters; norm-preserving.
    An odd number of pairs gives the extra pair to the row axis.
    """
    B, T, C = x.shape
    assert C % 2 == 0, f"rope needs an even channel count, got {C}"
    H, W = hw
    P = C // 2
    Py = (P + 1) // 2
    Px = P - Py
    fy = base ** (-torch.arange(Py, device=x.device, dtype=x.dtype) / max(Py, 1))
    fx = base ** (-torch.arange(Px, device=x.device, dtype=x.dtype) / max(Px, 1))
    r = torch.arange(H, device=x.device, dtype=x.dtype).repeat_interleave(W)
    c = torch.arange(W, device=x.device, dtype=x.dtype).repeat(H)
    ang = torch.cat([r[:, None] * fy[None], c[:, None] * fx[None]], 1)        # (T, P)
    cos, sin = ang.cos(), ang.sin()
    xp = x.reshape(B, T, P, 2)
    x0, x1 = xp[..., 0], xp[..., 1]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), -1).reshape(B, T, C)


class PEGADTRNVision(nn.Module):
    """The v43 PE-GADTRN image model (`PEGADTRNCIFAR` in the notebook), generalised.

    forward(x) -> logits, identical to the published model.
    forward_features(x) -> dict with per-stage token maps (B, N, C) + lattice sizes, the final
    normalised tokens and the pooled embedding. Downstream heads use this, not forward().
    """

    def __init__(self, cfg: Optional[PEGADTRNConfig] = None, **kw):
        super().__init__()
        cfg = cfg or make_config("s", **kw)
        self.cfg = cfg
        d1, d2, d3 = cfg.dims
        self.stem = nn.Sequential(
            nn.Conv2d(cfg.in_chans, d1, 3, padding=1, bias=False), nn.BatchNorm2d(d1), nn.SiLU(inplace=True),
            nn.Conv2d(d1, d1, 3, stride=2, padding=1, groups=d1, bias=False), nn.Conv2d(d1, d1, 1, bias=False),
            nn.BatchNorm2d(d1), nn.SiLU(inplace=True))
        g = cfg.pos_grid or cfg.img_size // 2
        self.pos_hw: List[HW] = [(g, g), (g // 2, g // 2), (g // 4, g // 4)]
        assert cfg.pos_mode in ("learned", "rope", "none"), cfg.pos_mode
        self.pos = nn.ParameterList([nn.Parameter(torch.zeros(1, h * w, d))
                                     for (h, w), d in zip(self.pos_hw, cfg.dims)]) if cfg.pos_mode == "learned" else None
        rates = torch.linspace(0, cfg.drop_path, sum(cfg.depths)).tolist()
        p = 0

        def stage(i):
            nonlocal p
            blocks = nn.ModuleList(PEGADTRNBlock(cfg.dims[i], cfg.ranks[i], cfg.drop, rates[p + j],
                                                 givens_rounds=cfg.givens_rounds)
                                   for j in range(cfg.depths[i]))
            p += cfg.depths[i]
            return blocks

        self.s1 = stage(0)
        self.m1 = PatchMerge(d1, d2)
        self.s2 = stage(1)
        self.m2 = PatchMerge(d2, d3)
        self.s3 = stage(2)
        self.norm = nn.LayerNorm(d3)
        self.head = nn.Linear(d3, cfg.num_classes)
        self.apply(self._init_weights)
        for p0 in (self.pos or []):
            nn.init.trunc_normal_(p0, std=0.02)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    @property
    def feature_dims(self) -> Tuple[int, int, int]:
        return tuple(self.cfg.dims)

    def _pe(self, y: torch.Tensor, i: int, hw: HW) -> torch.Tensor:
        if self.cfg.pos_mode == "learned":
            return y + _interp_pos(self.pos[i], self.pos_hw[i], hw)
        if self.cfg.pos_mode == "rope":
            return rope2d(y, hw, self.cfg.rope_base)
        return y

    def forward_features(self, x: torch.Tensor) -> Dict[str, object]:
        y = self.stem(x)
        B, C, H, W = y.shape
        hw = (H, W)
        y = self._pe(y.flatten(2).transpose(1, 2).contiguous(), 0, hw)
        for b in self.s1:
            y = b(y, hw)
        f1, hw1 = y, hw
        y, hw = self.m1(y, hw)
        y = self._pe(y, 1, hw)
        for b in self.s2:
            y = b(y, hw)
        f2, hw2 = y, hw
        y, hw = self.m2(y, hw)
        y = self._pe(y, 2, hw)
        for b in self.s3:
            y = b(y, hw)
        tokens = self.norm(y)
        return {"stage1": f1, "hw1": hw1, "stage2": f2, "hw2": hw2, "stage3": y, "hw3": hw,
                "tokens": tokens, "pooled": tokens.mean(1)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x)["pooled"])


def tokens_to_map(t: torch.Tensor, hw: HW) -> torch.Tensor:
    """(B, N, C) token lattice -> (B, C, H, W) feature map."""
    B, N, C = t.shape
    return t.transpose(1, 2).reshape(B, C, hw[0], hw[1])


def build_model(preset: str = "s", **overrides) -> PEGADTRNVision:
    return PEGADTRNVision(make_config(preset, **overrides))


def count_params(m: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)
