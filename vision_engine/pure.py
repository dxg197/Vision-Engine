"""Pure-DTRN vision: every learned matrix is a rotation.

Built after Ant Farm's v4 pure-rotation ant (`Project Ant Farm/antfarm/dtrn/kron_rotation.py::DissipativeRotationAnt`,
`antfarm/stage2/rot_ants.py`, docs/V4_ROTATION_PLAN.md Sec. 2, V4_ORIGINAL_DTRN_DESIGN.md Sec. 0 / 1.12):

    ant:   pad(h) -> K_down -> trace bottleneck -> K_up -> truncate          (residual)
    K   = Kronecker product of SO(d_i) factors (exp of a skew generator) + one round of Givens "mixer" angles
    trace bottleneck (manuscript v43 Sec. II.C read literally; Ant Farm's default since stage 1D-adopt):
           view z as [kept mode, dropped mode]; n_i = sqrt(sum_j Z_ij^2 + eps)  (classical partial-trace analog)
           refresh the dropped mode with a unit factor v / |v|;  a = s * vec(n (x) v_hat);  no gate
    "coord" + gate (the older PE-GADTRN form, an ablation arm): u = s * z[:r], a = sigmoid(g u + b) * u

Width changes use David's oldest (Jan 15 / Mar 28, pre-DTRN unitary network) operation: zero-pad, rotate, KEEP the first
r coordinates (`RotationLift`). The stem (pixels -> tokens), the 2x2 patch merges and the classifier head are all lifts.

Spatial mixing uses RoPE *relatively* (`RoPEMixer`): rotate each token by R(omega . p), take the parameter-free 3x3 sum,
rotate back by R(omega . p)^-1. Because 2-D rotations in one plane commute, neighbour p + delta arrives multiplied by
R(omega . delta): each channel pair, read as a complex number, is filtered by the plane wave exp(i omega . delta) over the 3x3
window, i.e. an oriented spatial-frequency filter whose only parameters are the learned frequencies omega (angles).

The parameter rule (asserted by `PureDTRNVision.parameter_audit`): every learned tensor is either
    angle     skew-generator entries, Givens angles, RoPE frequencies        -> parameterise rotations
    diagonal  per-coordinate scales s (and the gate g, b in the coord ablation)
    refresh   the unit refresh factor v (used only as v / |v|)
There is no free matrix, no convolution weight, no bias vector added to a token, and no affine normalisation:
the norms are parameter-free RMS norms.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotations import FusedSparseGivens

HW = Tuple[int, int]
TRACE_EPS = 1e-8


def factorise(n: int, k: int = 2) -> Tuple[int, ...]:
    """Ant Farm's `factorise`: the smallest d with d^k >= n -> (d,) * k."""
    d = max(2, math.ceil(n ** (1.0 / k) - 1e-9))
    while d ** k < n:
        d += 1
    return (d,) * k


NS_ITERS = 8          # Ant Farm rot_ants.NS_ITERS
SO_SKIP_TOL = 5e-7    # Ant Farm rot_ants.SO_SKIP_TOL


@torch.no_grad()
def ns_retract_(tensors, iters: int = NS_ITERS, skip_tol: float = SO_SKIP_TOL):
    """Ant Farm `ns_retract_`: in place, batched per size d, float64 cubic Newton-Schulz polar X <- 1.5X - 0.5 X X^T X;
    matrices already within skip_tol of orthogonal are left bit-untouched. No determinant correction is needed for one
    optimizer step's drift (||dR||_2 < 1 keeps det > 0 on the segment)."""
    by_d: Dict[int, list] = {}
    for t in tensors:
        by_d.setdefault(int(t.shape[-1]), []).append(t)
    for d, ts in by_d.items():
        X = torch.stack([t.detach() for t in ts]).double()
        eye = torch.eye(d, dtype=X.dtype, device=X.device)
        dev = (X @ X.mT - eye).abs().amax(dim=(-2, -1))
        Y = X
        for _ in range(iters):
            Y = torch.baddbmm(Y, Y @ Y.mT, Y, beta=1.5, alpha=-0.5)
        Y = torch.where((dev > skip_tol)[:, None, None], Y, X)
        for t, y in zip(ts, Y):
            t.copy_(y.to(t.dtype))


class SOFactor(nn.Module):
    """An SO(d) factor (Ant Farm `SOFactor`).

    rot_param "theta": R = exp(A - A^T), A's strictly-upper entries are the d(d-1)/2 parameters.
    rot_param "R" (Ant Farm stage 3.2d/4f): R itself is the parameter, initialised as exp(skew(theta_init)) from the same draw
    and put back on SO(d) by `ns_retract_` after every optimizer step. No matrix_exp in forward or backward (2.3x faster on
    Ant Farm's block rig, where matrix_exp ran every forward, as it does here).
    """

    def __init__(self, d: int, init_scale: float = 0.05, rot_param: str = "theta"):
        super().__init__()
        assert rot_param in ("theta", "R"), rot_param
        self.d, self.rot_param = d, rot_param
        self.register_buffer("iu", torch.triu_indices(d, d, offset=1), persistent=False)
        theta = torch.randn(self.iu.shape[1]) * init_scale
        if rot_param == "theta":
            self.theta = nn.Parameter(theta)
        else:
            self.R = nn.Parameter(self._exp(theta).detach().clone())

    def _exp(self, theta):
        A = theta.new_zeros(self.d, self.d).index_put((self.iu[0], self.iu[1]), theta)
        return torch.linalg.matrix_exp(A - A.T)

    def matrix(self) -> torch.Tensor:
        return self.R if self.rot_param == "R" else self._exp(self.theta)


class KroneckerRotation(nn.Module):
    """x [..., N] -> (R_1 (x) ... (x) R_k) x, then one Givens round on adjacent flat pairs (the mixer). Orthogonal."""

    def __init__(self, dims: Tuple[int, ...], mixers: bool = True, init_scale: float = 0.05, rot_param: str = "theta"):
        super().__init__()
        self.dims = tuple(int(d) for d in dims)
        self.N = int(math.prod(self.dims))
        self.factors = nn.ModuleList(SOFactor(d, init_scale, rot_param) for d in self.dims)
        self.mixer = FusedSparseGivens(self.N, rounds=1, init_scale=init_scale) if mixers and len(self.dims) > 1 else None

    def weight(self) -> torch.Tensor:
        """The whole map as one N x N orthogonal matrix W = G (R_1 (x) ... (x) R_k), built per forward (differentiable).

        Applying W as ONE GEMM is faster on CPU than mode-wise products (which need movedim copies) plus a separate Givens
        pass: at N <= 1024 building W costs O(N^2) once per forward, while the token GEMM dominates either way. Same idea
        as Ant Farm's pool `RotProj`, which materialises kron(expm A, expm B) and uses F.linear.
        """
        K = self.factors[0].matrix()
        for f in self.factors[1:]:
            K = torch.kron(K, f.matrix())
        if self.mixer is not None:                  # G K: the Givens round acts on K's columns
            K = self.mixer(K.T).T
        return K

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight())

    @torch.no_grad()
    def matrix(self) -> torch.Tensor:
        """Explicit N x N map (tests / export): module(x) == x @ M.T."""
        p = next(self.factors[0].parameters())
        return self(torch.eye(self.N, device=p.device, dtype=p.dtype)).T.contiguous()


class RotationLift(nn.Module):
    """Width change by rotation: zero-pad n_in -> N, rotate, keep the first n_out coordinates (no free matrix)."""

    def __init__(self, n_in: int, n_out: int, init_scale: float = 0.05, rot_param: str = "theta"):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out
        self.rot = KroneckerRotation(factorise(max(n_in, n_out)), init_scale=init_scale, rot_param=rot_param)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.rot.N - self.n_in
        return self.rot(F.pad(x, (0, pad)) if pad else x)[..., : self.n_out]


class RMSNorm0(nn.Module):
    """Parameter-free RMS norm."""

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class RotationAnt(nn.Module):
    """Ant Farm's DissipativeRotationAnt for one token stream. h [..., C] -> e [..., C]."""

    def __init__(self, dim: int, dissipation: str = "trace", f: float = 0.25, s_init: float = 1.0,
                 init_scale: float = 0.05, rot_param: str = "theta"):
        super().__init__()
        assert dissipation in ("trace", "coord"), dissipation
        self.dim, self.dissipation = dim, dissipation
        self.dims = factorise(dim)
        self.N = int(math.prod(self.dims))
        self.down = KroneckerRotation(self.dims, init_scale=init_scale, rot_param=rot_param)
        self.up = KroneckerRotation(self.dims, init_scale=init_scale, rot_param=rot_param)
        if dissipation == "trace":                  # k = 2: drop the last whole mode (f = 0.5)
            self.n_kept, self.n_fresh = self.dims[0], self.dims[1]
            self.r = self.N
            self.v = nn.Parameter(torch.ones(self.n_fresh))
        else:
            self.r = max(1, int(round((1.0 - f) * self.N)))
            self.g = nn.Parameter(torch.ones(self.r))
            self.b = nn.Parameter(torch.zeros(self.r))
        self.s = nn.Parameter(torch.full((self.r,), float(s_init)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        pad = self.N - self.dim
        z = self.down(F.pad(h, (0, pad)) if pad else h)
        if self.dissipation == "trace":
            lead = z.shape[:-1]
            Z = z.reshape(*lead, self.n_kept, self.n_fresh)
            nrm = torch.sqrt((Z * Z).sum(-1) + TRACE_EPS)
            vh = self.v / self.v.norm().clamp_min(1e-8)
            a = self.s * (nrm.unsqueeze(-1) * vh).reshape(*lead, self.N)
        else:
            u = self.s * z[..., : self.r]
            a = F.pad(torch.sigmoid(self.g * u + self.b) * u, (0, self.N - self.r))
        return self.up(a)[..., : self.dim]


class RoPEMixer(nn.Module):
    """Relative RoPE spatial mixing on a token lattice x (B, H*W, C), C even.

    y_p = (1/9) sum_{delta in 3x3} R(omega . delta) x_{p+delta}, computed as R(p)^-1 avgpool(R(p) x) (zero padding).
    omega (C/2 x 2) are learned frequencies, initialised at radii pi * 16^(-k/K) and golden-angle orientations.
    """

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, dim
        P = dim // 2
        k = torch.arange(P, dtype=torch.float32)
        rad = math.pi * 16.0 ** (-k / max(P - 1, 1))
        phi = k * math.pi * (3.0 - math.sqrt(5.0))
        self.omega = nn.Parameter(torch.stack((rad * phi.cos(), rad * phi.sin()), -1))   # (P, 2) [row, col]

    def forward(self, x: torch.Tensor, hw: HW) -> torch.Tensor:
        # channel pairs as complex numbers: one complex multiply per rotation, 3x3 sum by avg_pool2d on a channels-last view
        B, T, C = x.shape
        H, W = hw
        P = C // 2
        r = torch.arange(H, device=x.device, dtype=x.dtype)
        c = torch.arange(W, device=x.device, dtype=x.dtype)
        ang = r[:, None, None] * self.omega[:, 0] + c[None, :, None] * self.omega[:, 1]     # (H, W, P)
        ph = torch.polar(torch.ones_like(ang), ang)
        z = torch.view_as_complex(x.reshape(B, H, W, P, 2).contiguous()) * ph
        zr = torch.view_as_real(z).reshape(B, H, W, C).permute(0, 3, 1, 2)          # NCHW view, channels-last strides
        acc = F.avg_pool2d(zr, 3, stride=1, padding=1, count_include_pad=True).permute(0, 2, 3, 1)
        out = torch.view_as_complex(acc.reshape(B, H, W, P, 2).contiguous()) * ph.conj()
        return torch.view_as_real(out).reshape(B, T, C)


class RotAttention(nn.Module):
    """Global attention with no free matrix (Ant Farm interleave, rotation-only projections).

    Ant Farm stage 6c found rotation q/k/v projections no better than a FROZEN random rotation, so none is learned for q/v:
        q_p = R(omega . p) n_p,   k_p = R(omega . p) K n_p,   v_p = n_p        (n = the block's normalised input)
    q . k then depends on the relative offset only (RoPE). K is one Kronecker rotation (asymmetry between query and key);
    the per-head temperature tau is a diagonal. Output: K_out (a rotation) of the attended values. Heads split channels.
    """

    def __init__(self, dim: int, heads: int = 4, rot_param: str = "theta"):
        super().__init__()
        assert dim % (2 * heads) == 0, (dim, heads)
        self.dim, self.heads = dim, heads
        self.pos = RoPEMixer(dim)                                   # reuse its learned frequencies omega
        self.k_rot = KroneckerRotation(factorise(dim), rot_param=rot_param)
        self.out = KroneckerRotation(factorise(dim), rot_param=rot_param)
        self.tau = nn.Parameter(torch.ones(heads))
        self.N = self.out.N

    def _rope(self, x, hw):
        B, T, C = x.shape
        H, W = hw
        r = torch.arange(H, device=x.device, dtype=x.dtype)
        c = torch.arange(W, device=x.device, dtype=x.dtype)
        ang = (r[:, None, None] * self.pos.omega[:, 0] + c[None, :, None] * self.pos.omega[:, 1]).reshape(T, C // 2)
        z = torch.view_as_complex(x.reshape(B, T, C // 2, 2).contiguous()) * torch.polar(torch.ones_like(ang), ang)
        return torch.view_as_real(z).reshape(B, T, C)

    def _pad(self, x, rot):
        p = rot.N - self.dim
        return rot(F.pad(x, (0, p)) if p else x)[..., : self.dim]

    def forward(self, n: torch.Tensor, hw: HW) -> torch.Tensor:
        B, T, C = n.shape
        h, dh = self.heads, C // self.heads
        q = self._rope(n, hw).reshape(B, T, h, dh).transpose(1, 2)
        k = self._rope(self._pad(n, self.k_rot), hw).reshape(B, T, h, dh).transpose(1, 2)
        v = n.reshape(B, T, h, dh).transpose(1, 2)
        att = torch.softmax(self.tau[None, :, None, None] * (q @ k.transpose(-1, -2)) / math.sqrt(dh), -1)
        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self._pad(y, self.out)


class DenseAttention(nn.Module):
    """Ant Farm's attention (colony_v2.Attention): dense q/k/v and output projections, RoPE on q and k only.

    The ONE permitted exception to the rotation-only rule (user, 2026-11-08: dense q/k/v allowed if it helps; Ant Farm stage 6c
    measured rotation projections no better than a frozen random rotation). Projections go to a small attention width d_attn
    (full width at stage 3 would be 4 * 256^2 per block, 60x the rest of the model). The output projection is ZERO-initialised,
    so the block starts as an exact no-op (Ant Farm convention). 2-D RoPE uses learned frequencies, as in the RoPE mixer.
    """

    def __init__(self, dim: int, heads: int = 2, d_attn: int = 32):
        super().__init__()
        assert d_attn % (2 * heads) == 0
        self.heads, self.d_attn = heads, d_attn
        self.qkv = nn.Linear(dim, 3 * d_attn, bias=False)
        self.proj = nn.Linear(d_attn, dim, bias=False)
        nn.init.trunc_normal_(self.qkv.weight, std=dim ** -0.5)
        nn.init.zeros_(self.proj.weight)
        self.pos = RoPEMixer(d_attn)

    def _rope(self, x, hw):
        B, T, C = x.shape
        H, W = hw
        r = torch.arange(H, device=x.device, dtype=x.dtype)
        c = torch.arange(W, device=x.device, dtype=x.dtype)
        ang = (r[:, None, None] * self.pos.omega[:, 0] + c[None, :, None] * self.pos.omega[:, 1]).reshape(T, C // 2)
        z = torch.view_as_complex(x.reshape(B, T, C // 2, 2).contiguous()) * torch.polar(torch.ones_like(ang), ang)
        return torch.view_as_real(z).reshape(B, T, C)

    def forward(self, n: torch.Tensor, hw: HW) -> torch.Tensor:
        B, T, _ = n.shape
        h, dh = self.heads, self.d_attn // self.heads
        q, k, v = self.qkv(n).split(self.d_attn, -1)
        q, k = self._rope(q, hw), self._rope(k, hw)
        sh = lambda t: t.reshape(B, T, h, dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(sh(q), sh(k), sh(v))
        return self.proj(y.transpose(1, 2).reshape(B, T, self.d_attn))


class PureDTRNBlock(nn.Module):
    def __init__(self, dim: int, dissipation: str = "trace", s_init: float = 0.1, rot_param: str = "theta",
                 attention: bool = False, heads: int = 4, attn_dense: bool = False, d_attn: int = 32):
        super().__init__()
        self.n1, self.n2 = RMSNorm0(), RMSNorm0()
        if attention and attn_dense:
            self.mix = DenseAttention(dim, 2, d_attn)
        elif attention:
            self.mix = RotAttention(dim, heads, rot_param)
        else:
            self.mix = RoPEMixer(dim)
        self.s_mix = nn.Parameter(torch.full((dim,), float(s_init)))      # diagonal
        self.ant = RotationAnt(dim, dissipation=dissipation, s_init=s_init, rot_param=rot_param)

    def forward(self, x: torch.Tensor, hw: HW) -> torch.Tensor:
        x = x + self.s_mix * self.mix(self.n1(x), hw)
        return x + self.ant(self.n2(x))


class PureMerge(nn.Module):
    """2x2 space-to-depth (4C) -> RotationLift -> C'."""

    def __init__(self, in_dim: int, out_dim: int, rot_param: str = "theta"):
        super().__init__()
        self.lift = RotationLift(4 * in_dim, out_dim, rot_param=rot_param)

    def forward(self, x: torch.Tensor, hw: HW):
        B, T, C = x.shape
        H, W = hw
        if H % 2 or W % 2:
            raise ValueError(f"PureMerge needs an even lattice, got {hw}")
        y = x.reshape(B, H // 2, 2, W // 2, 2, C).permute(0, 1, 3, 2, 4, 5).reshape(B, (H // 2) * (W // 2), 4 * C)
        return self.lift(y), (H // 2, W // 2)


@dataclass
class PureDTRNConfig:
    dims: Tuple[int, int, int] = (64, 128, 256)
    depths: Tuple[int, int, int] = (2, 2, 4)
    num_classes: int = 10
    in_chans: int = 3
    patch: int = 2
    dissipation: str = "trace"
    s_init: float = 0.1
    rot_param: str = "theta"        # "R": rotation matrices as parameters + Newton-Schulz retraction (Ant Farm 3.2d)
    attn_every: int = 0             # 2: every 2nd block of stages 2 and 3 uses RotAttention instead of the RoPE mixer
    heads: int = 4
    attn_dense: bool = False        # Ant Farm dense q/k/v (+ zero-init out) instead of rotation-only attention
    d_attn: int = 32

    def to_dict(self):
        return asdict(self)


PURE_PRESETS: Dict[str, PureDTRNConfig] = {
    "s": PureDTRNConfig((64, 128, 256), (2, 2, 4)),
    "l": PureDTRNConfig((128, 256, 512), (2, 3, 6)),
}


class PureDTRNVision(nn.Module):
    """Same interface as PEGADTRNVision: forward(x) -> logits; forward_features(x) -> multiscale token maps."""

    def __init__(self, cfg: Optional[PureDTRNConfig] = None, **kw):
        super().__init__()
        cfg = cfg or PureDTRNConfig(**kw)
        self.cfg = cfg
        d1, d2, d3 = cfg.dims
        rp = cfg.rot_param
        self.stem = RotationLift(cfg.in_chans * cfg.patch ** 2, d1, rot_param=rp)
        ae = cfg.attn_every
        mk = lambda d, n, att: nn.ModuleList(
            PureDTRNBlock(d, cfg.dissipation, cfg.s_init, rp, attention=bool(att and ae and j % ae == ae - 1), heads=cfg.heads,
                          attn_dense=cfg.attn_dense, d_attn=cfg.d_attn)
            for j in range(n))
        self.s1, self.m1 = mk(d1, cfg.depths[0], False), PureMerge(d1, d2, rp)
        self.s2, self.m2 = mk(d2, cfg.depths[1], True), PureMerge(d2, d3, rp)
        self.s3 = mk(d3, cfg.depths[2], True)
        self.norm = RMSNorm0()
        self.head = RotationLift(d3, cfg.num_classes, rot_param=rp)
        self.logit_scale = nn.Parameter(torch.full((cfg.num_classes,), 4.0))   # diagonal readout scale

    @property
    def feature_dims(self) -> Tuple[int, int, int]:
        return tuple(self.cfg.dims)

    def forward_features(self, x: torch.Tensor) -> Dict[str, object]:
        B, Cin, H, W = x.shape
        p = self.cfg.patch
        y = F.pixel_unshuffle(x, p)                                 # (B, Cin p^2, H/p, W/p)
        hw = (H // p, W // p)
        y = self.stem(y.flatten(2).transpose(1, 2))
        for b in self.s1:
            y = b(y, hw)
        f1, hw1 = y, hw
        y, hw = self.m1(y, hw)
        for b in self.s2:
            y = b(y, hw)
        f2, hw2 = y, hw
        y, hw = self.m2(y, hw)
        for b in self.s3:
            y = b(y, hw)
        tokens = self.norm(y)
        return {"stage1": f1, "hw1": hw1, "stage2": f2, "hw2": hw2, "stage3": y, "hw3": hw,
                "tokens": tokens, "pooled": tokens.mean(1)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logit_scale * self.head(self.forward_features(x)["pooled"])

    def rotation_matrices(self) -> List[torch.Tensor]:
        return [m.R for m in self.modules() if isinstance(m, SOFactor) and m.rot_param == "R"]

    def retract_(self) -> None:
        """Call after every optimizer step when rot_param == "R" (no-op otherwise)."""
        mats = self.rotation_matrices()
        if mats:
            ns_retract_(mats)

    def parameter_audit(self) -> Dict[str, int]:
        """Classify every parameter; raise if any is not an angle, rotation, diagonal or refresh vector -- except the
        explicitly enabled dense attention projections (attn_dense), which are counted separately."""
        out = {"angle": 0, "rotation_matrix": 0, "diagonal": 0, "refresh": 0, "dense_attention": 0}
        dense_ok = {id(m) for d in self.modules() if isinstance(d, DenseAttention) for m in (d.qkv, d.proj)}
        dense_params = {id(p) for d in self.modules() if isinstance(d, DenseAttention) for p in (d.qkv.weight, d.proj.weight)}
        for name, p in self.named_parameters():
            leaf = name.split(".")[-1]
            if id(p) in dense_params:
                out["dense_attention"] += p.numel()
            elif leaf == "R" and p.ndim == 2:
                I = torch.eye(p.shape[0], dtype=p.dtype, device=p.device)
                assert (p.detach() @ p.detach().T - I).abs().max() < 1e-3, f"{name} left SO(d)"
                out["rotation_matrix"] += p.numel()
            elif leaf in ("theta", "omega") or ".thetas." in name:
                out["angle"] += p.numel()
            elif leaf in ("s", "s_mix", "g", "b", "logit_scale", "tau") and p.ndim == 1:
                out["diagonal"] += p.numel()
            elif leaf == "v" and p.ndim == 1:
                out["refresh"] += p.numel()
            else:
                raise AssertionError(f"non-rotation parameter {name} {tuple(p.shape)}")
        for m in self.modules():
            if id(m) in dense_ok:
                continue
            assert not isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.BatchNorm2d, nn.LayerNorm)), type(m)
        return out


def build_pure(preset: str = "s", **overrides) -> PureDTRNVision:
    base = PURE_PRESETS[preset].to_dict()
    base.update({k: v for k, v in overrides.items() if v is not None})
    for k in ("dims", "depths"):
        base[k] = tuple(base[k])
    return PureDTRNVision(PureDTRNConfig(**base))
