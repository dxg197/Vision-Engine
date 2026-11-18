"""Sparse Givens channel rotation — the "R" in PE-GADTRN.

This is the rotation used by the v43 PE-GADTRN vision model (DTRN_PRX_v43 §III.B, Table V;
historical code: `PE_GADTRN_CIFAR10_3Seed_Colab.ipynb`, class `SparseGivensRotation`).

Two implementations with IDENTICAL parameters and state_dict keys (`thetas.{r}`):

    FusedSparseGivens     production path. One custom autograd Function per round whose
                          backward exploits orthogonality exactly (grad_x = R^T grad_y,
                          closed-form angle gradient). Ported from dtrn-reference
                          `dtrn/rotations.py::_GivensRoundFn`.
    LegacySparseGivens    the notebook's index_select/clone implementation, kept verbatim as
                          the parity reference. tests/test_rotations.py asserts the two agree
                          in forward AND backward, so swapping one for the other is not a
                          silent architecture change.

Round r rotates disjoint pairs starting at offset r % 2: (0,1),(2,3),... then (1,2),(3,4),...
With a fixed offset the chain decomposes into independent 2x2 blocks; alternating is what
lets it mix channels.

At inference the rotation is a constant. `rotation_matrix()` materialises it so the NumPy
export can FOLD it into the following linear maps (A·R, B·R) — zero runtime cost.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _GivensRoundFn(torch.autograd.Function):
    """y = R x on disjoint pairs; grad_x = R^T g; dL/dtheta = -g0*y1 + g1*y0."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, theta: torch.Tensor, offset: int):
        n = theta.numel()
        ctx.offset, ctx.n = int(offset), n
        if n == 0:
            ctx.save_for_backward(theta.new_empty(0), theta)
            return x
        c = torch.cos(theta).to(x.dtype)
        s = torch.sin(theta).to(x.dtype)
        seg = x[..., offset:offset + 2 * n]
        pair = seg.reshape(*seg.shape[:-1], n, 2)
        x0, x1 = pair[..., 0], pair[..., 1]
        y_pair = torch.stack((c * x0 - s * x1, s * x0 + c * x1), dim=-1)
        y = x.clone()
        y[..., offset:offset + 2 * n] = y_pair.reshape(seg.shape)
        ctx.save_for_backward(y_pair, theta)
        return y

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        y_pair, theta = ctx.saved_tensors
        off, n = ctx.offset, ctx.n
        if n == 0:
            return g, torch.zeros_like(theta), None
        c = torch.cos(theta).to(g.dtype)
        s = torch.sin(theta).to(g.dtype)
        gseg = g[..., off:off + 2 * n]
        gp = gseg.reshape(*gseg.shape[:-1], n, 2)
        g0, g1 = gp[..., 0], gp[..., 1]
        gx = g.clone()
        gx[..., off:off + 2 * n] = torch.stack((c * g0 + s * g1, -s * g0 + c * g1), -1).reshape(gseg.shape)
        gth = -g0 * y_pair[..., 1] + g1 * y_pair[..., 0]
        if gth.ndim > 1:
            gth = gth.reshape(-1, n).sum(0)
        return gx, gth.to(theta.dtype), None


def _round_sizes(dim: int, rounds: int):
    # notebook: off = r % 2; n = max(0, (dim - 1 - off + 1) // 2)  ==  (dim - off) // 2
    return [(r % 2, max(0, (dim - (r % 2)) // 2)) for r in range(rounds)]


class FusedSparseGivens(nn.Module):
    """Sparse Givens rotation, fused-autograd path. Drop-in for the v43 SparseGivensRotation."""

    def __init__(self, dim: int, rounds: int = 2, init_scale: float = 1e-3):
        super().__init__()
        self.dim, self.rounds = int(dim), int(rounds)
        self.offsets = [off for off, _ in _round_sizes(self.dim, self.rounds)]
        self.thetas = nn.ParameterList(
            nn.Parameter(init_scale * torch.randn(n)) for _, n in _round_sizes(self.dim, self.rounds))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for off, th in zip(self.offsets, self.thetas):
            if th.numel():
                x = _GivensRoundFn.apply(x, th, off)
        return x


class LegacySparseGivens(nn.Module):
    """Verbatim v43 notebook implementation (parity reference; slow generic backward)."""

    def __init__(self, dim: int, rounds: int = 2, init_scale: float = 1e-3):
        super().__init__()
        self.rounds = rounds
        self.thetas = nn.ParameterList()
        for r in range(rounds):
            off = r % 2
            n = max(0, (dim - 1 - off + 1) // 2)
            self.thetas.append(nn.Parameter(init_scale * torch.randn(n)))
            i = torch.arange(off, off + 2 * n, 2, dtype=torch.long)
            self.register_buffer(f"i_{r}", i, persistent=False)
            self.register_buffer(f"j_{r}", i + 1, persistent=False)

    def forward(self, x):
        y = x
        for r, theta in enumerate(self.thetas):
            if theta.numel() == 0:
                continue
            i = getattr(self, f"i_{r}"); j = getattr(self, f"j_{r}")
            yi = y.index_select(-1, i); yj = y.index_select(-1, j)
            c = torch.cos(theta).view(*([1] * (y.ndim - 1)), -1)
            s = torch.sin(theta).view(*([1] * (y.ndim - 1)), -1)
            z = y.clone(); z[..., i] = c * yi - s * yj; z[..., j] = s * yi + c * yj; y = z
        return y


@torch.no_grad()
def rotation_matrix(module: nn.Module, dim: int) -> torch.Tensor:
    """Explicit R (dim x dim) such that module(x) == x @ R.T, by pushing the identity through."""
    p = next(module.parameters(), None)
    eye = torch.eye(dim, device=p.device if p is not None else "cpu",
                    dtype=p.dtype if p is not None else torch.float32)
    return module(eye).t().contiguous()


@torch.no_grad()
def orthogonality_error(module: nn.Module, dim: int) -> float:
    R = rotation_matrix(module, dim)
    return float(torch.linalg.norm(R.t() @ R - torch.eye(dim, dtype=R.dtype, device=R.device)))
