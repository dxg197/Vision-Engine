"""Industrial anomaly detection AND localisation on a PE-GADTRN (or baseline) backbone.

Two complementary paths, both backbone-agnostic (anything with `forward_features`):

1. PatchMemoryDetector — PatchCore-style. Normal-only "training" is feature extraction plus
   greedy k-center coreset selection: no gradient steps at all. Each test patch is scored by its
   distance to the nearest remembered normal patch; the map is upsampled and smoothed. Its
   quality is bounded by the backbone's features, so it measures how good PE-GADTRN features are.

2. DefectSegmenter — self-supervised. Trains a PE-GADTRN backbone + tiny multiscale head FROM
   SCRATCH on normal images only, using synthetic defects (cut-paste, scars, smooth-noise
   texture blobs) with exact masks. No ImageNet backbone, so the TOTAL system footprint is the
   PE-GADTRN plus a few thousand head parameters. This is the path that tests the commercial
   claim "small, trainable locally, from few examples".

Why both: a strong PatchCore uses a 68M-parameter WideResNet-50 pretrained on ImageNet. Comparing
PE-GADTRN against that on accuracy alone hides a ~300x footprint difference; comparing on
footprint alone hides the accuracy gap. The benchmark harness reports both axes together.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import tokens_to_map


def pick_device(pref: Optional[str] = None) -> torch.device:
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """x: (B, 1, H, W). Separable Gaussian, reflect padding."""
    if sigma <= 0:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2); k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def greedy_coreset(feats: torch.Tensor, n: int, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """Greedy k-center selection (PatchCore). Returns indices. Random projection for speed."""
    N, D = feats.shape
    if n >= N:
        return torch.arange(N, device=feats.device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    if D > proj_dim:
        P = torch.randn(D, proj_dim, generator=g).to(feats) / math.sqrt(proj_dim)
        z = feats @ P
    else:
        z = feats
    first = int(torch.randint(N, (1,), generator=g))
    sel = [first]
    mind = torch.cdist(z, z[first:first + 1]).squeeze(1)
    for _ in range(n - 1):
        i = int(torch.argmax(mind))
        sel.append(i)
        mind = torch.minimum(mind, torch.cdist(z, z[i:i + 1]).squeeze(1))
    return torch.tensor(sel, device=feats.device)


class PatchMemoryDetector:
    """PatchCore-style detector over multiscale backbone token maps.

    layers: which `forward_features` stages to concatenate; the first one sets the patch grid.
    """

    def __init__(self, backbone: nn.Module, layers: Sequence[str] = ("stage2", "stage3"),
                 coreset_ratio: float = 0.1, max_memory: int = 20000, neighbourhood: int = 3,
                 blur_sigma: float = 4.0, device: Optional[str] = None, batch_size: int = 16):
        self.device = pick_device(device)
        self.backbone = backbone.to(self.device).eval()
        self.layers = list(layers)
        self.coreset_ratio, self.max_memory = coreset_ratio, max_memory
        self.neighbourhood, self.blur_sigma, self.bs = neighbourhood, blur_sigma, batch_size
        self.memory: Optional[torch.Tensor] = None
        self.stats: Dict[str, float] = {}

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        f = self.backbone.forward_features(x.to(self.device))
        maps = []
        grid = None
        for name in self.layers:
            hw = f["hw" + name[-1]] if name.startswith("stage") else f["hw3"]
            m = tokens_to_map(f[name], hw)
            if self.neighbourhood > 1:
                m = F.avg_pool2d(m, self.neighbourhood, 1, self.neighbourhood // 2, count_include_pad=False)
            if grid is None:
                grid = tuple(m.shape[-2:])
            elif tuple(m.shape[-2:]) != grid:
                m = F.interpolate(m, size=grid, mode="bilinear", align_corners=False)
            maps.append(m)
        e = torch.cat(maps, 1)                                   # B, D, h, w
        return e.permute(0, 2, 3, 1).reshape(e.shape[0], -1, e.shape[1]), grid

    def fit(self, x: torch.Tensor, seed: int = 0) -> "PatchMemoryDetector":
        t0 = time.perf_counter()
        feats = torch.cat([self.embed(x[i:i + self.bs])[0].reshape(-1, self._dim(x)) for i in range(0, len(x), self.bs)])
        n = min(self.max_memory, max(1, int(len(feats) * self.coreset_ratio)))
        self.memory = feats[greedy_coreset(feats, n, seed=seed)].contiguous()
        self.stats = {"n_train_images": len(x), "n_patches": len(feats), "memory_size": len(self.memory),
                      "feature_dim": feats.shape[1], "fit_seconds": time.perf_counter() - t0,
                      "memory_bytes_fp32": self.memory.numel() * 4}
        return self

    def _dim(self, x):
        if not hasattr(self, "_D"):
            self._D = self.embed(x[:1])[0].shape[-1]
        return self._D

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (image_scores [B], anomaly_maps [B, H, W]) at input resolution."""
        assert self.memory is not None, "call fit() first"
        H, W = x.shape[-2:]
        scores, maps = [], []
        for i in range(0, len(x), self.bs):
            e, grid = self.embed(x[i:i + self.bs])
            B = e.shape[0]
            d = torch.cdist(e.reshape(-1, e.shape[-1]), self.memory).min(1).values.view(B, 1, *grid)
            m = gaussian_blur(F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False), self.blur_sigma)
            maps.append(m[:, 0].cpu()); scores.append(d.flatten(1).max(1).values.cpu())
        return torch.cat(scores).numpy(), torch.cat(maps).numpy()


# ----------------------------------------------------------------- synthetic defect synthesis ----
def _smooth_noise_mask(B, H, W, device, gen, scale_choices=(4, 8, 16), thresh=0.6):
    out = torch.zeros(B, 1, H, W, device=device)
    for b in range(B):
        s = scale_choices[int(torch.randint(len(scale_choices), (1,), generator=gen))]
        n = torch.rand(1, 1, max(2, H // s), max(2, W // s), generator=gen).to(device)
        n = F.interpolate(n, size=(H, W), mode="bicubic", align_corners=False)
        n = (n - n.min()) / (n.max() - n.min() + 1e-8)
        out[b] = (n > thresh).float()[0]
    return out


def synthesize_defects(x: torch.Tensor, p_defect: float = 0.5, seed: Optional[int] = None
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """x: normalised normal images (B,C,H,W). Returns (x_aug, mask (B,1,H,W) in {0,1}).

    Mix of three defect families, chosen per image:
      cut-paste  a jittered patch of the same image moved elsewhere (structural anomaly)
      scar       a thin line of random intensity (scratch, crack)
      blob       smooth-noise region filled with a foreign texture (stain, contamination)
    """
    gen = torch.Generator().manual_seed(seed if seed is not None else int(torch.randint(1 << 30, (1,))))
    B, C, H, W = x.shape
    dev = x.device
    xa = x.clone()
    mask = torch.zeros(B, 1, H, W, device=dev)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
    for b in range(B):
        if float(torch.rand(1, generator=gen)) > p_defect:
            continue
        kind = int(torch.randint(3, (1,), generator=gen))
        if kind == 0:                                                     # cut-paste
            ph = int(H * (0.08 + 0.17 * float(torch.rand(1, generator=gen))))
            pw = int(W * (0.08 + 0.17 * float(torch.rand(1, generator=gen))))
            sy, sx = int(torch.randint(0, H - ph + 1, (1,), generator=gen)), int(torch.randint(0, W - pw + 1, (1,), generator=gen))
            dy, dx = int(torch.randint(0, H - ph + 1, (1,), generator=gen)), int(torch.randint(0, W - pw + 1, (1,), generator=gen))
            patch = x[b, :, sy:sy + ph, sx:sx + pw]
            patch = patch * (0.7 + 0.6 * float(torch.rand(1, generator=gen))) + 0.3 * float(torch.randn(1, generator=gen))
            if float(torch.rand(1, generator=gen)) < 0.5:
                patch = patch.flip(-1)
            xa[b, :, dy:dy + ph, dx:dx + pw] = patch
            mask[b, 0, dy:dy + ph, dx:dx + pw] = 1
        elif kind == 1:                                                   # scar
            x0 = float(torch.rand(1, generator=gen)) * W; y0 = float(torch.rand(1, generator=gen)) * H
            ang = float(torch.rand(1, generator=gen)) * math.pi
            L = (0.15 + 0.35 * float(torch.rand(1, generator=gen))) * max(H, W)
            wdt = 0.6 + 1.6 * float(torch.rand(1, generator=gen)) * max(1, H / 64)
            dist = ((xx - x0) * math.sin(ang) - (yy - y0) * math.cos(ang)).abs()
            along = (xx - x0) * math.cos(ang) + (yy - y0) * math.sin(ang)
            m = ((dist < wdt) & (along.abs() < L / 2)).float()
            val = (torch.rand(C, 1, 1, generator=gen).to(dev) * 4 - 2)
            xa[b] = xa[b] * (1 - m) + val * m
            mask[b, 0] = torch.maximum(mask[b, 0], m)
        else:                                                             # textured blob
            m = _smooth_noise_mask(1, H, W, dev, gen)[0, 0]
            donor = x[int(torch.randint(B, (1,), generator=gen))].roll(
                (int(torch.randint(H, (1,), generator=gen)), int(torch.randint(W, (1,), generator=gen))), (1, 2))
            tex = donor.flip(-2) * (0.5 + float(torch.rand(1, generator=gen))) + 0.5 * float(torch.randn(1, generator=gen))
            beta = 0.3 + 0.7 * float(torch.rand(1, generator=gen))
            xa[b] = xa[b] * (1 - beta * m) + beta * tex * m
            mask[b, 0] = torch.maximum(mask[b, 0], m)
    return xa, mask


class DefectSegmenter(nn.Module):
    """PE-GADTRN backbone + a ~few-k-parameter multiscale head emitting a per-pixel defect logit."""

    def __init__(self, backbone: nn.Module, head_dim: int = 24):
        super().__init__()
        self.backbone = backbone
        d1, d2, d3 = backbone.feature_dims
        self.lat = nn.ModuleList([nn.Conv2d(d, head_dim, 1) for d in (d1, d2, d3)])
        self.fuse = nn.Sequential(nn.Conv2d(head_dim, head_dim, 3, padding=1, groups=head_dim),
                                  nn.BatchNorm2d(head_dim), nn.SiLU(), nn.Conv2d(head_dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone.forward_features(x)
        grid = f["hw1"]
        acc = 0
        for lat, s in zip(self.lat, ("1", "2", "3")):
            m = lat(tokens_to_map(f["stage" + s], f["hw" + s]))
            acc = acc + (m if tuple(m.shape[-2:]) == tuple(grid) else
                         F.interpolate(m, size=grid, mode="bilinear", align_corners=False))
        return F.interpolate(self.fuse(acc), size=x.shape[-2:], mode="bilinear", align_corners=False)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, bs: int = 16, blur_sigma: float = 2.0, topk_frac: float = 0.01):
        self.eval()
        dev = next(self.parameters()).device
        scores, maps = [], []
        for i in range(0, len(x), bs):
            m = torch.sigmoid(self(x[i:i + bs].to(dev)))
            m = gaussian_blur(m, blur_sigma)[:, 0]
            k = max(1, int(m[0].numel() * topk_frac))
            scores.append(m.flatten(1).topk(k, 1).values.mean(1).cpu()); maps.append(m.cpu())
        return torch.cat(scores).numpy(), torch.cat(maps).numpy()


def _dice_loss(logit, target, eps=1.0):
    p = torch.sigmoid(logit)
    num = 2 * (p * target).flatten(1).sum(1) + eps
    den = (p + target).flatten(1).sum(1) + eps
    return (1 - num / den).mean()


def _focal_bce(logit, target, gamma=2.0, alpha=0.75):
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    p = torch.sigmoid(logit)
    pt = p * target + (1 - p) * (1 - target)
    w = alpha * target + (1 - alpha) * (1 - target)
    return (w * (1 - pt) ** gamma * bce).mean()


def train_segmenter(seg: DefectSegmenter, normal_x: torch.Tensor, steps: int = 2000, batch_size: int = 16,
                    lr: float = 2e-3, weight_decay: float = 0.02, device: Optional[str] = None,
                    augment=None, log_every: int = 200, seed: int = 0) -> List[Dict[str, float]]:
    """Self-supervised training on NORMAL images only. normal_x: normalised float (N,C,H,W)."""
    dev = pick_device(device)
    torch.manual_seed(seed)
    seg.to(dev).train()
    opt = torch.optim.AdamW(seg.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    hist = []
    t0 = time.perf_counter()
    N = len(normal_x)
    for step in range(1, steps + 1):
        idx = torch.randint(N, (min(batch_size, max(N, 2)),))
        xb = normal_x[idx].to(dev)
        if augment is not None:
            xb = augment(xb)
        xa, m = synthesize_defects(xb, p_defect=0.6, seed=seed * 1_000_003 + step)
        logit = seg(xa)
        loss = _focal_bce(logit, m) * 10 + _dice_loss(logit, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(seg.parameters(), 1.0)
        opt.step(); sched.step()
        if step % log_every == 0 or step == steps:
            hist.append({"step": step, "loss": float(loss), "seconds": time.perf_counter() - t0})
            print(f"  seg step {step}/{steps} loss={float(loss):.4f} ({time.perf_counter() - t0:.0f}s)")
    return hist
