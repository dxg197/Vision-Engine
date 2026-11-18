"""Torch-free deployment: export a trained PE-GADTRN to a single .npz and run it with NumPy.

At inference every structured component collapses to plain linear algebra:
  * the Givens rotation is a constant R, FOLDED into the gate's projections (a(Rx) = (A R) x),
    so it costs exactly zero at runtime — no extra matmul, no extra parameters;
  * BatchNorm is folded into the preceding convolution;
  * grouped 1x1 convs become block-diagonal channel matmuls;
  * positional encodings are pre-interpolated to the deployment resolution at export time.

The deployed model is: one 3x3 conv, 3x3 depthwise stencils, matmuls, LayerNorm, GELU/SiLU.
No torch, ONNX, GPU, or runtime — NumPy only (erf implemented locally). `verify_parity`
must be run on every export; it compares against torch to float32 precision.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .model import PEGADTRNVision, _interp_pos
from .rotations import rotation_matrix

FORMAT = "pegadtrn-vision-npz/1"


def _fold_bn(w: torch.Tensor, bn) -> (np.ndarray, np.ndarray):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    wf = w * s.view(-1, *([1] * (w.ndim - 1)))
    b = bn.bias - bn.running_mean * s
    return wf.detach().cpu().numpy().astype(np.float32), b.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def export_npz(model: PEGADTRNVision, path: str, img_size: Optional[int] = None,
               class_names: Optional[Sequence[str]] = None, mean=None, std=None) -> Dict[str, object]:
    model = model.eval().cpu()
    cfg = model.cfg
    S = int(img_size or cfg.img_size)
    A: Dict[str, np.ndarray] = {}
    npy = lambda t: t.detach().cpu().numpy().astype(np.float32)
    st = model.stem
    A["stem.c1.w"], A["stem.c1.b"] = _fold_bn(st[0].weight, st[1])
    A["stem.dw.w"] = npy(st[3].weight[:, 0])                                 # (C,3,3), stride 2
    A["stem.pw.w"], A["stem.pw.b"] = _fold_bn(st[4].weight[:, :, 0, 0], st[5])
    g = S // 2
    lattices = [(g, g), (g // 2, g // 2), (g // 4, g // 4)]
    for i, (p, src, dst) in enumerate(zip(model.pos, model.pos_hw, lattices)):
        A[f"pos{i}"] = npy(_interp_pos(p, src, dst)[0])
    for si, stage in enumerate((model.s1, model.s2, model.s3)):
        for bi, blk in enumerate(stage):
            k = f"s{si}.{bi}."
            A[k + "n1.w"], A[k + "n1.b"] = npy(blk.n1.weight), npy(blk.n1.bias)
            A[k + "n2.w"], A[k + "n2.b"] = npy(blk.n2.weight), npy(blk.n2.bias)
            A[k + "dw.w"] = npy(blk.geo.dw.weight[:, 0])
            pw = blk.geo.pw                                                  # grouped 1x1, kept grouped
            wf, A[k + "pw.b"] = _fold_bn(pw.weight[:, :, 0, 0], blk.geo.bn)  # (C, C/g)
            A[k + "pw.w"] = wf.reshape(pw.groups, -1, wf.shape[1])           # (g, C/g out, C/g in)
            R = rotation_matrix(blk.mix.rot, blk.mix.a.in_features) if len(list(blk.mix.rot.parameters())) else \
                torch.eye(blk.mix.a.in_features)
            A[k + "a.w"] = npy(blk.mix.a.weight @ R)                         # rotation folded
            A[k + "b.w"] = npy(blk.mix.b.weight @ R)
            A[k + "out.w"] = npy(blk.mix.out.weight * blk.mix.scale.view(1, -1))   # scale folded
            A[k + "g1"], A[k + "g2"] = npy(blk.g1), npy(blk.g2)
    for mi, m in enumerate((model.m1, model.m2)):
        A[f"m{mi}.n.w"], A[f"m{mi}.n.b"] = npy(m.norm.weight), npy(m.norm.bias)
        A[f"m{mi}.w"] = npy(m.proj.weight)
    A["norm.w"], A["norm.b"] = npy(model.norm.weight), npy(model.norm.bias)
    A["head.w"], A["head.b"] = npy(model.head.weight), npy(model.head.bias)
    names = list(class_names) if class_names else [str(i) for i in range(cfg.num_classes)]
    meta = {"format": FORMAT, "config": cfg.to_dict(), "img_size": S, "class_names": names,
            "mean": list(mean) if mean is not None else None, "std": list(std) if std is not None else None,
            "depths": list(cfg.depths)}
    meta["schema_fingerprint"] = hashlib.sha256(json.dumps(names).encode()).hexdigest()[:16]
    np.savez_compressed(path, __meta__=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **A)
    size = Path(path).stat().st_size
    return {"path": str(path), "bytes": size, "n_arrays": len(A),
            "n_values": int(sum(a.size for a in A.values())), **meta}


# ------------------------------------------------------------------------- NumPy runtime ----
def _erf(x):
    # Abramowitz & Stegun 7.1.26, |err| < 1.5e-7
    s = np.sign(x); a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _ln(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def _dw3x3(x, w):
    """x (B,C,H,W), w (C,3,3); 'same' zero padding, stride 1, cross-correlation like torch."""
    B, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.zeros_like(x)
    for dy in range(3):
        for dx in range(3):
            out += xp[:, :, dy:dy + H, dx:dx + W] * w[None, :, dy, dx, None, None]
    return out


def _conv3x3(x, w, b):
    """Dense 3x3 conv, padding 1, stride 1. x (B,Ci,H,W), w (Co,Ci,3,3)."""
    B, Ci, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.stack([xp[:, :, dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)], 2)   # B,Ci,9,H,W
    return np.einsum("bckhw,ock->bohw", cols, w.reshape(w.shape[0], Ci, 9), optimize=True) + b[None, :, None, None]


class NumpyPEGADTRN:
    """Load an exported .npz and run inference with NumPy only."""

    def __init__(self, path: str, expected_fingerprint: Optional[str] = None):
        z = np.load(path)
        self.meta = json.loads(bytes(z["__meta__"]).decode())
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"unknown export format {self.meta.get('format')!r}")
        if expected_fingerprint and expected_fingerprint != self.meta["schema_fingerprint"]:
            # a label list decoded by position against different weights mislabels EVERYTHING
            raise ValueError("label schema fingerprint mismatch — refusing to run")
        self.A = {k: z[k] for k in z.files if k != "__meta__"}
        self.depths = self.meta["depths"]
        self.class_names = self.meta["class_names"]

    def _block(self, x, hw, k):
        A = self.A
        B, N, C = x.shape
        h = _ln(x, A[k + "n1.w"], A[k + "n1.b"])
        m = h.transpose(0, 2, 1).reshape(B, C, *hw)
        m = _dw3x3(m, A[k + "dw.w"])
        w = A[k + "pw.w"]                                                   # (g, o, cg)
        m = np.einsum("goc,bgchw->bgohw", w, m.reshape(B, w.shape[0], w.shape[2], *hw), optimize=True)
        m = m.reshape(B, C, *hw) + A[k + "pw.b"][None, :, None, None]
        m = _silu(m).reshape(B, C, N).transpose(0, 2, 1)
        x = x + A[k + "g1"] * m
        h = _ln(x, A[k + "n2.w"], A[k + "n2.b"])
        g = _gelu(h @ A[k + "a.w"].T) * (h @ A[k + "b.w"].T)
        return x + A[k + "g2"] * (g @ A[k + "out.w"].T)

    def _merge(self, x, hw, i):
        B, N, C = x.shape
        H, W = hw
        y = x.reshape(B, H, W, C)
        y = np.concatenate([y[:, 0::2, 0::2], y[:, 1::2, 0::2], y[:, 0::2, 1::2], y[:, 1::2, 1::2]], -1)
        y = _ln(y.reshape(B, -1, 4 * C), self.A[f"m{i}.n.w"], self.A[f"m{i}.n.b"])
        return y @ self.A[f"m{i}.w"].T, (H // 2, W // 2)

    def features(self, x: np.ndarray) -> np.ndarray:
        """x: normalised float32 (B,C,S,S) -> pooled embedding (B, d3)."""
        A = self.A
        x = x.astype(np.float32)
        y = _silu(_conv3x3(x, A["stem.c1.w"], A["stem.c1.b"]))
        y = _dw3x3(y, A["stem.dw.w"])[:, :, ::2, ::2]                       # stride 2
        y = _silu(np.einsum("oc,bchw->bohw", A["stem.pw.w"], y, optimize=True) + A["stem.pw.b"][None, :, None, None])
        B, C, H, W = y.shape
        x = y.reshape(B, C, H * W).transpose(0, 2, 1) + A["pos0"][None]
        hw = (H, W)
        for si in range(3):
            if si > 0:
                x, hw = self._merge(x, hw, si - 1)
                x = x + A[f"pos{si}"][None]
            for bi in range(self.depths[si]):
                x = self._block(x, hw, f"s{si}.{bi}.")
        return _ln(x, A["norm.w"], A["norm.b"]).mean(1)

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.features(x) @ self.A["head.w"].T + self.A["head.b"]

    def predict(self, x: np.ndarray) -> List[str]:
        return [self.class_names[i] for i in self.logits(x).argmax(1)]


@torch.no_grad()
def verify_parity(model: PEGADTRNVision, path: str, n: int = 4, seed: int = 0, tol: float = 1e-3) -> Dict[str, float]:
    rt = NumpyPEGADTRN(path)
    S = rt.meta["img_size"]
    x = torch.randn(n, model.cfg.in_chans, S, S, generator=torch.Generator().manual_seed(seed))
    ref = model.eval().cpu()(x).numpy()
    got = rt.logits(x.numpy())
    err = float(np.abs(ref - got).max())
    rel = float(np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-12))
    return {"max_abs_err": err, "rel_l2_err": rel, "argmax_agree": float((ref.argmax(1) == got.argmax(1)).mean()),
            "passed": bool(err < tol)}
