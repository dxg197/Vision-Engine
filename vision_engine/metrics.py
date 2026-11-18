"""Evaluation metrics for classification and anomaly detection/localisation. NumPy/SciPy only."""
from __future__ import annotations

from typing import Dict

import numpy as np


def auroc(scores, labels) -> float:
    """Rank-based ROC AUC (Mann-Whitney U) with tie handling. labels: 1 = positive (defect)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def f1_max(scores, labels) -> float:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    o = np.argsort(-s)
    tp = np.cumsum(y[o]); fp = np.cumsum(~y[o])
    prec = tp / np.maximum(tp + fp, 1); rec = tp / max(y.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(f1.max()) if len(f1) else float("nan")


def pixel_auroc(maps, masks, max_pixels: int = 2_000_000, seed: int = 0) -> float:
    m = np.asarray(maps, dtype=np.float32).ravel()
    g = np.asarray(masks).ravel() > 0
    if m.size > max_pixels:
        idx = np.random.default_rng(seed).choice(m.size, max_pixels, replace=False)
        m, g = m[idx], g[idx]
    return auroc(m, g)


def aupro(maps, masks, fpr_limit: float = 0.3, n_thresh: int = 200) -> float:
    """Area under the per-region-overlap curve up to FPR = fpr_limit, normalised to [0, 1].

    Standard MVTec localisation metric: every connected defect region counts equally,
    so a model cannot score well by only finding large defects.
    """
    from scipy import ndimage
    maps = np.asarray(maps, dtype=np.float32)
    masks = np.asarray(masks) > 0
    if not masks.any():
        return float("nan")
    lo, hi = float(maps.min()), float(maps.max())
    ths = np.linspace(hi, lo, n_thresh)
    regions = []
    for i in range(len(maps)):
        lab, n = ndimage.label(masks[i])
        for r in range(1, n + 1):
            regions.append((i, lab == r))
    neg = ~masks
    n_neg = neg.sum()
    fprs, pros = [], []
    for t in ths:
        pred = maps >= t
        fprs.append((pred & neg).sum() / max(n_neg, 1))
        pros.append(np.mean([(pred[i] & reg).sum() / reg.sum() for i, reg in regions]))
    fprs, pros = np.array(fprs), np.array(pros)
    keep = fprs <= fpr_limit
    if keep.sum() < 2:
        return 0.0
    f, p = fprs[keep], pros[keep]
    # extend to exactly fpr_limit by linear interpolation to the next point
    j = keep.sum()
    if j < len(fprs) and fprs[j] > f[-1]:
        p_end = p[-1] + (pros[j] - p[-1]) * (fpr_limit - f[-1]) / (fprs[j] - f[-1])
        f, p = np.append(f, fpr_limit), np.append(p, p_end)
    return float(np.trapezoid(p, f) / fpr_limit) if hasattr(np, "trapezoid") else float(np.trapz(p, f) / fpr_limit)


def anomaly_report(image_scores, image_labels, maps=None, masks=None) -> Dict[str, float]:
    out = {"image_auroc": auroc(image_scores, image_labels), "image_f1max": f1_max(image_scores, image_labels)}
    if maps is not None and masks is not None and np.asarray(masks).any():
        out["pixel_auroc"] = pixel_auroc(maps, masks)
        out["aupro_0.3"] = aupro(maps, masks)
    return out
