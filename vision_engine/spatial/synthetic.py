"""Seeded synthetic shapes for planted tests and the benchmark. Not measurements of anything."""
from __future__ import annotations

import numpy as np


def _dirs(n, rng):
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def blob(n: int, radius: float = 0.05, seed: int = 0, bumps: int = 12, amp: float = 0.35) -> np.ndarray:
    """Surface of a lumpy, asymmetric closed shape (radius in meters): r(u) = R (1 + amp * f(u))."""
    shape_rng = np.random.default_rng(1234)                # the SHAPE is fixed; seed moves the samples
    w = _dirs(bumps, shape_rng) * shape_rng.uniform(2.0, 4.5, size=(bumps, 1))
    ph = shape_rng.uniform(0, 2 * np.pi, size=bumps)
    a = shape_rng.uniform(0.5, 1.0, size=bumps)
    u = _dirs(n, np.random.default_rng(seed))
    f = (a * np.cos(u @ w.T + ph)).sum(axis=1) / a.sum()
    return u * (radius * (1.0 + amp * f))[:, None]


def box_surface(n: int, dims=(0.2, 0.1, 0.05), seed: int = 0) -> np.ndarray:
    """Uniform samples on the surface of an axis-aligned box centred at 0 (symmetric part)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(dims, dtype=np.float64)
    areas = np.array([d[1] * d[2], d[1] * d[2], d[0] * d[2], d[0] * d[2], d[0] * d[1], d[0] * d[1]])
    face = rng.choice(6, size=n, p=areas / areas.sum())
    p = (rng.uniform(size=(n, 3)) - 0.5) * d
    ax = face // 2
    p[np.arange(n), ax] = np.where(face % 2 == 0, -0.5, 0.5) * d[ax]
    return p


def plane(n: int, size: float = 0.1, seed: int = 0, thickness: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.zeros((n, 3))
    p[:, :2] = (rng.uniform(size=(n, 2)) - 0.5) * size
    p[:, 2] = rng.normal(scale=thickness, size=n) if thickness else 0.0
    return p


def line(n: int, length: float = 0.1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = rng.uniform(-0.5, 0.5, size=n) * length
    return np.stack([t, 0.3 * t, -0.2 * t], axis=1)


def crop(pts: np.ndarray, direction, keep_fraction: float) -> np.ndarray:
    """Keep the share of points furthest along ``direction`` (a partial scan)."""
    d = np.asarray(direction, dtype=np.float64)
    s = pts @ (d / np.linalg.norm(d))
    return pts[s >= np.quantile(s, 1.0 - keep_fraction)]
