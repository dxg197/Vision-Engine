"""Inspection Station: per-SKU visual anomaly screening set up from a few good parts, on the line, offline.

Workflow (what the operator sees):
  enroll    show the station ~20 good parts of a new SKU; a per-SKU model is built in seconds (no gradient steps)
            and a pass/fail threshold is calibrated from those good parts alone (cross-fold, see `_calibrate`).
  inspect   every part gets an outcome, a normalised score (1.0 = threshold) and a heatmap of where it looks wrong:
              pass     score <= (1 - review_band) x threshold
              review   just under the threshold: a borderline part a person should look at
              suspect  over the threshold
              abstain  the station cannot judge: the image is unlike the enrolled product (wrong SKU, wrong view) or
                       has almost no contrast (blocked or dark camera). Never silently reported as pass or fail.
            Results are decision support. Every one is logged as a signed, hash-chained `gg-inspection-result/1` record
            (evidence.py) with review_status "unreviewed" until an operator reviews it.
  mark_ok   a false alarm is fixed by one tap: its novel patches join the SKU's memory, so similar parts pass next time.
  mark_defect  a confirmed defect is logged; if it had passed (a miss), the threshold is lowered below its score.
  changeover   switch the active SKU; every SKU is a small file, so one device holds hundreds.
  bundle    export/import SKU models with a manifest and SHA-256 per file, for updates over slow plant links.

Design: one frozen, shared feature backbone per station (an `Embedder`, identified by a fingerprint of its weights and
settings), plus one tiny per-SKU memory bank. The bank is a greedy k-center coreset of normal patch features
(PatchCore), optionally randomly projected to `proj_dim` dimensions, and stored as uint8 with a per-dimension affine
scale. A SKU file is refused if its backbone fingerprint does not match the station's.

The backbone is swappable (`vision_engine.cli._backbone` names, or `resnet18_in` / `wrn50_in` for ImageNet-pretrained
ResNets): the product's value is the workflow, not one architecture.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import evidence
from .anomaly import gaussian_blur
from .data import IMAGENET_MEAN, IMAGENET_STD, normalize, read_image
from .model import tokens_to_map

FORMAT = "ve-station-sku/1"
MAX_SKU_BYTES = 64 * 2 ** 20                  # a SKU file is ~120 KB; anything near this is not one
MAX_BUNDLE_BYTES = 2 * 2 ** 30
SKU_FILE_RE = __import__("re").compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}\.sku$")
LOW_CONTRAST_STD = 4.0                        # pixel std (0..255) below which the camera is likely blocked or dark
# Most of the image is unlike the product. Tuned on VisA (12 categories, 20 good parts, ResNet-18): no good part or defect
# exceeded 0.747; 65% of another product's parts exceed 0.8 (vs 17% at 1.0). scripts/outcome_check.py reproduces this.
UNFAMILIAR_MEDIAN_RATIO = 0.8
ImageLike = Union[str, Path, torch.Tensor, np.ndarray]


# --------------------------------------------------------------------------------------------- backbone ----
def build_backbone(name: str, ckpt: Optional[str] = None) -> nn.Module:
    if name in ("resnet18_in", "wrn50_in"):
        from .pretrained import build_pretrained
        return build_pretrained({"resnet18_in": "resnet18", "wrn50_in": "wide_resnet50_2"}[name])
    from .cli import _backbone
    return _backbone(name, 256, ckpt=ckpt).eval()   # handles positional-grid resizing and drops the classifier head


class Embedder:
    """Frozen backbone -> per-patch features (B, h*w, D). Shared by every SKU on a station."""

    def __init__(self, backbone: str = "resnet18_in", size: int = 256, layers: Sequence[str] = ("stage2", "stage3"),
                 proj_dim: Optional[int] = 128, neighbourhood: int = 3, ckpt: Optional[str] = None,
                 model: Optional[nn.Module] = None, batch_size: int = 8):
        self.spec = {"backbone": backbone, "size": size, "layers": list(layers), "proj_dim": proj_dim,
                     "neighbourhood": neighbourhood}
        self.model = (model if model is not None else build_backbone(backbone, ckpt)).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.size, self.layers, self.nb, self.bs = size, list(layers), neighbourhood, batch_size
        h = hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode())
        for k, v in sorted(self.model.state_dict().items()):
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        self.fingerprint = h.hexdigest()[:16]
        self._P = None
        self.dim = self._raw_dim()
        if proj_dim and proj_dim < self.dim:   # fixed, seeded Gaussian projection: stored as a seed, never as a matrix
            g = torch.Generator().manual_seed(int(self.fingerprint, 16) % (2 ** 31))
            self._P = torch.randn(self.dim, proj_dim, generator=g) / math.sqrt(proj_dim)
            self.dim = proj_dim

    def _raw_dim(self) -> int:
        with torch.no_grad():
            return self._embed_raw(torch.zeros(1, 3, self.size, self.size, dtype=torch.uint8))[0].shape[-1]

    @torch.no_grad()
    def _embed_raw(self, x_uint8: torch.Tensor):
        f = self.model.forward_features(normalize(x_uint8, IMAGENET_MEAN, IMAGENET_STD))
        maps, grid = [], None
        for name in self.layers:
            m = tokens_to_map(f[name], f["hw" + name[-1]])
            if self.nb > 1:
                m = F.avg_pool2d(m, self.nb, 1, self.nb // 2, count_include_pad=False)
            if grid is None:
                grid = tuple(m.shape[-2:])
            elif tuple(m.shape[-2:]) != grid:
                m = F.interpolate(m, size=grid, mode="bilinear", align_corners=False)
            maps.append(m)
        e = torch.cat(maps, 1)
        return e.permute(0, 2, 3, 1).reshape(e.shape[0], -1, e.shape[1]), grid

    @torch.no_grad()
    def embed(self, x_uint8: torch.Tensor):
        outs, grid = [], None
        for i in range(0, len(x_uint8), self.bs):
            e, grid = self._embed_raw(x_uint8[i:i + self.bs])
            outs.append(e @ self._P if self._P is not None else e)
        return torch.cat(outs), grid

    def load_images(self, items: Union[ImageLike, Sequence[ImageLike]]) -> torch.Tensor:
        """Paths, uint8 HWC arrays, or uint8 (C,H,W)/(B,C,H,W) tensors -> uint8 (B,3,S,S)."""
        if isinstance(items, torch.Tensor) and items.dim() == 4:
            x = items
        else:
            if isinstance(items, (str, Path, np.ndarray)) or (isinstance(items, torch.Tensor) and items.dim() == 3):
                items = [items]
            xs = []
            for it in items:
                if isinstance(it, (str, Path)):
                    xs.append(read_image(it, self.size))
                else:
                    t = torch.as_tensor(it)
                    if t.dim() == 3 and t.shape[-1] in (1, 3) and t.shape[0] not in (1, 3):
                        t = t.permute(2, 0, 1)
                    xs.append(t)
            x = torch.stack([t if t.shape[0] == 3 else t.expand(3, -1, -1) for t in xs])
        if tuple(x.shape[-2:]) != (self.size, self.size):
            x = F.interpolate(x.float(), size=(self.size, self.size), mode="bilinear", align_corners=False)
            x = x.round().clamp(0, 255).to(torch.uint8)
        return x.to(torch.uint8)


# ------------------------------------------------------------------------------------------ per-SKU model ----
def _quantise(bank: torch.Tensor):
    lo = bank.min(0).values
    scale = ((bank.max(0).values - lo) / 255).clamp_min(1e-8)
    codes = torch.round((bank - lo) / scale).clamp(0, 255).to(torch.uint8)
    return codes, lo, scale


def _dequantise(codes, lo, scale):
    return codes.float() * scale + lo


def _nn_dist(e: torch.Tensor, bank: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Distance of each row of e (N, D) to its nearest bank row."""
    return torch.cat([torch.cdist(e[i:i + chunk], bank).min(1).values for i in range(0, len(e), chunk)])


def _coreset(z: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    """Greedy k-center (same selection as anomaly.greedy_coreset, without its random projection, which the Embedder
    already applies) using squared distances from one mat-vec per step: ~4x faster than a cdist per step."""
    N = len(z)
    if n >= N:
        return torch.arange(N)
    g = torch.Generator().manual_seed(seed)
    first = int(torch.randint(N, (1,), generator=g))
    sel = torch.empty(n, dtype=torch.long); sel[0] = first
    sq = (z * z).sum(1)
    mind = (sq - 2 * z @ z[first] + sq[first]).clamp_min(0)
    for j in range(1, n):
        i = int(torch.argmax(mind)); sel[j] = i
        mind = torch.minimum(mind, (sq - 2 * z @ z[i] + sq[i]).clamp_min(0))
    return sel


def _coreset_seeded(old: torch.Tensor, forced: torch.Tensor, n: int) -> torch.Tensor:
    """Greedy k-center: start with every row of `forced`, then add rows of `old` farthest from the selection until n."""
    k = n - len(forced)
    if k <= 0:
        return forced.contiguous()
    mind = _nn_dist(old, forced) if len(forced) else torch.full((len(old),), float("inf"))
    sel = []
    for _ in range(min(k, len(old))):
        i = int(torch.argmax(mind)); sel.append(i)
        mind = torch.minimum(mind, torch.cdist(old, old[i:i + 1]).squeeze(1))
    return torch.cat([forced, old[sel]]).contiguous()


def decide(ratio: float, median_ratio: float, pixel_std: float, review_band: float):
    """Outcome policy, shared with mobile/core.js. Abstention is checked first, so an image the station cannot judge
    is never reported as a pass or a fail."""
    flags = []
    if pixel_std < LOW_CONTRAST_STD:
        flags.append("low_contrast_image")
    if median_ratio > UNFAMILIAR_MEDIAN_RATIO:
        flags.append("image_unlike_enrolled_product")
    if flags:
        return "abstain", flags
    if ratio > 1.0:
        return "suspect", flags
    if ratio > 1.0 - review_band:
        return "review", ["near_threshold"]
    return "pass", flags


@dataclass
class Verdict:
    sku: str
    passed: bool
    score: float           # max patch distance to the nearest remembered normal patch
    threshold: float
    ratio: float           # score / threshold; > 1 fails
    heatmap: np.ndarray    # (S, S) patch distances, upsampled and smoothed, in threshold units
    ms: float
    outcome: str = "pass"  # pass | review | suspect | abstain   (`passed` keeps its old meaning: ratio <= 1)
    flags: List[str] = field(default_factory=list)
    median_ratio: float = 0.0
    result_id: Optional[str] = None
    record: Optional[Dict] = None

    def to_dict(self, with_map: bool = False) -> Dict:
        d = {"sku": self.sku, "passed": self.passed, "score": self.score, "threshold": self.threshold,
             "ratio": self.ratio, "ms": self.ms, "outcome": self.outcome, "flags": self.flags,
             "median_ratio": self.median_ratio, "result_id": self.result_id}
        if with_map:
            d["heatmap"] = self.heatmap.tolist()
        return d


@dataclass
class SkuModel:
    sku: str
    fingerprint: str
    spec: Dict
    codes: torch.Tensor
    lo: torch.Tensor
    scale: torch.Tensor
    threshold: float
    bank_budget: int
    version: int = 1
    good_scores: List[float] = field(default_factory=list)
    ok_scores: List[float] = field(default_factory=list)
    defect_scores: List[float] = field(default_factory=list)
    max_far: float = 0.05
    review_band: float = 0.15
    events: List[Dict] = field(default_factory=list)
    _bank: Optional[torch.Tensor] = None

    @property
    def bank(self) -> torch.Tensor:
        if self._bank is None:
            self._bank = _dequantise(self.codes, self.lo, self.scale)
        return self._bank

    def set_bank(self, bank: torch.Tensor):
        self.codes, self.lo, self.scale = _quantise(bank)
        self._bank = None

    def _log(self, kind: str, **kw):
        self.events.append({"t": round(time.time(), 3), "event": kind, "version": self.version, **kw})

    # ---- persistence ----
    def to_bytes(self) -> bytes:
        meta = {"format": FORMAT, "sku": self.sku, "fingerprint": self.fingerprint, "spec": self.spec,
                "threshold": self.threshold, "bank_budget": self.bank_budget, "version": self.version,
                "good_scores": [round(s, 6) for s in self.good_scores],
                "ok_scores": [round(s, 6) for s in self.ok_scores[-500:]],
                "defect_scores": [round(s, 6) for s in self.defect_scores[-500:]], "max_far": self.max_far,
                "review_band": self.review_band, "events": self.events[-200:]}
        buf = io.BytesIO()
        np.savez_compressed(buf, codes=self.codes.numpy(), lo=self.lo.numpy().astype(np.float32),
                            scale=self.scale.numpy().astype(np.float32), meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, b: bytes) -> "SkuModel":
        z = np.load(io.BytesIO(b), allow_pickle=False)
        meta = json.loads(z["meta"].tobytes().decode())
        assert meta["format"] == FORMAT, meta.get("format")
        return cls(sku=meta["sku"], fingerprint=meta["fingerprint"], spec=meta["spec"],
                   codes=torch.from_numpy(z["codes"]), lo=torch.from_numpy(z["lo"].astype(np.float32)),
                   scale=torch.from_numpy(z["scale"].astype(np.float32)), threshold=meta["threshold"],
                   bank_budget=meta["bank_budget"], version=meta["version"], good_scores=meta["good_scores"],
                   ok_scores=meta.get("ok_scores", []), defect_scores=meta.get("defect_scores", []),
                   max_far=meta.get("max_far", 0.05), review_band=meta.get("review_band", 0.15),
                   events=meta["events"])

    # ---- JSON form shared with the mobile app (mobile/core.js, format "ve-station-sku-json/1") ----
    def to_json(self) -> Dict:
        import base64
        b = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
        return {"format": "ve-station-sku-json/1", "sku": self.sku, "fingerprint": self.fingerprint, "spec": self.spec,
                "dim": int(self.codes.shape[1]), "rows": int(self.codes.shape[0]), "threshold": self.threshold,
                "bank_budget": self.bank_budget, "version": self.version, "max_far": self.max_far,
                "review_band": self.review_band, "good_scores": self.good_scores, "ok_scores": self.ok_scores[-500:],
                "defect_scores": self.defect_scores[-500:], "events": self.events[-200:],
                "codes": b(self.codes.numpy().astype(np.uint8)), "lo": b(self.lo.numpy().astype("<f4")),
                "scale": b(self.scale.numpy().astype("<f4"))}

    @classmethod
    def from_json(cls, j: Dict) -> "SkuModel":
        import base64
        assert j.get("format") == "ve-station-sku-json/1", j.get("format")
        d, r = j["dim"], j["rows"]
        f = lambda k, dt: np.frombuffer(base64.b64decode(j[k]), dtype=dt).copy()
        return cls(sku=j["sku"], fingerprint=j["fingerprint"], spec=j["spec"],
                   codes=torch.from_numpy(f("codes", np.uint8).reshape(r, d)), lo=torch.from_numpy(f("lo", "<f4")),
                   scale=torch.from_numpy(f("scale", "<f4")), threshold=j["threshold"], bank_budget=j["bank_budget"],
                   version=j["version"], good_scores=j.get("good_scores", []), ok_scores=j.get("ok_scores", []),
                   defect_scores=j.get("defect_scores", []), max_far=j.get("max_far", 0.05),
                   review_band=j.get("review_band", 0.15), events=j.get("events", []))

    def summary(self) -> Dict:
        return {"sku": self.sku, "version": self.version, "bank_rows": int(self.codes.shape[0]),
                "dim": int(self.codes.shape[1]), "kb": round(len(self.to_bytes()) / 1024, 1),
                "threshold": round(self.threshold, 4), "n_enrolled": next((e["n_images"] for e in self.events
                                                                            if e["event"] == "enroll"), 0),
                "n_marked_ok": sum(e["event"] == "mark_ok" for e in self.events),
                "n_marked_defect": sum(e["event"] == "mark_defect" for e in self.events)}


# ------------------------------------------------------------------------------------------------ engine ----
class Inspector:
    """Stateless operations on (Embedder, SkuModel)."""

    def __init__(self, embedder: Embedder, blur_sigma: float = 4.0):
        self.emb, self.blur = embedder, blur_sigma

    def _build_bank(self, x: torch.Tensor, budget: int, seed: int = 0, e: Optional[torch.Tensor] = None) -> torch.Tensor:
        if e is None:
            e, _ = self.emb.embed(x)
        feats = e.reshape(-1, e.shape[-1])
        bank = feats[_coreset(feats, min(budget, len(feats)), seed=seed)].contiguous()
        return _dequantise(*_quantise(bank))     # calibrate against exactly what will be stored

    def _scores(self, x: torch.Tensor, bank: torch.Tensor, pre=None):
        """pre: optional (embeddings, grid) already computed for x (benchmarks reuse test embeddings across banks)."""
        e, grid = pre if pre is not None else self.emb.embed(x)
        B = e.shape[0]
        d = _nn_dist(e.reshape(-1, e.shape[-1]), bank).view(B, 1, *grid)
        return d.flatten(1).max(1).values, d, e

    def _calibrate(self, x: torch.Tensor, budget: int, z: float, folds: int = 5, seed: int = 0):
        """Good-only threshold. Cross-fold: each good image is scored against a bank built WITHOUT it, giving an honest
        sample of 'score of a new good part'. Threshold = mean + z*std of those scores, floored at their max, so no
        enrolled part would have failed. With n < 4 images there is no held-out estimate: fall back to 1.5x the max
        in-bank score (and say so in the event log)."""
        n = len(x)
        e, grid = self.emb.embed(x)                       # embed once; every fold reuses these features
        if n < 4:
            bank = self._build_bank(None, budget, seed, e)
            s = self._scores(None, bank, (e, grid))[0]
            return float(s.max()) * 1.5 + 1e-6, s.tolist(), "in-bank x1.5 (n<4)"
        k = min(folds, n)
        idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        scores = torch.empty(n)
        for f in range(k):
            hold = idx[f::k]
            keep = idx[torch.isin(idx, hold, invert=True)]
            bank = self._build_bank(None, int(budget * len(keep) / n), seed, e[keep])
            scores[hold] = self._scores(None, bank, (e[hold], grid))[0]
        self._last_e = e
        thr = max(float(scores.mean() + z * scores.std()), float(scores.max()))
        return thr, scores.tolist(), f"{k}-fold mean+{z}sd, floor max"

    def enroll(self, sku: str, x: torch.Tensor, bank_budget: int = 1000, z: float = 3.0, seed: int = 0) -> SkuModel:
        t0 = time.perf_counter()
        thr, good, rule = self._calibrate(x, bank_budget, z, seed=seed)
        bank = self._build_bank(x, bank_budget, seed, getattr(self, "_last_e", None))
        self._last_e = None
        m = SkuModel(sku=sku, fingerprint=self.emb.fingerprint, spec=self.emb.spec, codes=None, lo=None, scale=None,
                     threshold=thr, bank_budget=bank_budget, good_scores=good)
        m.set_bank(bank)
        m._log("enroll", n_images=len(x), bank_rows=len(bank), threshold=thr, rule=rule,
               seconds=round(time.perf_counter() - t0, 3))
        return m

    def inspect(self, m: SkuModel, x: torch.Tensor, pre=None) -> List[Verdict]:
        assert m.fingerprint == self.emb.fingerprint, "SKU model was built with a different backbone"
        t0 = time.perf_counter()
        s, d, _ = self._scores(x, m.bank, pre)
        S = self.emb.size
        maps = gaussian_blur(F.interpolate(d, size=(S, S), mode="bilinear", align_corners=False), self.blur)[:, 0]
        ms = (time.perf_counter() - t0) * 1000 / len(x)
        med = (d.flatten(1) / m.threshold).median(1).values
        std = x.float().flatten(1).std(1) if x is not None else torch.full((len(s),), 255.0)
        out = []
        for si, mi, mr, sd in zip(s, maps, med, std):
            ratio = float(si / m.threshold)
            outcome, flags = decide(ratio, float(mr), float(sd), m.review_band)
            out.append(Verdict(m.sku, bool(si <= m.threshold), float(si), m.threshold, ratio, (mi / m.threshold).numpy(),
                               ms, outcome, flags, float(mr)))
        return out

    def mark_ok(self, m: SkuModel, x: torch.Tensor, novelty: float = 0.5) -> Dict:
        """Operator says these parts are good. Add their novel patches (distance > novelty * threshold) to the bank;
        if the bank outgrows 1.25x its budget, trim it back to budget, keeping the new patches."""
        s, d, e = self._scores(x, m.bank)
        feats = e.reshape(-1, e.shape[-1])
        new = feats[d.flatten() > novelty * m.threshold]
        bank = torch.cat([m.bank, new]) if len(new) else m.bank
        if len(bank) > 1.25 * m.bank_budget:
            # operator corrections are kept: k-center selection starts from the new patches and fills the rest of the
            # budget from the old bank; corrections may take at most half the budget, so enrolled knowledge survives
            cap = m.bank_budget // 2
            keep_new = new if len(new) <= cap else new[_coreset(new, cap)]
            bank = _coreset_seeded(m.bank, keep_new, m.bank_budget)
        m.set_bank(bank)
        m.version += 1
        after = self._scores(x, m.bank)[0]
        m.ok_scores += [float(v) for v in after]
        retuned = self._retune(m)
        rec = {"n_images": len(x), "added_patches": int(len(new)), "bank_rows": int(len(bank)),
               "scores_before": [round(float(v), 4) for v in s], "scores_after": [round(float(v), 4) for v in after],
               "threshold": m.threshold, "retuned": retuned}
        m._log("mark_ok", **rec)
        return rec

    def _retune(self, m: SkuModel) -> bool:
        """Re-pick the threshold once confirmed defects exist: catch as many confirmed defects as possible while the
        false-alarm rate on labelled good parts (cross-fold enrolment scores + parts marked OK) stays <= max_far.
        Ties go to the higher threshold. Count-based costs are wrong here: operators label errors, so a few enrolled good
        parts would be outvoted by dozens of confirmed defects (VisA: shift-2 false alarms went to ~95%)."""
        if not m.defect_scores:
            return False
        g = torch.tensor(m.good_scores + m.ok_scores); d = torch.tensor(m.defect_scores)
        allv = torch.cat([g, d]).sort().values
        cands = torch.cat([allv[:1] * 0.99, (allv[1:] + allv[:-1]) / 2, allv[-1:] * 1.01])
        allowed = int(m.max_far * len(g))
        ok = (g[None, :] > cands[:, None]).sum(1) <= allowed
        misses = (d[None, :] <= cands[:, None]).sum(1).float()
        misses[~ok] = float("inf")
        best = cands[(misses == misses.min()).nonzero().flatten()].max()
        changed = abs(float(best) - m.threshold) > 1e-12
        m.threshold = float(best)
        return changed

    def mark_defect(self, m: SkuModel, x: torch.Tensor) -> Dict:
        """Operator confirms these parts are defective. Their scores join the labelled set and the threshold is re-picked
        by `_retune` (a single outlying miss cannot drag the threshold below most good parts)."""
        s = self._scores(x, m.bank)[0]
        missed = [float(v) for v in s if v <= m.threshold]
        old = m.threshold
        m.defect_scores += [float(v) for v in s]
        if self._retune(m):
            m.version += 1
        rec = {"n_images": len(x), "scores": [round(float(v), 4) for v in s], "missed": len(missed),
               "threshold_before": old, "threshold_after": m.threshold}
        m._log("mark_defect", **rec)
        return rec


class Station:
    """A directory of SKU models plus one shared Embedder. root/skus/<sku>.sku, root/audit.jsonl."""

    def __init__(self, root: Union[str, Path], embedder: Embedder):
        self.root = Path(root); (self.root / "skus").mkdir(parents=True, exist_ok=True)
        self.emb, self.eng = embedder, Inspector(embedder)
        self.active: Optional[SkuModel] = None
        self._cache: Dict[str, SkuModel] = {}
        self.identity = evidence.StationIdentity(self.root)
        self.results = evidence.ResultLog(self.root / "results.jsonl", self.identity)

    def _path(self, sku: str) -> Path:
        assert sku and all(c.isalnum() or c in "-_." for c in sku) and not sku.startswith("."), f"bad SKU name {sku!r}"
        return self.root / "skus" / f"{sku}.sku"

    def _audit(self, **kw):
        with open(self.root / "audit.jsonl", "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), **kw}) + "\n")

    def save(self, m: SkuModel):
        p = self._path(m.sku); tmp = p.with_suffix(".tmp")
        tmp.write_bytes(m.to_bytes()); tmp.replace(p)
        self._cache[m.sku] = m

    def load(self, sku: str) -> SkuModel:
        if sku not in self._cache:
            p = self._path(sku)
            if p.is_symlink() or not p.is_file():
                raise ValueError(f"SKU file for {sku} is missing or is a symlink")
            if p.stat().st_size > MAX_SKU_BYTES:
                raise ValueError(f"SKU file for {sku} is too large to be a SKU model")
            m = SkuModel.from_bytes(p.read_bytes())
            if m.sku != sku:
                raise ValueError(f"file {p.name} contains SKU {m.sku!r}")
            if m.fingerprint != self.emb.fingerprint:
                raise ValueError(f"SKU {sku} was built with backbone {m.fingerprint}, station has {self.emb.fingerprint}")
            self._cache[sku] = m
        return self._cache[sku]

    def skus(self) -> List[str]:
        return sorted(p.stem for p in (self.root / "skus").glob("*.sku"))

    def enroll(self, sku: str, images, **kw) -> SkuModel:
        m = self.eng.enroll(sku, self.emb.load_images(images), **kw)
        self.save(m); self.active = m
        self._audit(event="enroll", sku=sku, **{k: v for k, v in m.events[-1].items() if k not in ("t", "event")})
        return m

    def changeover(self, sku: str) -> SkuModel:
        self.active = self.load(sku)
        self._audit(event="changeover", sku=sku, version=self.active.version)
        return self.active

    def _need_active(self):
        if self.active is None:
            raise RuntimeError("no active SKU: enroll or changeover first")
        return self.active

    def _base_record(self, operation: str, request_id: Optional[str], operator_id: Optional[str]) -> Dict:
        return {"schema": evidence.SCHEMA, "request_id": request_id or evidence.new_id("req"),
                "result_id": evidence.new_id("res"), "operation": operation, "created_at": evidence.now_iso(),
                "station_id": self.identity.station_id, "engine_version": evidence.ENGINE_VERSION,
                "model_id": f"{self.emb.spec['backbone']}@{self.emb.spec['size']}px", "model_hash": self.emb.fingerprint,
                "operator_id": operator_id}

    @staticmethod
    def _source_hashes(images) -> List[Optional[str]]:
        items = images if isinstance(images, (list, tuple)) else [images]
        return [hashlib.sha256(Path(i).read_bytes()).hexdigest() if isinstance(i, (str, Path)) else None for i in items]

    def inspect(self, images, request_ids: Optional[Sequence[str]] = None, operator_id: Optional[str] = None) -> List[Verdict]:
        """Inspects and logs one gg-inspection-result/1 record per image. A repeated request_id returns the stored
        record without logging twice (retries are safe)."""
        m = self._need_active()
        x = self.emb.load_images(images)
        v = self.eng.inspect(m, x)
        src = self._source_hashes(images) if not isinstance(images, torch.Tensor) else [None] * len(v)
        if len(src) != len(v):
            src = [None] * len(v)
        for i, r in enumerate(v):
            rec = self._base_record("inspect_2d", request_ids[i] if request_ids else None, operator_id)
            ih = {"analysed_pixels_sha256": hashlib.sha256(x[i].contiguous().numpy().tobytes()).hexdigest()}
            if src[i]:
                ih["source_file_sha256"] = src[i]
            rec.update({
                "sku_id": m.sku, "sku_version": m.version, "input_hashes": ih,
                "units": "dimensionless anomaly score; 1.0 = this SKU's threshold; not a physical measurement",
                "status": "insufficient_data" if r.outcome == "abstain" else "ok",
                "outcome": r.outcome,
                "measurements": {"score": round(r.score, 6), "threshold": round(m.threshold, 6), "ratio": round(r.ratio, 6),
                                 "median_patch_ratio": round(r.median_ratio, 6), "review_band": m.review_band},
                "quality_flags": r.flags, "not_measured": evidence.NOT_MEASURED_2D,
                "uncertainty": {"kind": "none_estimated", "note": "single-threshold screening score; see STATION.md"},
                "review_status": "unreviewed", "reviews_result_id": None,
                "provenance": {"code": "vision_engine.station", "sku_threshold_rule": "good-only cross-fold, retuned by confirmed defects (max_far)"},
            })
            rec = self.results.append(rec)
            r.result_id, r.record = rec["result_id"], rec
            r.outcome = rec["outcome"]
            # audit.jsonl keeps its exact legacy keys: Diamond's adapter rejects unknown keys. Outcomes and result IDs
            # live in results.jsonl.
            self._audit(event="inspect", sku=m.sku, version=m.version, passed=r.passed, ratio=round(r.ratio, 4))
        return v

    def _review(self, decision: str, result_id: Optional[str], operator_id: Optional[str], request_id: Optional[str],
                m: SkuModel, detail: Dict) -> Dict:
        if result_id is not None and self.results.get(result_id) is None:
            raise ValueError(f"unknown result_id {result_id}")
        rec = self._base_record("review", request_id, operator_id)
        rec.update({"sku_id": m.sku, "sku_version": m.version, "input_hashes": {}, "units": "none",
                    "status": "ok", "outcome": None, "measurements": detail, "quality_flags": [],
                    "not_measured": evidence.NOT_MEASURED_2D, "uncertainty": {"kind": "none_estimated"},
                    "review_status": decision, "reviews_result_id": result_id,
                    "provenance": {"code": "vision_engine.station", "action": "operator review; SKU model updated"}})
        return self.results.append(rec)

    def _check_learnable(self, result_id: Optional[str]):
        """Feedback teaches the SKU model, so it must never come from an image the station could not judge (wrong
        product, blocked camera): marking another product's part 'OK' would teach that product into this SKU."""
        if result_id is None:
            return
        r = self.results.get(result_id)
        if r is None:
            raise ValueError(f"unknown result_id {result_id}")
        if r.get("outcome") == "abstain":
            raise ValueError("this result was a RETAKE (the station could not judge the image); retake it instead of "
                             "teaching from it")

    def mark_ok(self, images, result_id: Optional[str] = None, operator_id: Optional[str] = None,
                request_id: Optional[str] = None) -> Dict:
        self._check_learnable(result_id)
        m = self._need_active(); rec = self.eng.mark_ok(m, self.emb.load_images(images)); self.save(m)
        self._audit(event="mark_ok", sku=m.sku, version=m.version, added=rec["added_patches"])
        rec["review"] = self._review("marked_ok", result_id, operator_id, request_id, m,
                                     {"added_patches": rec["added_patches"], "threshold": round(m.threshold, 6)})
        return rec

    def mark_defect(self, images, result_id: Optional[str] = None, operator_id: Optional[str] = None,
                    request_id: Optional[str] = None) -> Dict:
        self._check_learnable(result_id)
        m = self._need_active(); rec = self.eng.mark_defect(m, self.emb.load_images(images)); self.save(m)
        self._audit(event="mark_defect", sku=m.sku, version=m.version, missed=rec["missed"])
        rec["review"] = self._review("confirmed_defect", result_id, operator_id, request_id, m,
                                     {"missed": rec["missed"], "threshold": round(m.threshold, 6)})
        return rec

    def verify_results(self) -> Dict:
        key = (self.root / "station.key").read_bytes() if (self.root / "station.key").exists() else None
        if not (self.root / "results.jsonl").exists():
            return {"ok": True, "records": 0, "first_error": None}
        return evidence.verify_log(self.root / "results.jsonl", self.identity.meta, key)

    def table(self) -> List[Dict]:
        return [self.load(s).summary() for s in self.skus()]

    # ---- fleet bundles ----
    def export_bundle(self, path: Union[str, Path], skus: Optional[Sequence[str]] = None) -> Dict:
        skus = list(skus or self.skus())
        manifest = {"format": "ve-station-bundle/1", "fingerprint": self.emb.fingerprint, "spec": self.emb.spec,
                    "created": round(time.time(), 3), "files": {}}
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:   # .sku files are already compressed
            for s in skus:
                b = self._path(s).read_bytes()
                z.writestr(f"{s}.sku", b)
                manifest["files"][f"{s}.sku"] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b),
                                                 "version": self.load(s).version}
            z.writestr("manifest.json", json.dumps(manifest, indent=1))
        self._audit(event="export_bundle", skus=skus, bytes=Path(path).stat().st_size)
        return manifest

    def import_bundle(self, path: Union[str, Path], allow_downgrade: bool = False) -> List[str]:
        """Verify every file's hash and the backbone fingerprint before writing anything; skip older versions."""
        p = Path(path)
        if p.is_symlink() or p.stat().st_size > MAX_BUNDLE_BYTES:
            raise ValueError("bundle is a symlink or too large")
        with zipfile.ZipFile(p) as z:
            sizes = {i.filename: i.file_size for i in z.infolist()}
            if sum(sizes.values()) > MAX_BUNDLE_BYTES or sizes.get("manifest.json", 0) > 2 ** 20:
                raise ValueError("bundle expands to an unreasonable size")
            man = json.loads(z.read("manifest.json"))
            if man["fingerprint"] != self.emb.fingerprint:
                raise ValueError(f"bundle backbone {man['fingerprint']} != station {self.emb.fingerprint}")
            blobs = {}
            for name, info in man["files"].items():
                if not SKU_FILE_RE.match(name) or name not in sizes:
                    raise ValueError(f"bundle entry {name!r} is not a plain SKU file name")
                if sizes[name] > MAX_SKU_BYTES:
                    raise ValueError(f"bundle entry {name} is too large to be a SKU model")
                b = z.read(name)
                if hashlib.sha256(b).hexdigest() != info["sha256"]:
                    raise ValueError(f"hash mismatch for {name}: bundle corrupted or tampered")
                blobs[name] = b
        written = []
        models = {}
        for name, b in blobs.items():                         # check everything before writing anything
            m = SkuModel.from_bytes(b)
            if m.sku + ".sku" != name or m.fingerprint != self.emb.fingerprint:
                raise ValueError(f"bundle entry {name} contains SKU {m.sku!r} for model {m.fingerprint}")
            models[name] = m
        for name, m in models.items():
            if m.sku in self.skus() and not allow_downgrade and self.load(m.sku).version > m.version:
                continue
            self.save(m); written.append(m.sku)
        self._audit(event="import_bundle", skus=written)
        return written
