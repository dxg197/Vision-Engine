"""Ant Farm perception interface: a PE-GADTRN vision ant that is independently trainable.

Design rules (from the Ant Farm Multimodal proposal and Ant Farm's own conventions):

1. Do NOT force images into language tokens. A vision ant emits a compact STRUCTURED packet:
   the spatial token lattice is preserved, alongside a pooled embedding, closed-set
   predictions, confidence, an optional anomaly map, a modality tag, a timestamp, and a
   memory/retrieval key. Language is produced downstream only if needed.
2. Media ants are independently trainable and replaceable. Nothing here imports `antfarm`;
   the only coupling is the tensor contract below. A customer adds a vision skill without
   retraining the colony (and adds a CLASS via fewshot.ClosedFormHead without retraining the ant).
3. Entry into a colony follows Ant Farm's zero-init convention (TownComm.proj, RotTownComm alpha):
   `ColonyAdapter` projects packet tokens into the colony's residual stream (`[T, d_model]`)
   through a ZERO-initialised map, so attaching a vision ant leaves the colony's behaviour
   bit-identical until the adapter is trained.

Ant Farm contract (Project Ant Farm @ 2026-11): ants map [T, d_model] -> [T, d_model] rows;
ColonyV2 consumes token embeddings in its d_model stream. `ColonyAdapter.prefix_tokens()` returns
[B, T_vis, d_model] rows to prepend; T_vis is the stage-3 lattice (4x4 = 16 tokens at 32px,
32x32/8 = 16x16 at 256px unless pooled down via `max_tokens`).
"""
from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

PACKET_VERSION = "vision-packet/1"


@dataclass
class PerceptionPacket:
    modality: str                              # "vision" (later: "audio", "video")
    source_id: str                             # camera / file / stream identifier
    timestamp: float                           # seconds since epoch (video/audio alignment)
    tokens: torch.Tensor                       # (B, T, C) spatial lattice, row-major
    grid: tuple                                # (h, w) of the lattice
    pooled: torch.Tensor                       # (B, C)
    labels: Optional[List[str]] = None         # closed-set top-1 per image
    confidence: Optional[torch.Tensor] = None  # (B,) calibrated-ish max-softmax
    anomaly_score: Optional[torch.Tensor] = None   # (B,)
    anomaly_map: Optional[torch.Tensor] = None     # (B, H, W)
    memory_key: Optional[List[str]] = None     # content hash per image for recall / dedup
    schema_fingerprint: Optional[str] = None   # label list this packet was decoded against
    ant_id: str = ""                           # stable 128-bit id (Ant Farm V4_LARGE_ROSTER §4.1)
    version: str = PACKET_VERSION

    def summary(self) -> List[Dict[str, object]]:
        out = []
        for i in range(self.pooled.shape[0]):
            d = {"modality": self.modality, "source": self.source_id, "t": self.timestamp, "ant": self.ant_id}
            if self.labels: d["label"] = self.labels[i]
            if self.confidence is not None: d["confidence"] = round(float(self.confidence[i]), 4)
            if self.anomaly_score is not None: d["anomaly"] = round(float(self.anomaly_score[i]), 4)
            out.append(d)
        return out


class VisionAnt(nn.Module):
    """Wraps a backbone (+ optional classifier head names, + optional anomaly detector)."""

    def __init__(self, backbone: nn.Module, class_names: Optional[Sequence[str]] = None,
                 detector=None, ant_id: Optional[str] = None):
        super().__init__()
        self.backbone = backbone
        self.class_names = list(class_names) if class_names else None
        self.detector = detector
        self.ant_id = ant_id or uuid.uuid4().hex          # 128-bit, not the collision-prone 32-bit ids
        self.fingerprint = (hashlib.sha256(repr(self.class_names).encode()).hexdigest()[:16]
                            if self.class_names else None)

    @torch.no_grad()
    def perceive(self, x: torch.Tensor, source_id: str = "camera0", timestamp: Optional[float] = None,
                 x_raw: Optional[torch.Tensor] = None) -> PerceptionPacket:
        self.backbone.eval()
        f = self.backbone.forward_features(x)
        pkt = PerceptionPacket(modality="vision", source_id=source_id, timestamp=timestamp or time.time(),
                               tokens=f["tokens"], grid=tuple(f["hw3"]), pooled=f["pooled"],
                               schema_fingerprint=self.fingerprint, ant_id=self.ant_id)
        if self.class_names and hasattr(self.backbone, "head"):
            p = F.softmax(self.backbone.head(f["pooled"]), -1)
            conf, idx = p.max(-1)
            pkt.labels = [self.class_names[i] for i in idx.tolist()]
            pkt.confidence = conf
        if self.detector is not None:
            s, m = self.detector.predict(x)
            pkt.anomaly_score, pkt.anomaly_map = torch.as_tensor(s), torch.as_tensor(m)
        src = x_raw if x_raw is not None else x
        pkt.memory_key = [hashlib.sha1(src[i].detach().cpu().numpy().tobytes()).hexdigest()[:16]
                          for i in range(src.shape[0])]
        return pkt


class ColonyAdapter(nn.Module):
    """Packet -> colony residual-stream rows. Zero-initialised: attaching it changes nothing."""

    def __init__(self, in_dim: int, d_model: int, max_tokens: Optional[int] = 16, n_modalities: int = 4):
        super().__init__()
        self.max_tokens = max_tokens
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, d_model, bias=False)
        self.modality_emb = nn.Embedding(n_modalities, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_tokens or 256, d_model))
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.modality_emb.weight)
        self.modality_ids = {"vision": 0, "audio": 1, "video": 2, "sensor": 3}

    def prefix_tokens(self, pkt: PerceptionPacket) -> torch.Tensor:
        t = pkt.tokens
        if self.max_tokens and t.shape[1] > self.max_tokens:          # adaptive pool the lattice
            h, w = pkt.grid
            side = int(self.max_tokens ** 0.5)
            m = t.transpose(1, 2).reshape(t.shape[0], -1, h, w)
            t = F.adaptive_avg_pool2d(m, (side, side)).flatten(2).transpose(1, 2)
        out = self.proj(self.norm(t))
        mid = torch.tensor(self.modality_ids.get(pkt.modality, 0), device=t.device)
        return out + self.modality_emb(mid) + self.pos[:, :out.shape[1]]
