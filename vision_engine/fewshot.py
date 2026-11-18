"""Few-example adaptation with a CLOSED-FORM readout — the "analytical initialisation" lever.

A frozen PE-GADTRN backbone produces pooled embeddings phi(x). The readout is solved, not
trained:

    W = (Phi^T Phi + lam I)^-1 Phi^T Y           ridge regression onto one-hot targets

Kept as SUFFICIENT STATISTICS (G = Phi^T Phi, Bm = Phi^T Y, mu, n). Consequences:
  * adding examples is a rank-k update of G — exact, no revisit of old data;
  * adding a CLASS is a new column of Bm — exact, old classes untouched. This is the vision
    analogue of Ant Farm's grow-an-ant: new skill, frozen base, nothing retrained;
  * fitting is one d x d solve (d = 88 for preset s): microseconds, on any CPU.

Archive context (Ant Farm CLAUDE.md, 2026-09-24): closed-form warm starts were inert for FINAL
accuracy of whole networks, but a closed-form readout for newly grown ants reached threshold in
0.57x the steps of clone-init and was adopted. The readout is exactly where it earns its keep.

A cosine-prototype classifier is provided as the comparison arm.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def embed(backbone, x: torch.Tensor, bs: int = 64, device=None) -> torch.Tensor:
    backbone.eval()
    dev = device or next(backbone.parameters()).device
    return torch.cat([backbone.forward_features(x[i:i + bs].to(dev))["pooled"].float().cpu()
                      for i in range(0, len(x), bs)])


class ClosedFormHead:
    def __init__(self, dim: int, lam: float = 1e-1, standardize: bool = True):
        self.dim, self.lam, self.standardize = dim, lam, standardize
        self.G = torch.zeros(dim + 1, dim + 1, dtype=torch.float64)      # +1: bias column
        self.B = torch.zeros(dim + 1, 0, dtype=torch.float64)
        self.s1 = torch.zeros(dim, dtype=torch.float64)
        self.s2 = torch.zeros(dim, dtype=torch.float64)
        self.n = 0
        self.classes: List[str] = []
        self.W: Optional[torch.Tensor] = None
        self._mu = None; self._sd = None

    # The design matrix is built from RAW features; standardisation is folded into the solve so
    # that statistics stay additive (a standardised G would change whenever mu/sd change).
    def _aug(self, phi):
        return torch.cat([phi.double(), torch.ones(len(phi), 1, dtype=torch.float64)], 1)

    def add_class(self, name: str):
        if name in self.classes:
            return self.classes.index(name)
        self.classes.append(name)
        self.B = torch.cat([self.B, torch.zeros(self.dim + 1, 1, dtype=torch.float64)], 1)
        return len(self.classes) - 1

    def update(self, phi: torch.Tensor, labels: Sequence[str]):
        idx = torch.tensor([self.add_class(l) for l in labels])
        X = self._aug(phi)
        Y = F.one_hot(idx, len(self.classes)).double()
        self.G += X.t() @ X
        self.B += X.t() @ Y
        self.s1 += phi.double().sum(0); self.s2 += (phi.double() ** 2).sum(0); self.n += len(phi)
        self.W = None
        return self

    def solve(self):
        d = self.dim
        if self.standardize and self.n > 1:
            mu = self.s1 / self.n
            sd = (self.s2 / self.n - mu ** 2).clamp_min(1e-8).sqrt()
        else:
            mu = torch.zeros(d, dtype=torch.float64); sd = torch.ones(d, dtype=torch.float64)
        # x_std = (x - mu)/sd ; [x_std, 1] = [x, 1] @ T with T = [[diag(1/sd), 0], [-mu/sd, 1]]
        T = torch.zeros(d + 1, d + 1, dtype=torch.float64)
        T[:d, :d] = torch.diag(1 / sd); T[d, :d] = -mu / sd; T[d, d] = 1
        Gs = T.t() @ self.G @ T
        Bs = T.t() @ self.B
        reg = self.lam * torch.eye(d + 1, dtype=torch.float64); reg[d, d] = 0     # bias unregularised
        # standardised features have unit variance, so lam is relative to G/n ~ I
        Ws = torch.linalg.solve(Gs + reg * max(self.n, 1), Bs)
        self.W = T @ Ws                                                          # back to raw features
        return self

    def logits(self, phi: torch.Tensor) -> torch.Tensor:
        if self.W is None:
            self.solve()
        return (self._aug(phi) @ self.W).float()

    def predict(self, phi: torch.Tensor) -> List[str]:
        return [self.classes[i] for i in self.logits(phi).argmax(1).tolist()]

    def state(self) -> Dict[str, object]:
        return {"G": self.G, "B": self.B, "s1": self.s1, "s2": self.s2, "n": self.n,
                "classes": list(self.classes), "lam": self.lam, "dim": self.dim}


class PrototypeHead:
    """Cosine nearest-class-mean. The no-solve comparison arm."""

    def __init__(self):
        self.sums: Dict[str, torch.Tensor] = {}
        self.counts: Dict[str, int] = {}

    def update(self, phi, labels):
        for v, l in zip(phi, labels):
            self.sums[l] = self.sums.get(l, 0) + v.double(); self.counts[l] = self.counts.get(l, 0) + 1
        return self

    def predict(self, phi):
        names = list(self.sums)
        P = F.normalize(torch.stack([self.sums[n] / self.counts[n] for n in names]).float(), dim=1)
        return [names[i] for i in (F.normalize(phi.float(), dim=1) @ P.t()).argmax(1).tolist()]


def few_shot_episode(backbone, x_train, y_train, x_test, y_test, shots: int, seed: int = 0,
                     lam: float = 1e-1) -> Dict[str, float]:
    """Sample `shots` examples per class, fit both heads, report accuracy on the test set."""
    g = np.random.default_rng(seed)
    y_train = np.asarray(y_train)
    idx = np.concatenate([g.choice(np.where(y_train == c)[0], shots, replace=False) for c in np.unique(y_train)])
    ftr = embed(backbone, x_train[idx]); fte = embed(backbone, x_test)
    ltr = [str(v) for v in y_train[idx]]; lte = [str(v) for v in np.asarray(y_test)]
    cf = ClosedFormHead(ftr.shape[1], lam).update(ftr, ltr)
    pr = PrototypeHead().update(ftr, ltr)
    acc = lambda pred: float(np.mean([a == b for a, b in zip(pred, lte)]))
    return {"shots": shots, "closed_form_acc": acc(cf.predict(fte)), "prototype_acc": acc(pr.predict(fte))}
