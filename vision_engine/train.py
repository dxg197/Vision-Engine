"""Classifier training with the v43 recipe, on CUDA, Apple MPS, or CPU.

v43 recipe (notebook cell 3): AdamW lr 3e-3, wd 5e-2, betas (0.9, 0.95); OneCycle pct 0.12,
div 25, final_div 1e4; label smoothing 0.10; mixup alpha 0.15; grad clip 1.0; EMA 0.9995;
160 epochs, batch 256; RandomCrop(4)+HFlip+AutoAugment+RandomErasing(0.25).

DEVIATION recorded in every run record: no AutoAugment (no torchvision dependency). Expect a
lower number than v43 at equal epochs; compare PE-GADTRN vs CNN only within the same recipe.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .anomaly import pick_device
from .data import batches, gpu_augment, normalize
from .model import count_params


class ModelEMA:
    """EMA with timm-style warmup: effective decay = min(decay, (1+n)/(10+n)).

    A fixed 0.9995 has a ~2000-step time constant; v43 trained 31k steps so it never mattered,
    but at 40 epochs (7.8k steps) or small-data runs (1k steps) the EMA stayed dominated by the
    random init (observed: CNN 25% EMA test acc at train loss 0.97). The warmup removes that lag.
    """

    def __init__(self, model, decay=0.9995, warmup=True):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.warmup = warmup
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates)) if self.warmup else self.decay
        msd = model.state_dict()
        for k, ev in self.ema.state_dict().items():
            mv = msd[k]
            if torch.is_floating_point(ev):
                ev.mul_(d).add_(mv.detach(), alpha=1 - d)
            else:
                ev.copy_(mv)


@torch.no_grad()
def evaluate(model, x_uint8, y, device, bs=500, mean=None, std=None) -> Dict[str, float]:
    model.eval()
    ok, loss, n = 0, 0.0, 0
    ce = nn.CrossEntropyLoss(reduction="sum")
    kw = {} if mean is None else {"mean": mean, "std": std}
    for i in range(0, len(y), bs):
        xb = normalize(x_uint8[i:i + bs].to(device), **kw); yb = y[i:i + bs].to(device)
        out = model(xb)
        loss += float(ce(out, yb)); ok += int((out.argmax(1) == yb).sum()); n += len(yb)
    return {"acc": ok / n, "loss": loss / n}


@torch.no_grad()
def latency(model, device, shape=(1, 3, 32, 32), warmup=10, reps=50) -> Dict[str, float]:
    model.eval()
    x = torch.randn(*shape, device=device)
    sync = (torch.cuda.synchronize if device.type == "cuda" else
            torch.mps.synchronize if device.type == "mps" else (lambda: None))
    for _ in range(warmup):
        model(x)
    sync(); t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    sync()
    ms = (time.perf_counter() - t0) * 1000 / reps
    return {"ms_per_batch": ms, "ms_per_image": ms / shape[0], "batch": shape[0], "device": device.type}


def train_classifier(model: nn.Module, xtr, ytr, xte, yte, epochs: int = 30, batch_size: int = 256,
                     lr: float = 3e-3, weight_decay: float = 5e-2, label_smoothing: float = 0.1,
                     mixup_alpha: float = 0.15, grad_clip: float = 1.0, ema_decay: float = 0.9995,
                     warmup_pct: float = 0.12, seed: int = 0, device: Optional[str] = None,
                     out_dir: Optional[str] = None, name: str = "model", eval_every: int = 1,
                     max_train: Optional[int] = None) -> Dict[str, object]:
    torch.manual_seed(seed); np.random.seed(seed)
    dev = pick_device(device)
    model = model.to(dev)
    if max_train:
        g = torch.Generator().manual_seed(seed)
        sel = torch.randperm(len(ytr), generator=g)[:max_train]
        xtr, ytr = xtr[sel], ytr[sel]
    xtr_d, ytr_d = xtr.to(dev), ytr.to(dev)
    steps_per_epoch = len(ytr) // batch_size
    ema = ModelEMA(model, ema_decay) if ema_decay else None
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    # Pure-DTRN models hold only angles, diagonals and refresh vectors: Ant Farm's --rot-no-decay rule puts all of
    # those in a no-decay group (decay would pull every rotation to the identity and every scale to zero).
    pure = hasattr(model, "parameter_audit")
    # rot_param "R": rotation matrices train at 3x lr (Ant Farm 3.2d tuned 9e-3 vs 3e-3 for angles) and are retracted to
    # SO(d) after every step.
    rmats = {id(t) for t in model.rotation_matrices()} if hasattr(model, "rotation_matrices") else set()
    groups = [{"params": [p for p in model.parameters() if id(p) not in rmats]}]
    if rmats:
        groups.append({"params": [p for p in model.parameters() if id(p) in rmats], "lr": 3 * lr})
    if pure:   # rotation params get no decay; dense attention matrices (if enabled) keep the recipe's decay, as in Ant Farm
        dense = {id(p) for n, p in model.named_parameters() if n.endswith(("qkv.weight", "proj.weight"))}
        g0 = groups[0]["params"]
        groups[0]["params"] = [p for p in g0 if id(p) not in dense]
        if dense:
            groups.append({"params": [p for p in g0 if id(p) in dense], "weight_decay": weight_decay})
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.0 if pure else weight_decay, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g.get("lr", lr) for g in groups], epochs=epochs, steps_per_epoch=steps_per_epoch,
                                                pct_start=warmup_pct, div_factor=25, final_div_factor=1e4)
    hist, best = [], {"acc": -1.0, "epoch": -1}
    t_start = time.perf_counter()
    print(f"=== {name} params={count_params(model):,} device={dev.type} epochs={epochs} n_train={len(ytr)} ===")
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.perf_counter(); tl = 0.0
        for idx in batches(len(ytr), batch_size, True, True, seed * 10_000 + ep):
            idx = idx.to(dev)
            xb = gpu_augment(normalize(xtr_d[idx])); yb = ytr_d[idx]
            if mixup_alpha > 0:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(len(yb), device=dev)
                out = model(lam * xb + (1 - lam) * xb[perm])
                loss = lam * crit(out, yb) + (1 - lam) * crit(out, yb[perm])
            else:
                loss = crit(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step(); sched.step()
            if rmats:
                model.retract_()
            if ema:
                ema.update(model)
            tl += loss.item()
        ep_s = time.perf_counter() - t0
        row = {"epoch": ep, "train_loss": tl / steps_per_epoch, "epoch_seconds": ep_s}
        if ep % eval_every == 0 or ep == epochs:
            if rmats and ema:
                ema.ema.retract_()        # an average of rotations is not a rotation: project before evaluating
            ev = evaluate(ema.ema if ema else model, xte, yte, dev)
            raw = evaluate(model, xte, yte, dev) if ema else ev
            row.update(test_acc=ev["acc"], test_loss=ev["loss"], raw_test_acc=raw["acc"])
            if ev["acc"] > best["acc"]:
                best = {"acc": ev["acc"], "epoch": ep}
            print(f"  ep {ep:3d}/{epochs} loss={row['train_loss']:.4f} test_acc={ev['acc']:.4f} "
                  f"raw={raw['acc']:.4f} best={best['acc']:.4f}@{best['epoch']} {ep_s:.1f}s", flush=True)
        hist.append(row)
    final_model = ema.ema if ema else model
    raw_final = evaluate(model, xte, yte, dev)
    rec = {"raw_final": raw_final, "name": name, "params": count_params(model), "seed": seed, "epochs": epochs, "n_train": len(ytr),
           "best_acc": best["acc"], "best_epoch": best["epoch"], "final": evaluate(final_model, xte, yte, dev),
           "train_seconds": time.perf_counter() - t_start,
           "latency_b1": latency(final_model, dev, (1,) + tuple(xte.shape[1:])),
           "latency_b256": latency(final_model, dev, (256,) + tuple(xte.shape[1:])),
           "recipe_deviations": ["no AutoAugment (v43 used it)", "EMA warmup min(d,(1+n)/(10+n))"]
                                 + (["pure DTRN: no weight decay (Ant Farm --rot-no-decay)"] if pure else []) + ([] if epochs == 160 else [f"epochs={epochs} (v43: 160)"]),
           "history": hist}
    if out_dir:
        p = Path(out_dir); p.mkdir(parents=True, exist_ok=True)
        torch.save(final_model.state_dict(), p / f"{name}_seed{seed}.pt")
        (p / f"{name}_seed{seed}.json").write_text(json.dumps(rec, indent=2))
    rec["model"] = final_model
    return rec
