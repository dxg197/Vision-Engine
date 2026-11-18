"""Few-shot benchmark of the Inspection Station product loop on VisA (CC BY 4.0).

For each category, shot count k and seed:
  1. enroll from k random good training images (the product's own Inspector code: coreset, uint8 bank, cross-fold
     good-only threshold);
  2. score the test set: image AUROC, pixel AUROC, and the OPERATIONAL numbers at the good-only threshold:
     false-alarm rate (good parts failed) and miss rate (defects passed);
  3. feedback loop: the test set is split in two halves ("shift 1", "shift 2"). On shift 1 the operator corrects every
     error (false alarm -> mark_ok, miss -> mark_defect); false-alarm and miss rates are then re-measured on shift 2 only,
     before and after the corrections.
Also records footprint: backbone params, peak activation values at the input size, SKU file KB, enroll s, inspect ms.

python scripts/station_bench.py --data data/visa --backbone resnet18_in --shots 5 10 20 --seeds 0 1 --out runs/station
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_engine.anomaly import gaussian_blur
from vision_engine.data import load_visa
from vision_engine.footprint import peak_activation_values
from vision_engine.metrics import auroc, pixel_auroc
from vision_engine.station import Embedder, Inspector

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
        "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/visa"); ap.add_argument("--backbone", default="resnet18_in"); ap.add_argument("--ckpt")
ap.add_argument("--cats", nargs="+", default=CATS); ap.add_argument("--shots", nargs="+", type=int, default=[5, 10, 20])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1]); ap.add_argument("--size", type=int, default=256)
ap.add_argument("--budget", type=int, default=1000); ap.add_argument("--proj-dim", type=int, default=128)
ap.add_argument("--max-test", type=int); ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--out", default="runs/station")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
emb = Embedder(a.backbone, size=a.size, proj_dim=a.proj_dim or None, ckpt=a.ckpt)
eng = Inspector(emb)
params = sum(p.numel() for p in emb.model.parameters())
peak = None
try:
    class _F(torch.nn.Module):          # peak activations of the feature path actually used
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, x): return s.m.forward_features(x)["stage3"]
    peak = peak_activation_values(_F(emb.model), (1, 3, a.size, a.size))
except Exception as e:
    print("peak measurement failed:", e)
out_path = f"{a.out}/visa_{a.backbone}_b{a.budget}_p{a.proj_dim}.json"
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
for cat in a.cats:
    t0 = time.perf_counter()
    pool, te = load_visa(a.data, cat, a.size, max_train=max(a.shots) * 3, seed=123, max_test=a.max_test)
    pre = emb.embed(te.images)
    lab, masks = te.labels.numpy(), te.masks.numpy()
    g = np.random.default_rng(7); order = g.permutation(len(lab)); h1, h2 = order[: len(lab) // 2], order[len(lab) // 2:]
    print(f"[{cat}] test {len(lab)} embedded in {time.perf_counter() - t0:.0f}s", flush=True)
    for k in a.shots:
        for seed in a.seeds:
            key = f"{cat}/k{k}/s{seed}"
            if key in res:
                continue
            sel = torch.from_numpy(np.random.default_rng(seed).choice(len(pool), k, replace=False))
            t1 = time.perf_counter(); m = eng.enroll(cat, pool.images[sel], bank_budget=a.budget, seed=seed)
            enroll_s = time.perf_counter() - t1
            t2 = time.perf_counter(); v = eng.inspect(m, te.images, pre=pre); inspect_ms = (time.perf_counter() - t2) * 1000 / len(lab)
            s = np.array([r.score for r in v]); passed = np.array([r.passed for r in v])
            maps = np.stack([r.heatmap for r in v])
            far = lambda idx: float((~passed[idx] & (lab[idx] == 0)).sum() / max(1, (lab[idx] == 0).sum()))
            miss = lambda idx: float((passed[idx] & (lab[idx] == 1)).sum() / max(1, (lab[idx] == 1).sum()))
            row = {"cat": cat, "k": k, "seed": seed, "image_auroc": auroc(s, lab),
                   "pixel_auroc": pixel_auroc(maps[lab == 1], masks[lab == 1]) if (lab == 1).any() else None,
                   "far": far(np.arange(len(lab))), "miss": miss(np.arange(len(lab))),
                   # ranking quality, independent of calibration: miss rate at the best threshold giving <= 5% false alarms
                   "miss_at_far5_oracle": float((s[lab == 1] <= np.quantile(s[lab == 0], 0.95)).mean()),
                   "far_shift2_before": far(h2), "miss_shift2_before": miss(h2),
                   "sku_kb": m.summary()["kb"], "enroll_s": enroll_s, "inspect_ms_per_img_scoring_only": inspect_ms}
            # shift 1: operator corrects every error
            fa = [i for i in h1 if lab[i] == 0 and not passed[i]]; ms_ = [i for i in h1 if lab[i] == 1 and passed[i]]
            if fa:
                eng.mark_ok(m, te.images[torch.tensor(fa)])
            if ms_:
                eng.mark_defect(m, te.images[torch.tensor(ms_)])
            p2 = np.array([r.passed for r in eng.inspect(m, te.images[torch.from_numpy(h2)])])
            row.update(n_marked_ok=len(fa), n_marked_defect=len(ms_),
                       far_shift2_after=float((~p2 & (lab[h2] == 0)).sum() / max(1, (lab[h2] == 0).sum())),
                       miss_shift2_after=float((p2 & (lab[h2] == 1)).sum() / max(1, (lab[h2] == 1).sum())),
                       sku_kb_after=m.summary()["kb"])
            res[key] = row
            print(json.dumps({k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in row.items()}), flush=True)
            json.dump({"_meta": {"backbone": a.backbone, "params": params, "peak_act_values": peak, "size": a.size,
                                 "budget": a.budget, "proj_dim": a.proj_dim, "fingerprint": emb.fingerprint}, **{kk: vv for kk, vv in res.items() if kk != "_meta"}},
                      open(out_path, "w"), indent=1)
