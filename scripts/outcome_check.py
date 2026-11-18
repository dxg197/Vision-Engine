"""How the four outcomes (pass/review/suspect/abstain) fall on real parts: VisA, k good parts, ResNet-18.
Checks that abstention does not fire on genuine parts of the right product, and that it does fire on another product's
parts (a simulated wrong-SKU changeover). python scripts/outcome_check.py --data data/visa --k 20"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_engine.data import load_visa
from vision_engine.station import Embedder, Inspector

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/visa"); ap.add_argument("--k", type=int, default=20)
ap.add_argument("--out", default="runs/station/outcomes.json"); a = ap.parse_args()
torch.set_num_threads(8)
emb = Embedder("resnet18_in", size=256); eng = Inspector(emb)
rows, data = [], {}
for c in CATS:
    pool, te = load_visa(a.data, c, 256, max_train=60, seed=123)
    data[c] = (pool, te)
for i, c in enumerate(CATS):
    pool, te = data[c]
    m = eng.enroll(c, pool.images[torch.from_numpy(np.random.default_rng(0).choice(len(pool), a.k, replace=False))], bank_budget=1000)
    lab = te.labels.numpy()
    vs = eng.inspect(m, te.images)
    out = np.array([v.outcome for v in vs]); med = np.array([v.median_ratio for v in vs])
    other = CATS[(i + 1) % len(CATS)]                     # wrong-SKU changeover: another product's good parts
    wv = eng.inspect(m, data[other][1].images[data[other][1].labels == 0][:40])
    wrong = np.array([v.outcome for v in wv]); wmed = np.array([v.median_ratio for v in wv])
    frac = lambda arr, o: float((arr == o).mean()) if len(arr) else float("nan")
    r = {"cat": c, "wrong_sku": other}
    for name, arr in [("good", out[lab == 0]), ("defect", out[lab == 1]), ("wrong_sku", wrong)]:
        for o in ["pass", "review", "suspect", "abstain"]:
            r[f"{name}_{o}"] = round(frac(arr, o), 3)
    r["median_ratio"] = {"good": med[lab == 0].tolist(), "defect": med[lab == 1].tolist(), "wrong_sku": wmed.tolist()}
    rows.append(r); print(json.dumps({k: v for k, v in r.items() if k != "median_ratio"}), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(rows, open(a.out, "w"), indent=1)
mean = lambda k: round(float(np.mean([r[k] for r in rows])), 3)
print("MEAN good: pass %s review %s suspect %s abstain %s" % tuple(mean(f"good_{o}") for o in ["pass", "review", "suspect", "abstain"]))
print("MEAN defect: pass %s review %s suspect %s abstain %s" % tuple(mean(f"defect_{o}") for o in ["pass", "review", "suspect", "abstain"]))
print("MEAN wrong_sku: pass %s review %s suspect %s abstain %s" % tuple(mean(f"wrong_sku_{o}") for o in ["pass", "review", "suspect", "abstain"]))

allm = {g: np.concatenate([np.array(r["median_ratio"][g]) for r in rows]) for g in ["good", "defect", "wrong_sku"]}
for g, v in allm.items():
    print(g, "median-patch-ratio quantiles 50/90/99/99.9/max:", np.round(np.quantile(v, [0.5, 0.9, 0.99, 0.999, 1.0]), 3).tolist())
for t in [0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
    print(f"cut {t}: abstain good {np.mean(allm['good'] > t):.4f}  defect {np.mean(allm['defect'] > t):.4f}  wrong_sku {np.mean(allm['wrong_sku'] > t):.4f}")
