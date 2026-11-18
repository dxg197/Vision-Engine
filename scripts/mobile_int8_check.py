"""Does the int8 on-device embedder detect as well as fp32? Same station code, embeddings from ONNX Runtime.
python scripts/mobile_int8_check.py runs/mobile/resnet18_256 --cats candle cashew pcb1 capsules fryum pcb4"""
import argparse, json, os, sys
import numpy as np, torch
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_engine.data import load_visa
from vision_engine.metrics import auroc
from vision_engine.station import Embedder, Inspector

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--cats", nargs="+"); ap.add_argument("--k", type=int, default=10)
a = ap.parse_args(); torch.set_num_threads(8)
man = json.load(open(f"{a.dir}/manifest.json")); S = man["size"]; grid = tuple(man["grid"])
emb = Embedder("resnet18_in", size=S)
res = {}
for variant in ["embedder.onnx", "embedder.int8.onnx"]:
    sess = ort.InferenceSession(f"{a.dir}/{variant}", providers=["CPUExecutionProvider"])
    emb.embed = lambda x: (torch.from_numpy(np.concatenate([sess.run(None, {"image": i[None].float().numpy()})[0] for i in x])), grid)
    eng = Inspector(emb); rows = []
    for c in a.cats:
        pool, te = load_visa("data/visa", c, S, max_train=30, seed=123)
        sel = torch.from_numpy(np.random.default_rng(0).choice(len(pool), a.k, replace=False))
        m = eng.enroll(c, pool.images[sel], bank_budget=1000)
        v = eng.inspect(m, te.images)
        s = np.array([r.score for r in v]); lab = te.labels.numpy(); p = np.array([r.passed for r in v])
        rows.append({"cat": c, "auroc": auroc(s, lab), "far": float((~p & (lab == 0)).mean() / (lab == 0).mean()),
                     "miss": float((p & (lab == 1)).mean() / (lab == 1).mean())})
        print(variant, rows[-1], flush=True)
    res[variant] = rows
json.dump(res, open(f"{a.dir}/int8_check.json", "w"), indent=1)
for v, rows in res.items():
    print(v, "mean AUROC", round(np.mean([r["auroc"] for r in rows]), 4))
