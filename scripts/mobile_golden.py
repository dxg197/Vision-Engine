"""Goldens for the mobile core parity tests: the Python station enrolls a SKU from synthetic parts and records exactly
what the JS core must reproduce (scores, verdicts, heat, retuned thresholds). No pretrained weights needed.
python scripts/mobile_golden.py mobile/tests/golden.json"""
import base64, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_engine.baselines import build_baseline
from vision_engine.data import synthetic_texture_dataset
from vision_engine.station import Embedder, Inspector, SkuModel

b64 = lambda a: base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()
torch.manual_seed(0)
emb = Embedder("cnn_w16", size=64, layers=("stage1", "stage2"), proj_dim=32, model=build_baseline("cnn_w16"))
eng = Inspector(emb)
tr, te = synthetic_texture_dataset(n_train=12, n_test_good=6, n_test_bad=6, size=64, seed=0)
m = eng.enroll("G-1", tr.images, bank_budget=300)
e_tr, grid = emb.embed(tr.images)
e_te, _ = emb.embed(te.images)
s, d, _ = eng._scores(None, m.bank, (e_te, grid))
# retune cases: thresholds Python picks for given score lists
cases = []
for far, defects in [(0.05, [0.5, 12, 13, 14] + [9.5, 9.6, 9.7] * 20), (0.1, [0.5, 12, 13, 14] + [9.5, 9.6, 9.7] * 20), (0.05, [])]:
    mm = SkuModel.from_json(m.to_json()); mm.good_scores = list(map(float, range(1, 11))); mm.threshold = 10.0
    mm.max_far = far; mm.defect_scores = defects
    eng._retune(mm); cases.append({"max_far": far, "defects": defects, "goods": mm.good_scores, "threshold": mm.threshold})
out = {"sku": m.to_json(), "dim": emb.dim, "grid": list(grid),
       "bank_dequantised": b64(m.bank.numpy()),
       "train_patches": [b64(x.numpy()) for x in e_tr], "test_patches": [b64(x.numpy()) for x in e_te],
       "test_labels": te.labels.tolist(), "scores": s.tolist(), "passed": (s <= m.threshold).tolist(),
       "heat": [b64((di.flatten() / m.threshold).numpy()) for di in d], "retune_cases": cases}
json.dump(out, open(sys.argv[1], "w"))
print("wrote", sys.argv[1], "threshold", m.threshold, "rows", m.codes.shape[0])
