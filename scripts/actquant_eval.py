"""Evaluate trained CIFAR checkpoints with b-bit activations (RAM gate 4). Usage:
python scripts/actquant_eval.py --ckpts runs/cifar40 --models cnn_w8 pure_s --seeds 11 17 --out runs/actquant.json"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_engine.actquant import ActQuant, _quantisable, calibrate, edge_layers
from vision_engine.cli import _backbone
from vision_engine.data import load_cifar10, normalize
from vision_engine.footprint import peak_activation_values
from vision_engine.train import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--ckpts", default="runs/cifar40"); ap.add_argument("--data", default="data")
ap.add_argument("--models", nargs="+"); ap.add_argument("--seeds", nargs="+", type=int, default=[11])
ap.add_argument("--bits", nargs="+", type=int, default=[8, 6, 5, 4, 3]); ap.add_argument("--n-calib", type=int, default=2000)
ap.add_argument("--edge8", action="store_true", help="also run with first/last layers held at 8 bits")
ap.add_argument("--out", default="runs/actquant.json"); ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)
xtr, ytr, xte, yte = load_cifar10(a.data)
g = torch.Generator().manual_seed(0)
xcal = normalize(xtr[torch.randperm(len(ytr), generator=g)[:a.n_calib]])
dev = torch.device("cpu")
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for name in a.models:
    for s in a.seeds:
        ck = f"{a.ckpts}/{name}_seed{s}.pt"
        if not os.path.exists(ck):
            print("missing", ck); continue
        m = _backbone(name, 32); m.load_state_dict(torch.load(ck, map_location="cpu"), strict=True); m.eval()
        nq = len(_quantisable(m, xcal[:7]))
        r = calibrate(m, xcal, bits_list=a.bits)
        row = {"model": name, "seed": s, "n_quantised_tensors": nq, "peak_act_values": peak_activation_values(m),
               "fp32": evaluate(m, xte, yte, dev)["acc"]}
        for b in a.bits:
            with ActQuant(m, r[b], b):
                row[f"a{b}"] = evaluate(m, xte, yte, dev)["acc"]
        if a.edge8:
            edge = set(edge_layers(m, xcal[:7])); row["edge_layers"] = sorted(edge)
            if 8 not in r:
                r.update(calibrate(m, xcal, bits_list=[8]))
            for b in a.bits:
                rng = {n: (r[8][n] if n in edge else r[b][n]) for n in r[b]}
                with ActQuant(m, rng, {n: (8 if n in edge else b) for n in rng}):
                    row[f"a{b}_e8"] = evaluate(m, xte, yte, dev)["acc"]
        print(json.dumps(row), flush=True)
        res[f"{name}_seed{s}"] = row
        json.dump(res, open(a.out, "w"), indent=1)
