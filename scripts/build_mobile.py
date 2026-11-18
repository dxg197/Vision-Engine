"""Build the mobile app's model files: export the station backbone to ONNX (fp32 + calibrated int8) into mobile/models.
Heavy-ish (int8 calibration); run on the cluster:
  python scripts/build_mobile.py --backbone resnet18_in --size 256 --calib-visa data/visa --out mobile/models"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_engine.mobile_export import export
from vision_engine.station import Embedder

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="resnet18_in"); ap.add_argument("--size", type=int, default=256)
ap.add_argument("--proj-dim", type=int, default=128); ap.add_argument("--calib-visa", default="data/visa")
ap.add_argument("--out", default="mobile/models")
a = ap.parse_args()
from vision_engine.data import load_visa
cats = ["candle", "cashew", "pcb1", "fryum", "capsules", "macaroni1", "pcb3", "chewinggum"]
cal = torch.cat([load_visa(a.calib_visa, c, a.size, max_train=4, seed=1)[0].images for c in cats])
man = export(Embedder(a.backbone, size=a.size, proj_dim=a.proj_dim), a.out, calib=cal)
os.remove(os.path.join(a.out, "embedder.onnx.data")) if os.path.exists(os.path.join(a.out, "embedder.onnx.data")) else None
print(json.dumps({k: man[k] for k in ("fingerprint", "grid", "dim", "parity", "files")}, indent=1))
print("Remember: bump VERSION in mobile/sw.js so installed apps pick up the new model.")
