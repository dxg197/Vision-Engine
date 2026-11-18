"""Export the Inspection Station's frozen feature extractor for on-device use (phones, tablets, glasses).

One ONNX graph does everything except the per-SKU memory search:
    input  "image"    float32 [1, 3, S, S], RGB 0..255 (no client-side normalisation needed)
    output "patches"  float32 [1, h*w, D]   patch features, already neighbourhood-pooled, upsampled, concatenated and
                                            randomly projected exactly as `station.Embedder.embed` does
The client keeps the per-SKU bank (uint8 codes + per-dim lo/scale), does nearest-neighbour distances, max-pools to an
image score and compares with the threshold: a few hundred lines of JS/Swift/Kotlin with no ML runtime of its own.

Files written to out_dir:
    embedder.onnx        fp32 graph
    embedder.int8.onnx   weights+activations int8 (QDQ, calibrated on the provided images) if `calib` is given
    manifest.json        spec, station fingerprint (so SKU files interoperate with the Python station), grid, dims,
                         SHA-256 of every model file, and measured parity vs PyTorch
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IMAGENET_MEAN, IMAGENET_STD
from .model import tokens_to_map
from .station import Embedder


class _EmbedGraph(nn.Module):
    def __init__(self, emb: Embedder):
        super().__init__()
        self.m, self.layers, self.nb = emb.model, emb.layers, emb.nb
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255)
        self.register_buffer("P", emb._P if emb._P is not None else torch.eye(emb.dim))

    def forward(self, image):
        f = self.m.forward_features((image - self.mean) / self.std)
        maps, grid = [], None
        for name in self.layers:
            m = tokens_to_map(f[name], f["hw" + name[-1]])
            if self.nb > 1:
                m = F.avg_pool2d(m, self.nb, 1, self.nb // 2, count_include_pad=False)
            if grid is None:
                grid = m.shape[-2:]
            elif m.shape[-2:] != grid:
                m = F.interpolate(m, size=grid, mode="bilinear", align_corners=False)
            maps.append(m)
        e = torch.cat(maps, 1)
        return e.flatten(2).transpose(1, 2) @ self.P


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@torch.no_grad()
def export(emb: Embedder, out_dir: str, calib: Optional[torch.Tensor] = None, opset: int = 17) -> Dict:
    """calib: optional uint8 (N,3,S,S) good images for int8 calibration and parity checks."""
    import onnxruntime as ort
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    g = _EmbedGraph(emb).eval()
    S = emb.size
    x = torch.rand(1, 3, S, S) * 255
    fp32 = out / "embedder.onnx"
    torch.onnx.export(g, (x,), str(fp32), input_names=["image"], output_names=["patches"], opset_version=opset,
                      dynamo=False)
    sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    imgs = calib.float() if calib is not None else torch.rand(4, 3, S, S) * 255
    ref = torch.cat([emb.embed(i[None].round().to(torch.uint8))[0] for i in imgs[:4]])   # the station's own path
    got = np.concatenate([sess.run(None, {"image": i[None].round().numpy()})[0] for i in imgs[:4]])
    parity = {"fp32_max_abs": float(np.abs(got - ref.numpy()).max()),
              "fp32_rel": float(np.abs(got - ref.numpy()).max() / (np.abs(ref.numpy()).max() + 1e-12))}
    files = {"embedder.onnx": {"sha256": _sha(fp32), "bytes": fp32.stat().st_size}}
    if calib is not None:
        from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process

        class _Reader(CalibrationDataReader):
            def __init__(self):
                self.it = iter([{"image": c[None].float().numpy()} for c in calib])

            def get_next(self):
                return next(self.it, None)

        pre = out / "embedder.pre.onnx"
        quant_pre_process(str(fp32), str(pre))
        q = out / "embedder.int8.onnx"
        quantize_static(str(pre), str(q), _Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
        pre.unlink()
        qs = ort.InferenceSession(str(q), providers=["CPUExecutionProvider"])
        gq = np.concatenate([qs.run(None, {"image": i[None].round().numpy()})[0] for i in imgs[:4]])
        parity["int8_rel"] = float(np.abs(gq - ref.numpy()).max() / (np.abs(ref.numpy()).max() + 1e-12))
        parity["int8_cosine_mean"] = float(np.mean(np.sum(gq * got, -1) / (np.linalg.norm(gq, axis=-1)
                                                                          * np.linalg.norm(got, axis=-1) + 1e-12)))
        files["embedder.int8.onnx"] = {"sha256": _sha(q), "bytes": q.stat().st_size}
    grid = emb.embed(torch.zeros(1, 3, S, S, dtype=torch.uint8))[1]
    man = {"format": "ve-mobile-embedder/1", "spec": emb.spec, "fingerprint": emb.fingerprint, "size": S,
           "grid": list(grid), "dim": emb.dim, "input": "image float32 [1,3,S,S] RGB 0..255",
           "output": "patches float32 [1,h*w,D]", "files": files, "parity": parity}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man
