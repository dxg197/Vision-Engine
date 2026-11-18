"""Matched baselines. Not optional: every PE-GADTRN claim is a claim RELATIVE to these.

CompactCNN is verbatim from the v43 notebook (cnn_w64 = 222,922 params, cnn_w96 = 487,978;
asserted in tests). It exposes `forward_features` with the same keys as PEGADTRNVision so the
anomaly / few-shot / ant layers can run on either backbone unchanged — the comparison then
differs ONLY in the backbone.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, stride=1, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SepConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, drop=0.0):
        super().__init__()
        self.dw = ConvBNAct(in_ch, in_ch, 3, stride, groups=in_ch)
        self.pw = ConvBNAct(in_ch, out_ch, 1, 1)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.pw(self.dw(x)))


class CompactCNN(nn.Module):
    def __init__(self, width=64, num_classes=10, drop=0.05, in_chans=3):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            ConvBNAct(in_chans, w), SepConvBlock(w, w, 1, drop), SepConvBlock(w, 2 * w, 2, drop),
            SepConvBlock(2 * w, 2 * w, 1, drop), SepConvBlock(2 * w, 3 * w, 2, drop),
            SepConvBlock(3 * w, 3 * w, 1, drop), SepConvBlock(3 * w, 4 * w, 2, drop),
            SepConvBlock(4 * w, 4 * w, 1, drop))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop),
                                  nn.Linear(4 * w, num_classes))
        self.feature_dims = (2 * w, 3 * w, 4 * w)

    def forward(self, x):
        return self.head(self.net(x))

    def forward_features(self, x) -> Dict[str, object]:
        n = self.net
        y = n[1](n[0](x))
        f1 = n[3](n[2](y))            # stride 2  (matches PE-GADTRN stage1 lattice)
        f2 = n[5](n[4](f1))           # stride 4
        f3 = n[7](n[6](f2))           # stride 8
        tok = lambda f: f.flatten(2).transpose(1, 2)
        pooled = f3.mean((2, 3))
        return {"stage1": tok(f1), "hw1": tuple(f1.shape[-2:]), "stage2": tok(f2), "hw2": tuple(f2.shape[-2:]),
                "stage3": tok(f3), "hw3": tuple(f3.shape[-2:]), "tokens": tok(f3), "pooled": pooled}


class _ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.sc = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                   if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        return torch.relu(self.sc(x) + self.b2(self.c2(torch.relu(self.b1(self.c1(x))))))


class ResNet8(nn.Module):
    """MLPerf Tiny image-classification reference (CIFAR-10, 'ResNet-8' / tinyMLPerf IC): conv16 then three basic residual
    blocks (16, 32/s2, 64/s2), global pool, dense. ~78k parameters. The industry-standard microcontroller comparator."""

    def __init__(self, num_classes=10, in_chans=3, width=16):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(in_chans, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.l1, self.l2, self.l3 = _ResBlock(w, w, 1), _ResBlock(w, 2 * w, 2), _ResBlock(2 * w, 4 * w, 2)
        self.head = nn.Linear(4 * w, num_classes)
        self.feature_dims = (w, 2 * w, 4 * w)

    def forward_features(self, x) -> Dict[str, object]:
        f1 = self.l1(self.stem(x)); f2 = self.l2(f1); f3 = self.l3(f2)
        tok = lambda f: f.flatten(2).transpose(1, 2)
        return {"stage1": tok(f1), "hw1": tuple(f1.shape[-2:]), "stage2": tok(f2), "hw2": tuple(f2.shape[-2:]),
                "stage3": tok(f3), "hw3": tuple(f3.shape[-2:]), "tokens": tok(f3), "pooled": f3.mean((2, 3))}

    def forward(self, x):
        return self.head(self.forward_features(x)["pooled"])


BASELINES = {"cnn_w64": dict(width=64, drop=0.05), "cnn_w96": dict(width=96, drop=0.06)}


def build_baseline(name: str = "cnn_w64", **kw) -> nn.Module:
    """cnn_w64 / cnn_w96 (v43, verbatim); cnn_w<N> = the same CompactCNN at any width (size-frontier control);
    resnet8 = MLPerf Tiny reference."""
    if name == "resnet8":
        return ResNet8(**{k: v for k, v in kw.items() if k in ("num_classes", "in_chans")})
    cfg = dict(BASELINES.get(name) or dict(width=int(name.split("_w")[1]), drop=0.05)); cfg.update(kw)
    return CompactCNN(**cfg)
