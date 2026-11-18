"""ImageNet-pretrained ResNet backbones without torchvision (the cluster's torch has no matching torchvision build).

The module and parameter names match torchvision exactly, so the official checkpoints load with strict=True:
  resnet18         https://download.pytorch.org/models/resnet18-f37072fd.pth          (BSD-3 code; ImageNet-trained weights)
  wide_resnet50_2  https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth   (the PatchCore reference backbone)

`forward_features` follows the Vision Engine contract (stage1..3 tokens + hw), with stage1 = layer1 (stride 4),
stage2 = layer2 (stride 8), stage3 = layer3 (stride 16). layer4 and the classifier are never built: anomaly detection
uses only layers 2-3 (PatchCore), and dropping layer4 removes most of the parameters (ResNet-18: 11.7M -> 2.8M).
Weights are looked up in $VE_WEIGHTS, then data/weights/.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

WEIGHTS = {"resnet18": "resnet18-f37072fd.pth", "wide_resnet50_2": "wide_resnet50_2-95faca4d.pth"}


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, c, stride=1, down=None, width=64):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, c, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(c)
        self.relu = nn.ReLU(inplace=True); self.downsample = down

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(y)) + idt)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, cin, c, stride=1, down=None, width=64):
        super().__init__()
        w = int(c * width / 64)
        self.conv1 = nn.Conv2d(cin, w, 1, bias=False); self.bn1 = nn.BatchNorm2d(w)
        self.conv2 = nn.Conv2d(w, w, 3, stride, 1, bias=False); self.bn2 = nn.BatchNorm2d(w)
        self.conv3 = nn.Conv2d(w, c * 4, 1, bias=False); self.bn3 = nn.BatchNorm2d(c * 4)
        self.relu = nn.ReLU(inplace=True); self.downsample = down

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        return self.relu(self.bn3(self.conv3(y)) + idt)


class ResNetFeatures(nn.Module):
    """ResNet stem + layer1..layer3 (no layer4, no fc)."""

    def __init__(self, block, layers, width=64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.inplanes = 64
        self.layer1 = self._make(block, 64, layers[0], 1, width)
        self.layer2 = self._make(block, 128, layers[1], 2, width)
        self.layer3 = self._make(block, 256, layers[2], 2, width)

    def _make(self, block, c, n, stride, width):
        down = None
        if stride != 1 or self.inplanes != c * block.expansion:
            down = nn.Sequential(nn.Conv2d(self.inplanes, c * block.expansion, 1, stride, bias=False),
                                 nn.BatchNorm2d(c * block.expansion))
        mods = [block(self.inplanes, c, stride, down, width)]
        self.inplanes = c * block.expansion
        mods += [block(self.inplanes, c, 1, None, width) for _ in range(1, n)]
        return nn.Sequential(*mods)

    def forward_features(self, x) -> Dict[str, object]:
        y = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        f1 = self.layer1(y); f2 = self.layer2(f1); f3 = self.layer3(f2)
        tok = lambda f: f.flatten(2).transpose(1, 2)
        return {"stage1": tok(f1), "hw1": tuple(f1.shape[-2:]), "stage2": tok(f2), "hw2": tuple(f2.shape[-2:]),
                "stage3": tok(f3), "hw3": tuple(f3.shape[-2:]), "tokens": tok(f3), "pooled": f3.mean((2, 3))}

    def forward(self, x):
        return self.forward_features(x)["pooled"]


def weights_path(name: str) -> Path:
    for root in (os.environ.get("VE_WEIGHTS"), "data/weights"):
        if root and (Path(root) / WEIGHTS[name]).exists():
            return Path(root) / WEIGHTS[name]
    raise FileNotFoundError(f"{WEIGHTS[name]} not found in $VE_WEIGHTS or data/weights/ "
                            f"(download from https://download.pytorch.org/models/{WEIGHTS[name]})")


def build_pretrained(name: str, pretrained: bool = True) -> ResNetFeatures:
    if name == "resnet18":
        m = ResNetFeatures(BasicBlock, [2, 2, 2])
    elif name == "wide_resnet50_2":
        m = ResNetFeatures(Bottleneck, [3, 4, 6], width=128)
    else:
        raise ValueError(name)
    if pretrained:
        sd = torch.load(weights_path(name), map_location="cpu", weights_only=True)   # tensors only, never pickled code
        sd = {k: v for k, v in sd.items() if not k.startswith(("layer4.", "fc."))}
        m.load_state_dict(sd, strict=True)
    return m.eval()
