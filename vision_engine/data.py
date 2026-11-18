"""Datasets with no torchvision dependency: CIFAR-10, MVTec AD / AD 2, generic image folders.

Augmentation runs on-device on whole batches (`gpu_augment`) so it works the same on CUDA, MPS
and CPU. If torchvision IS installed, `train_classifier(..., autoaugment=True)` is still not
used — the v43 recipe included AutoAugment; our default recipe omits it and says so in the run
record (`recipe_deviations`), so a number from here is never silently compared against v43.
"""
from __future__ import annotations

import os
import pickle
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ------------------------------------------------------------------------------- CIFAR-10 ----
def load_cifar10(root: str = "data") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (xtr uint8 [50000,3,32,32], ytr, xte, yte). Downloads ~170 MB once."""
    root = Path(root)
    d = root / "cifar-10-batches-py"
    if not d.exists():
        root.mkdir(parents=True, exist_ok=True)
        tgz = root / "cifar-10-python.tar.gz"
        if not tgz.exists():
            print(f"downloading CIFAR-10 -> {tgz}")
            urllib.request.urlretrieve(CIFAR_URL, tgz)
        with tarfile.open(tgz) as t:
            members = [m for m in t.getmembers() if m.name.startswith("cifar-10-batches-py/")
                       and ".." not in m.name and not m.issym() and not m.islnk()]
            t.extractall(root, members=members)

    def read(names):
        xs, ys = [], []
        for n in names:
            with open(d / n, "rb") as f:
                b = pickle.load(f, encoding="bytes")
            xs.append(b[b"data"]); ys += b[b"labels"]
        x = torch.from_numpy(np.concatenate(xs).reshape(-1, 3, 32, 32))
        return x, torch.tensor(ys, dtype=torch.long)

    xtr, ytr = read([f"data_batch_{i}" for i in range(1, 6)])
    xte, yte = read(["test_batch"])
    return xtr, ytr, xte, yte


def normalize(x_uint8: torch.Tensor, mean=CIFAR10_MEAN, std=CIFAR10_STD) -> torch.Tensor:
    x = x_uint8.float() / 255.0
    m = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    return (x - m) / s


def gpu_augment(x: torch.Tensor, pad: int = 4, flip: bool = True, erase_p: float = 0.25,
                erase_scale=(0.02, 0.18), generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Random crop (reflect-free zero pad), horizontal flip, random erasing — batched, on-device."""
    B, C, H, W = x.shape
    dev = x.device
    if pad:
        xp = F.pad(x, (pad, pad, pad, pad))
        ox = torch.randint(0, 2 * pad + 1, (B,), device=dev)
        oy = torch.randint(0, 2 * pad + 1, (B,), device=dev)
        rows = (oy.view(B, 1) + torch.arange(H, device=dev).view(1, H))            # B,H
        cols = (ox.view(B, 1) + torch.arange(W, device=dev).view(1, W))            # B,W
        bidx = torch.arange(B, device=dev).view(B, 1, 1)
        x = xp.permute(0, 2, 3, 1)[bidx, rows.view(B, H, 1), cols.view(B, 1, W)].permute(0, 3, 1, 2)
    if flip:
        m = torch.rand(B, device=dev) < 0.5
        x = torch.where(m.view(B, 1, 1, 1), x.flip(-1), x)
    if erase_p > 0:
        area = torch.empty(B, device=dev).uniform_(*erase_scale) * H * W
        ratio = torch.exp(torch.empty(B, device=dev).uniform_(np.log(0.3), np.log(3.3)))
        eh = (area * ratio).sqrt().clamp(1, H).long()
        ew = (area / ratio).sqrt().clamp(1, W).long()
        y0 = (torch.rand(B, device=dev) * (H - eh + 1)).long()
        x0 = (torch.rand(B, device=dev) * (W - ew + 1)).long()
        yy = torch.arange(H, device=dev).view(1, H, 1)
        xx = torch.arange(W, device=dev).view(1, 1, W)
        box = ((yy >= y0.view(B, 1, 1)) & (yy < (y0 + eh).view(B, 1, 1)) &
               (xx >= x0.view(B, 1, 1)) & (xx < (x0 + ew).view(B, 1, 1)))
        box = box & (torch.rand(B, device=dev) < erase_p).view(B, 1, 1)
        x = torch.where(box.unsqueeze(1), torch.randn_like(x), x)
    return x


def batches(n: int, bs: int, shuffle: bool, drop_last: bool, seed: int = 0) -> Iterator[torch.Tensor]:
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed)) if shuffle else torch.arange(n)
    stop = (n // bs) * bs if drop_last else n
    for i in range(0, stop, bs):
        yield idx[i:i + bs]


# ---------------------------------------------------------------------------- image files ----
MAX_IMAGE_FILE_BYTES = 64 * 2 ** 20
MAX_IMAGE_PIXELS = 50_000_000       # decompression-bomb guard (PIL raises above this)


def read_image(path, size: Optional[int] = None, gray: bool = False) -> torch.Tensor:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    if os.path.getsize(path) > MAX_IMAGE_FILE_BYTES:
        raise ValueError(f"{path}: image file larger than {MAX_IMAGE_FILE_BYTES >> 20} MB")
    im = Image.open(path)
    im = im.convert("L" if gray else "RGB")
    if size:
        im = im.resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.uint8)
    a = a[None] if a.ndim == 2 else a.transpose(2, 0, 1)
    return torch.from_numpy(a.copy())


def read_mask(path, size: Optional[int] = None) -> torch.Tensor:
    from PIL import Image
    im = Image.open(path).convert("L")
    if size:
        im = im.resize((size, size), Image.NEAREST)
    return torch.from_numpy((np.asarray(im) > 127).astype(np.uint8))


def _imgs(d: Path) -> List[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT) if d.exists() else []


@dataclass
class InspectionSplit:
    """Uniform container for anomaly-detection data.

    images uint8 (N,C,S,S); labels 0=good 1=defect; masks uint8 (N,S,S) (zeros if unknown);
    defect_types per image; paths for traceability.
    """
    images: torch.Tensor
    labels: torch.Tensor
    masks: torch.Tensor
    defect_types: List[str]
    paths: List[str]

    def __len__(self):
        return len(self.labels)


def _stack(items, size, gray):
    imgs, labels, masks, types, paths = [], [], [], [], []
    for p, lab, mpath, t in items:
        imgs.append(read_image(p, size, gray))
        labels.append(lab)
        masks.append(read_mask(mpath, size) if mpath and Path(mpath).exists()
                     else torch.zeros(size, size, dtype=torch.uint8))
        types.append(t); paths.append(str(p))
    return InspectionSplit(torch.stack(imgs), torch.tensor(labels), torch.stack(masks), types, paths)


def load_mvtec(root: str, category: str, size: int = 256, gray: bool = False,
               max_train: Optional[int] = None, seed: int = 0) -> Tuple[InspectionSplit, InspectionSplit]:
    """MVTec AD (category/train/good, test/<type>, ground_truth/<type>/<n>_mask.png) and
    MVTec AD 2 (train/good, test_public/{good,bad}, test_public/ground_truth/bad/<n>_mask.png).

    `max_train` subsamples normal training images (few-shot protocol), seeded.
    MVTec data must be downloaded by the user (licence: CC BY-NC-SA 4.0 — research only;
    commercial benchmarking claims need a separate licence check).
    """
    c = Path(root) / category
    train_paths = _imgs(c / "train" / "good")
    if max_train:
        g = np.random.default_rng(seed)
        train_paths = [train_paths[i] for i in sorted(g.choice(len(train_paths), min(max_train, len(train_paths)), replace=False))]
    train = _stack([(p, 0, None, "good") for p in train_paths], size, gray)
    items = []
    if (c / "test_public").exists():                                    # MVTec AD 2
        for p in _imgs(c / "test_public" / "good"):
            items.append((p, 0, None, "good"))
        for p in _imgs(c / "test_public" / "bad"):
            m = c / "test_public" / "ground_truth" / "bad" / f"{p.stem}_mask.png"
            items.append((p, 1, m, "bad"))
    else:                                                               # MVTec AD
        for t in sorted(x.name for x in (c / "test").iterdir() if x.is_dir()):
            for p in _imgs(c / "test" / t):
                m = c / "ground_truth" / t / f"{p.stem}_mask.png"
                items.append((p, int(t != "good"), None if t == "good" else m, t))
    return train, _stack(items, size, gray)


def load_image_folder(root: str, size: int = 64, gray: bool = False):
    """root/<class_name>/*.png -> (uint8 images, labels, class_names). For customer few-shot data."""
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    xs, ys = [], []
    for i, c in enumerate(classes):
        for p in _imgs(root / c):
            xs.append(read_image(p, size, gray)); ys.append(i)
    return torch.stack(xs), torch.tensor(ys), classes


# ------------------------------------------------------------- synthetic inspection data ----
def synthetic_texture_dataset(n_train=40, n_test_good=20, n_test_bad=20, size=64, seed=0
                              ) -> Tuple[InspectionSplit, InspectionSplit]:
    """A self-contained surrogate for smoke tests and CI: oriented sinusoidal 'machined surface'
    texture with lighting variation; defects are scratches and blobs with exact masks.

    NOT a benchmark. It only proves the pipeline runs and localises a planted defect.
    """
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(size).float(), torch.arange(size).float(), indexing="ij")

    def good():
        th = 0.6 + 0.1 * torch.randn(1, generator=g)
        f = 0.35 + 0.03 * torch.randn(1, generator=g)
        ph = torch.rand(1, generator=g) * 6.28
        base = 0.5 + 0.25 * torch.sin(f * (xx * torch.cos(th) + yy * torch.sin(th)) + ph)
        light = 0.85 + 0.3 * torch.rand(1, generator=g)
        img = (base * light + 0.03 * torch.randn(size, size, generator=g)).clamp(0, 1)
        return img.expand(3, -1, -1).clone()

    def bad():
        img = good(); m = torch.zeros(size, size)
        if torch.rand(1, generator=g) < 0.5:          # scratch
            x0, y0 = (torch.rand(2, generator=g) * size * 0.6 + size * 0.2).tolist()
            ang = float(torch.rand(1, generator=g) * 3.14)
            L = size * (0.2 + 0.2 * float(torch.rand(1, generator=g)))
            d = ((xx - x0) * np.sin(ang) - (yy - y0) * np.cos(ang)).abs()
            t = (xx - x0) * np.cos(ang) + (yy - y0) * np.sin(ang)
            m = ((d < 1.2) & (t.abs() < L / 2)).float()
        else:                                          # blob / stain
            cx, cy = (torch.rand(2, generator=g) * size * 0.6 + size * 0.2).tolist()
            r = size * (0.05 + 0.06 * float(torch.rand(1, generator=g)))
            m = (((xx - cx) ** 2 + (yy - cy) ** 2) < r * r).float()
        val = 0.05 if torch.rand(1, generator=g) < 0.5 else 0.95
        img = img * (1 - m) + val * m
        return img, m

    def pack(imgs, labels, masks):
        x = (torch.stack(imgs) * 255).round().to(torch.uint8)
        return InspectionSplit(x, torch.tensor(labels), torch.stack(masks).to(torch.uint8),
                               ["good" if l == 0 else "defect" for l in labels], [""] * len(labels))

    tr = [good() for _ in range(n_train)]
    train = pack(tr, [0] * n_train, [torch.zeros(size, size)] * n_train)
    te_g = [good() for _ in range(n_test_good)]
    te_b = [bad() for _ in range(n_test_bad)]
    test = pack(te_g + [b[0] for b in te_b], [0] * n_test_good + [1] * n_test_bad,
                [torch.zeros(size, size)] * n_test_good + [b[1] for b in te_b])
    return train, test


def load_visa(root: str, category: str, size: int = 256, max_train: Optional[int] = None, seed: int = 0,
              max_test: Optional[int] = None) -> Tuple[InspectionSplit, InspectionSplit]:
    """VisA (Zou et al. 2022, CC BY 4.0, so usable for commercial benchmarking), standard 1-class split
    split_csv/1cls.csv: object,split,label,image,mask. VisA masks are 0/1 PNGs (not 0/255), so they are thresholded
    at > 0 here. `max_train` subsamples good training images (few-shot protocol); `max_test` takes a seeded, label-balanced
    subset of the test split for quick runs."""
    import csv
    from PIL import Image
    root = Path(root)
    rows = [r for r in csv.DictReader(open(root / "split_csv" / "1cls.csv")) if r["object"] == category]
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    g = np.random.default_rng(seed)
    if max_train:
        tr = [tr[i] for i in sorted(g.choice(len(tr), min(max_train, len(tr)), replace=False))]
    if max_test:
        keep = []
        for lab in ("normal", "anomaly"):
            sub = [r for r in te if r["label"] == lab]
            keep += [sub[i] for i in sorted(g.choice(len(sub), min(max_test // 2, len(sub)), replace=False))]
        te = keep

    def mask(r):
        if not r["mask"]:
            return torch.zeros(size, size, dtype=torch.uint8)
        im = Image.open(root / r["mask"]).convert("L").resize((size, size), Image.NEAREST)
        return torch.from_numpy((np.asarray(im) > 0).astype(np.uint8))

    def split(rs):
        return InspectionSplit(torch.stack([read_image(root / r["image"], size) for r in rs]),
                               torch.tensor([int(r["label"] == "anomaly") for r in rs]),
                               torch.stack([mask(r) for r in rs]), [r["label"] for r in rs], [r["image"] for r in rs])
    return split(tr), split(te)
