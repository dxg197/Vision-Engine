"""Command line: python -m vision_engine.cli <command> ...

  cifar      train PE-GADTRN and/or the matched CNN on CIFAR-10 (v43 reproduction harness)
  inspect    anomaly detection + localisation benchmark (MVTec AD / AD 2 folder, or --synthetic)
  fewshot    closed-form vs prototype few-shot accuracy on a frozen backbone
  export     export a checkpoint to a torch-free .npz and verify parity
  footprint  parameter / MAC / byte accounting for every preset and baseline
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def _backbone(kind: str, img_size: int, in_chans: int = 3, num_classes: int = 10, ckpt: str = None):
    from .baselines import build_baseline
    from .model import build_model
    if kind.startswith(("pe44_", "cnn_ns_", "cnn_lw_")):   # v44 RAM-first stems + narrow-stem CNN control
        from .v44 import build_v44                              # (before the cnn branch: cnn_ns_w20 is NOT cnn_w20)
        m = build_v44(kind, img_size=img_size, in_chans=in_chans, num_classes=num_classes)
    elif kind.startswith("cnn") or kind == "resnet8":
        m = build_baseline(kind, in_chans=in_chans, num_classes=num_classes)
    elif kind.startswith("pure_"):                      # pure DTRN: pure_s, pure_l, pure_s_coord
        from .pure import build_pure
        parts = kind.split("_")[1:]
        m = build_pure(parts[0], in_chans=in_chans, num_classes=num_classes,
                       dissipation="coord" if "coord" in parts else None,
                       rot_param="R" if "R" in parts else None,
                       attn_every=2 if ("attn" in parts or "attnd" in parts) else None,
                       attn_dense=True if "attnd" in parts else None)
    else:
        norot = kind.endswith("_norot")                 # mandatory ablation arm: givens_rounds=0
        rope = kind.endswith("_rope")                   # learned PE -> parameter-free 2-D RoPE
        preset = kind.replace("pe_gadtrn_", "").replace("_norot", "").replace("_rope", "")
        m = build_model(preset, img_size=img_size, in_chans=in_chans, num_classes=num_classes,
                        pos_grid=16 if img_size > 32 else None, givens_rounds=0 if norot else None,
                        pos_mode="rope" if rope else None)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        if "pos.0" in sd and hasattr(m, "pos") and sd["pos.0"].shape != m.pos[0].shape:
            from .model import _interp_pos
            for i in range(3):                       # adapt a 32px checkpoint to img_size
                src = int(sd[f"pos.{i}"].shape[1] ** 0.5)
                sd[f"pos.{i}"] = _interp_pos(sd[f"pos.{i}"], (src, src), m.pos_hw[i])
        is_head = lambda k: k.startswith("head.") or k == "logit_scale"
        sd = {k: v for k, v in sd.items() if not is_head(k)}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert all(is_head(k) for k in missing) and not unexpected, (missing, unexpected)
    return m


def _filter_classes(x, y, classes):
    """Keep only `classes`, remapped to 0..k-1 in the given order."""
    if not classes:
        return x, y
    lut = torch.full((int(y.max()) + 1,), -1, dtype=torch.long)
    lut[torch.tensor(classes)] = torch.arange(len(classes))
    keep = lut[y] >= 0
    return x[keep], lut[y[keep]]


def cmd_cifar(a):
    from .data import load_cifar10
    from .train import train_classifier
    xtr, ytr, xte, yte = load_cifar10(a.data)
    xtr, ytr = _filter_classes(xtr, ytr, a.classes)
    xte, yte = _filter_classes(xte, yte, a.classes)
    results = []
    for kind in a.models:
        for seed in a.seeds:
            torch.manual_seed(seed)
            m = _backbone(kind, 32, num_classes=len(a.classes) if a.classes else 10)
            r = train_classifier(m, xtr, ytr, xte, yte, epochs=a.epochs, batch_size=a.batch_size, seed=seed,
                                 device=a.device, out_dir=a.out, name=kind, max_train=a.max_train)
            r.pop("model"); r.pop("history")
            results.append(r)
    _summ(results, ["name", "params", "seed", "epochs", "n_train", "best_acc", "train_seconds"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"cifar_summary_{int(time.time())}.json").write_text(json.dumps(results, indent=2))


def cmd_inspect(a):
    from .anomaly import DefectSegmenter, PatchMemoryDetector, pick_device, train_segmenter
    from .data import IMAGENET_MEAN, IMAGENET_STD, load_mvtec, normalize, synthetic_texture_dataset
    from .footprint import system_footprint
    from .metrics import anomaly_report
    if a.synthetic:
        tr, te = synthetic_texture_dataset(a.max_train or 40, 30, 30, a.size, seed=a.seed)
        name = "synthetic"
    else:
        tr, te = load_mvtec(a.data, a.category, a.size, max_train=a.max_train, seed=a.seed)
        name = a.category
    norm = lambda x: normalize(x, IMAGENET_MEAN, IMAGENET_STD)
    xtr, xte = norm(tr.images), norm(te.images)
    labels, masks = te.labels.numpy(), te.masks.numpy()
    dev = pick_device(a.device)
    rows = []
    for kind in a.backbones:
        for method in a.methods:
            torch.manual_seed(a.seed)
            t0 = time.perf_counter()
            bb = _backbone(kind, a.size, ckpt=a.ckpt if not (kind.startswith("cnn") or kind == "resnet8") else a.cnn_ckpt)
            if method == "memory":
                det = PatchMemoryDetector(bb, layers=tuple(a.layers), coreset_ratio=a.coreset, device=a.device).fit(xtr)
                s, m = det.predict(xte)
                fp = system_footprint(bb, (1, 3, a.size, a.size), memory_bank_values=det.memory.numel(), name=kind)
            else:
                seg = DefectSegmenter(bb)
                train_segmenter(seg, xtr, steps=a.steps, batch_size=a.batch_size, device=a.device, seed=a.seed,
                                log_every=max(1, a.steps // 5))
                s, m = seg.predict(xte)
                head = sum(p.numel() for n, p in seg.named_parameters() if not n.startswith("backbone."))
                fp = system_footprint(bb.to(dev), (1, 3, a.size, a.size), extra_params=head, name=kind)
            rep = anomaly_report(s, labels, m, masks)
            row = {"data": name, "n_train": len(tr), "backbone": kind, "method": method,
                   **{k: round(v, 4) for k, v in rep.items()}, "total_mb_fp32": fp["total_mb_fp32"],
                   "backbone_params": fp["backbone_params"], "gmacs": round(fp["macs_per_image"] / 1e9, 4),
                   "seconds": round(time.perf_counter() - t0, 1)}
            rows.append(row)
            print(json.dumps(row))
    _summ(rows, ["backbone", "method", "image_auroc", "pixel_auroc", "aupro_0.3", "total_mb_fp32", "seconds"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"inspect_{name}_{int(time.time())}.json").write_text(json.dumps(rows, indent=2))


def cmd_fewshot(a):
    from .data import load_cifar10, normalize
    from .fewshot import few_shot_episode
    xtr, ytr, xte, yte = load_cifar10(a.data)
    xtr, ytr = _filter_classes(xtr, ytr, a.classes)      # e.g. classes UNSEEN by the backbone
    xte, yte = _filter_classes(xte, yte, a.classes)
    g = torch.Generator().manual_seed(0)
    sel = torch.randperm(len(yte), generator=g)[:a.n_test]
    xte, yte = xte[sel], yte[sel]
    bb = _backbone(a.backbone, 32, ckpt=a.ckpt).eval()
    # classes held out from backbone training are the honest test; with a CIFAR-trained backbone
    # we report on CIFAR test images, which measures readout efficiency, not novel-class transfer.
    xte_n = normalize(xte); yte_s = yte.numpy()
    xtr_n = normalize(xtr)
    rows = [few_shot_episode(bb, xtr_n, ytr.numpy(), xte_n, yte_s, k, seed=s)
            for k in a.shots for s in range(a.episodes)]
    summary = []
    for k in a.shots:
        r = [x for x in rows if x["shots"] == k]
        cf, pr = [x["closed_form_acc"] for x in r], [x["prototype_acc"] for x in r]
        summary.append({"backbone": a.backbone, "ckpt": a.ckpt, "classes": a.classes, "shots": k,
                        "closed_form_mean": float(np.mean(cf)), "closed_form_std": float(np.std(cf)),
                        "prototype_mean": float(np.mean(pr)), "prototype_std": float(np.std(pr)),
                        "episodes": len(r)})
        print(f"{k:3d}-shot  closed-form {np.mean(cf):.4f}±{np.std(cf):.4f}  "
              f"prototype {np.mean(pr):.4f}±{np.std(pr):.4f}  ({len(r)} episodes)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(summary, indent=2))


def cmd_export(a):
    from .export import export_npz, verify_parity
    m = _backbone(a.backbone, a.size, num_classes=a.num_classes)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=True)
    info = export_npz(m.eval(), a.out, img_size=a.size)
    par = verify_parity(m, a.out)
    print(json.dumps({"bytes": info["bytes"], "n_values": info["n_values"], **par}, indent=2))
    if not par["passed"]:
        raise SystemExit("PARITY FAILED — do not deploy this export")


def cmd_footprint(a):
    from .baselines import build_baseline
    from .footprint import system_footprint
    from .model import build_model
    rows = []
    for size in a.sizes:
        for p in ("xs", "s", "m"):
            m = build_model(p, img_size=size, pos_grid=16)
            rows.append({"size": size, **system_footprint(m, (1, 3, size, size), name=f"pe_gadtrn_{p}")})
        for b in ("cnn_w64", "cnn_w96"):
            rows.append({"size": size, **system_footprint(build_baseline(b), (1, 3, size, size), name=b)})
    _summ(rows, ["size", "name", "backbone_params", "rotation_params", "total_mb_fp32", "macs_per_image"])


def _summ(rows, cols):
    w = {c: max(len(c), *(len(_f(r.get(c))) for r in rows)) for c in cols}
    print("\n" + "  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("  ".join(_f(r.get(c)).ljust(w[c]) for c in cols))


def _f(v):
    return f"{v:.4f}" if isinstance(v, float) else (f"{v:,}" if isinstance(v, int) else str(v))


def cmd_station(a):
    from .station import Embedder, Station
    st = Station(a.root, Embedder(a.backbone, size=a.size, proj_dim=a.proj_dim or None, ckpt=a.ckpt))
    imgs = sorted(str(p) for x in a.images for p in (Path(x).rglob("*") if Path(x).is_dir() else [Path(x)])
                  if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
    if a.action == "serve":
        from .station_server import serve
        if a.sku:
            st.changeover(a.sku)
        return serve(st, a.host, a.port)
    if a.action == "list":
        return _summ(st.table(), ["sku", "version", "n_enrolled", "bank_rows", "kb", "threshold", "n_marked_ok", "n_marked_defect"])
    if a.action == "export":
        return print(json.dumps(st.export_bundle(a.bundle, a.skus or None), indent=1))
    if a.action == "import":
        return print("imported:", st.import_bundle(a.bundle))
    if a.action == "enroll":
        m = st.enroll(a.sku, imgs, bank_budget=a.budget)
        return print(json.dumps(m.summary()))
    st.changeover(a.sku)
    if a.action == "inspect":
        for p, v in zip(imgs, st.inspect(imgs)):
            print(f"{'PASS' if v.passed else 'FAIL'}  {v.ratio:6.3f}  {p}")
    elif a.action == "ok":
        print(json.dumps(st.mark_ok(imgs)))
    elif a.action == "defect":
        print(json.dumps(st.mark_defect(imgs)))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vision_engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cifar"); c.add_argument("--data", default="data"); c.add_argument("--out", default="runs/cifar")
    c.add_argument("--models", nargs="+", default=["pe_gadtrn_s", "cnn_w64"]); c.add_argument("--seeds", nargs="+", type=int, default=[11])
    c.add_argument("--epochs", type=int, default=30); c.add_argument("--batch-size", type=int, default=256)
    c.add_argument("--max-train", type=int); c.add_argument("--device")
    c.add_argument("--classes", nargs="+", type=int, help="train on a class subset (remapped)"); c.set_defaults(fn=cmd_cifar)
    i = sub.add_parser("inspect"); i.add_argument("--data", default="data/mvtec_ad_2"); i.add_argument("--category", default="sheet_metal")
    i.add_argument("--synthetic", action="store_true"); i.add_argument("--size", type=int, default=256)
    i.add_argument("--max-train", type=int); i.add_argument("--backbones", nargs="+", default=["pe_gadtrn_s", "cnn_w64"])
    i.add_argument("--methods", nargs="+", default=["segmenter", "memory"]); i.add_argument("--layers", nargs="+", default=["stage1", "stage2"])
    i.add_argument("--coreset", type=float, default=0.1); i.add_argument("--steps", type=int, default=1500)
    i.add_argument("--batch-size", type=int, default=16); i.add_argument("--ckpt"); i.add_argument("--cnn-ckpt")
    i.add_argument("--seed", type=int, default=0); i.add_argument("--device"); i.add_argument("--out", default="runs/inspect")
    i.set_defaults(fn=cmd_inspect)
    f = sub.add_parser("fewshot"); f.add_argument("--data", default="data"); f.add_argument("--backbone", default="pe_gadtrn_s")
    f.add_argument("--ckpt", required=True); f.add_argument("--shots", nargs="+", type=int, default=[1, 5, 10, 20])
    f.add_argument("--episodes", type=int, default=5); f.add_argument("--n-test", type=int, default=2000)
    f.add_argument("--classes", nargs="+", type=int); f.add_argument("--out"); f.set_defaults(fn=cmd_fewshot)
    e = sub.add_parser("export"); e.add_argument("--ckpt", required=True); e.add_argument("--out", required=True)
    e.add_argument("--backbone", default="pe_gadtrn_s"); e.add_argument("--size", type=int, default=32)
    e.add_argument("--num-classes", type=int, default=10); e.set_defaults(fn=cmd_export)
    p = sub.add_parser("footprint"); p.add_argument("--sizes", nargs="+", type=int, default=[32, 256]); p.set_defaults(fn=cmd_footprint)
    s = sub.add_parser("station", help="per-SKU anomaly screening: enroll | inspect | ok | defect | list | export | import | serve")
    s.add_argument("action", choices=["enroll", "inspect", "ok", "defect", "list", "export", "import", "serve"])
    s.add_argument("images", nargs="*", default=[], help="image files or folders")
    s.add_argument("--root", default="stations/default"); s.add_argument("--sku"); s.add_argument("--skus", nargs="*")
    s.add_argument("--backbone", default="resnet18_in"); s.add_argument("--ckpt"); s.add_argument("--size", type=int, default=256)
    s.add_argument("--proj-dim", type=int, default=128); s.add_argument("--budget", type=int, default=1000)
    s.add_argument("--bundle", default="bundle.zip"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8765)
    s.set_defaults(fn=cmd_station)
    ap.add_argument("--threads", type=int, help="cap torch CPU threads (shared machines)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    a.fn(a)


if __name__ == "__main__":
    main()
