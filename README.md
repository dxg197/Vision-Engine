# PE-GADTRN Vision Engine

Compact, offline, locally-trainable visual inspection built on the **exact** PE-GADTRN image
architecture from the DTRN v43 preprint. Product A of the DTRN commercialisation plan. It is also
designed as an independently trainable vision ant for Ant Farm.

Copyright © 2026 Generative Genius LLC. Patent pending.

See **[DESIGN.md](DESIGN.md)** for provenance, architecture, the decisive MVTec AD 2 experiment,
Ant Farm integration and honest caveats.

```bash
pip install torch numpy scipy pillow pytest
python -m pytest -q tests                         # 27 checks; each pass-case has a planted fail-case

python -m vision_engine.cli footprint             # params / MB / MACs, every preset + baseline
python -m vision_engine.cli cifar --models pe_gadtrn_s cnn_w64 pe_gadtrn_s_norot --epochs 40
python -m vision_engine.cli inspect --synthetic --size 64             # pipeline smoke test
python -m vision_engine.cli inspect --data data/mvtec_ad_2 --category sheet_metal --max-train 20
python -m vision_engine.cli fewshot --ckpt runs/novel/pe_gadtrn_s_seed11.pt --classes 5 6 7 8 9
python -m vision_engine.cli export --ckpt runs/cifar40/pe_gadtrn_s_seed11.pt --out model.npz
```

Heavy runs go on the `research` cluster: `scripts/cluster/*.sbatch`. They use a memory-capped
guard in `common.sh` and their own venv at `/data/vision-engine/venv`.

| module | what |
|---|---|
| `vision_engine/model.py` | v43 PE-GADTRN (presets `s`, `m`, plus an unvalidated `xs`), resolution-general, `forward_features` |
| `vision_engine/baselines.py` | v43 matched CompactCNN with the same feature interface |
| `vision_engine/anomaly.py` | PatchCore-style memory detector; self-supervised synthetic-defect segmenter |
| `vision_engine/fewshot.py` | closed-form ridge readout (exact incremental, add-a-class); prototype arm |
| `vision_engine/export.py` | torch-free NumPy runtime; rotation and BN folded; parity check |
| `vision_engine/ant.py` | Ant Farm `PerceptionPacket`, `VisionAnt`, zero-init `ColonyAdapter` |
| `vision_engine/footprint.py` | total-system params / bytes / MACs |
| `tests/legacy_v43.py` | verbatim v43 notebook model; the faithfulness reference |
| `vision_engine/spatial/` | classical 3D registration (FPFH, RANSAC, ICP; no torch) emitting `gg-spatial-result/1`; see [docs/SPATIAL_CORE.md](docs/SPATIAL_CORE.md) |
