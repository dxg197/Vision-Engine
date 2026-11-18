# PE-GADTRN Vision Engine — Design

Status: **Stage 1 scaffold, built 2026-11-08.** Everything below marked *measured* was run in this
repo. Everything marked *target* is a hypothesis to test, not a result.

---

## 0. What this is, in one paragraph

A compact, offline, locally-trainable visual inspection engine built on the **exact** PE-GADTRN
image architecture from the v43 preprint. Product A of the commercialisation plan: an SDK and
(later) desktop app for manufacturers, scientific instrument makers, robotics developers and
machine-vision integrators. It is also designed to slot into Ant Farm later as an independently
trainable **vision ant**, without forcing images into language tokens.

---

## 1. Provenance: which PE-GADTRN this is

The proposal's first engineering step was to *retrieve the exact PE-GADTRN implementation from
the v43 preprint and historical code, rather than recreating the hybrid design*. That is done:

| Source | What it gave us |
|---|---|
| `dtrn-structured-qc/paper/DTRN_PRX_v43.pdf` §III.A–B, §IV.C–F | the design: patch lattice, row/column mixing, local spatial mixer, low-rank gated bottleneck, sparse Givens; the targets: 89.71% (S, 138,106 params) and 91.09% (M, 211,372) on CIFAR-10 over 3 seeds; the matched CNNs |
| `PE_GADTRN_CIFAR10_3Seed_Colab.ipynb` (QNN archive), cell 5–6 | the **code** behind v43 Table V. Copied verbatim to `tests/legacy_v43.py` |
| `dtrn-reference/dtrn/rotations.py` | the fused Givens custom autograd (orthogonality-aware backward) |
| `Project Ant Farm/docs/V4_ORIGINAL_DTRN_DESIGN.md` | the archive history, including the warning that early vision tests found rotations *hurt* |

**Proof of faithfulness (measured, `tests/test_faithfulness.py`):** parameter counts match v43
Table V exactly (138,106 / 211,372, and the CNNs 222,922 / 487,978). Our model loads the
notebook model's `state_dict` with `strict=True` and produces identical logits (atol 1e-5).
The fused Givens matches the notebook's rotation in forward and backward, and passes `gradcheck`.

> Note on naming: the 1-D `PEGADTRNBlock` in `dtrn-reference` (the FastMicroLlama FFN) is a
> **different** block. The image model here is the 2-D original. Do not mix them up.

---

## 2. Architecture

```
image (B,C,S,S)
  └─ stem: 3x3 conv → BN → SiLU → 3x3 depthwise stride 2 → 1x1 → BN → SiLU     lattice S/2
  └─ + PE₀ (learned absolute positional encoding, interpolated if lattice ≠ pos_grid)
  └─ stage 1: [PE-GADTRN block] × d₁                                           ← "stage1" features
  └─ PatchMerge 2x2 → + PE₁ → stage 2: [block] × d₂                             ← "stage2" (S/4)
  └─ PatchMerge 2x2 → + PE₂ → stage 3: [block] × d₃                             ← "stage3" (S/8)
  └─ LayerNorm → mean pool → head                                              ← "pooled"

PE-GADTRN block (tokens stay on their 2-D lattice; never flattened away):
  x += DropPath(g₁ · GeometryTokenMixer(LN x))     3x3 depthwise + grouped 1x1 + BN + SiLU
  x += DropPath(g₂ · LowRankTensorGate(LN x))      z = R x (sparse Givens);
                                                   out( gelu(A z) ⊙ (B z) ⊙ scale ), out zero-init
```

| preset | dims | depths | ranks | Givens rounds | params | v43 CIFAR-10 |
|---|---|---|---|---|---:|---|
| `xs` *(new, unvalidated)* | 24/40/56 | 1/2/2 | 12/20/28 | 2 | 46,705 | — |
| `s` | 40/64/88 | 2/2/4 | 20/32/44 | 2 | 138,106 | 89.71 ± 0.12 |
| `m` | 48/72/96 | 2/3/5 | 24/40/56 | 3 | 211,372 | 91.09 ± 0.14 |

**Generalisations for inspection imagery (all default off):**
- `pos_grid`: decouples the positional-encoding lattice from input size. Without it, a 256 px input
  makes the stage-1 PE alone (128²×40) = 655k params. With `pos_grid=16`, params stay at
  138,106 at any resolution. *Measured.*
- `in_chans=1` for grayscale microscopy and X-ray.
- `forward_features()` exposes the multiscale lattices for anomaly maps, few-shot heads and
  Ant Farm packets.

**Footprint (measured, `python -m vision_engine.cli footprint`):**

| 256×256 input | params | fp32 MB | MACs/image |
|---|---:|---:|---:|
| PE-GADTRN-S | 138,106 | 0.53 | 0.40 G |
| PE-GADTRN-M | 211,372 | 0.81 | 0.61 G |
| CNN-w64 (v43 baseline) | 222,922 | 0.85 | 1.24 G |
| WideResNet-50-2 (PatchCore's usual backbone, for scale) | ~68.9 M | ~263 | ~11 G at 224 px (full net) |

PE-GADTRN does about 3× less compute than the matched CNN at inspection resolution. Whether that
turns into wall-clock speed depends on kernels; see §6.

---

## 3. Product modules

| module | role |
|---|---|
| `model.py` | the v43 model, presets, `forward_features` |
| `baselines.py` | verbatim v43 CompactCNN with the same `forward_features` keys, so every downstream path can run on either backbone and comparisons differ **only** in the backbone |
| `anomaly.py` | **(a)** `PatchMemoryDetector`: PatchCore-style; greedy k-center coreset; kNN patch distance → blurred map. No gradient steps. **(b)** `DefectSegmenter` + `train_segmenter`: trains PE-GADTRN from scratch on *normal images only* using synthetic defects (cut-paste, scars, smooth-noise texture blobs) with exact masks |
| `fewshot.py` | closed-form ridge readout held as sufficient statistics: adding examples or a **class** is exact and needs no retraining. Prototype head as the comparison arm |
| `export.py` | torch-free `.npz` + NumPy runtime. The rotation is **folded** into the gate projections (A·R, B·R), so it costs zero at inference. BN is folded into the convs and grouped convs stay grouped. `verify_parity` is gated in the CLI |
| `ant.py` | `PerceptionPacket`, `VisionAnt`, zero-init `ColonyAdapter` (§5) |
| `footprint.py` | params, bytes, MACs, **total system**: backbone, heads and memory bank |
| `metrics.py` | image AUROC, F1-max, pixel AUROC, AUPRO@0.3 |
| `data.py` | CIFAR-10 (no torchvision), MVTec AD + AD 2 loaders, image folders, synthetic texture surrogate |

Why two anomaly paths: the strong PatchCore baseline leans on a 69M-parameter ImageNet backbone.
Accuracy-only comparisons hide a ~300–500× footprint gap, and footprint-only comparisons hide
the accuracy gap. The harness reports both axes in every row (`total_mb_fp32`, `gmacs`).

---

## 4. The decisive experiment (Stage 1 gate)

Industrial anomaly detection on **MVTec AD 2**, testing **both detection and localisation**.

**Arms** (same data split, seeds and resolution):
1. PE-GADTRN-S/M + DefectSegmenter, trained from scratch on N normal images
2. PE-GADTRN-S/M + PatchMemory, with the backbone pretrained on CIFAR or an unlabeled pretext task
3. CNN-w64/w96 through both paths: the matched-footprint control
4. PatchCore with WRN-50: the accuracy ceiling (external run, footprint reported alongside)
5. A small ViT and MobileCLIP image tower: the proposal's other comparators
6. `givens_rounds=0`: the no-rotation ablation. **Mandatory**, because the rotation is the least
   established component and the archive records it hurting in early vision tests

**Data-efficiency axis:** N ∈ {5, 10, 20, 50, all} normal images (`--max-train`), 3 seeds each.

**Proposed success criteria** (from the proposal; *targets*, not results):

| criterion | target |
|---|---|
| detection (image AUROC) and localisation (AUPRO) | match or exceed the matched-footprint baseline; report the gap to PatchCore |
| data efficiency | comparable quality with fewer normal images |
| model size | 5–10× smaller than the comparator at comparable accuracy (total system) |
| training cost | ≥ 2× lower compute to target quality |
| latency | real-time on edge: measure M1 CPU, M1 MPS, and the NumPy runtime |

**Kill criterion:** if PE-GADTRN does not beat the matched CNN on at least one of {accuracy at equal
size, size at equal accuracy, data efficiency}, outside the seed spread, it is "another small
network". Pivot the commercial pitch to the deployment story (NumPy runtime, closed-form adaptation)
or stop.

Run it:
```bash
# MVTec AD 2 must be downloaded by you (registration; CC BY-NC-SA 4.0 — research use)
python -m vision_engine.cli inspect --data data/mvtec_ad_2 --category sheet_metal --size 256 \
    --backbones pe_gadtrn_s cnn_w64 --methods segmenter memory --max-train 20 --seed 0
```

### 4b. First results (overnight 2026-11-08, `research` cluster, CPU, 8 cores per job)

These are CIFAR-10 *proxies*, not the Stage 1 gate (MVTec AD 2 is not downloaded yet).
The recipe is v43 except for 40 epochs (v43 used 160) and no AutoAugment. EMA uses warmup (see the
note below). Raw JSONs are in `runs/cluster/`.

| arm | params | CIFAR-10 test acc (3 seeds) | train s/run | CPU ms/img b1 / b256 |
|---|---|---|---|---|
| PE-GADTRN-S | 138,106 | **85.15 ± 0.28** (85.37, 84.84, 85.24) | 3311 | 5.2 / 0.27 |
| PE-GADTRN-S, no rotation | 137,554 | **85.39 ± 0.31** (85.74, 85.22, 85.20) | 2994 | 4.3 / 0.23 |
| PE-GADTRN-M (1 seed) | 211,372 | 86.58 | 4446 | — |
| CNN-w64 | 222,922 | **90.40 ± 0.17** (90.24, 90.57, 90.40) | 4096 | 2.1 / 0.75 |

- **Data efficiency (seed 11, 60 ep):** at n=2,500 PE-S scored 55.7 vs CNN 65.4; at n=5,000, 64.2
  vs 76.4. The CNN's lead *grows* as data shrinks. This is the opposite of the hypothesis.
- **Novel-class few-shot** (backbones trained on classes 0–4, evaluated on 5–9, 10 episodes,
  closed-form readout): 1/5/10/20-shot scored PE 49.1/61.7/67.0/71.1 vs CNN 46.3/61.8/68.8/74.1.
  This is a tie at ≤5 shots, with the CNN ahead at 20. The CNN's base accuracy was also higher
  (93.4 vs 88.2).
- **Rotation ablation:** removing the Givens rotation is as good or slightly better (+0.24 pp) and
  10% faster. Consistent with the archive.
- **Synthetic inspection** (64 px, 40 normals; smoke-level, saturated):
  - The segmenter scored image AUROC 1.0 on both backbones.
  - The memory detector with a CIFAR-init backbone scored 1.0 on both. Pixel AUROC was 0.995 for
    PE vs 0.994 for the CNN; AUPRO 0.979 vs 0.973.
  - The PE memory bank is 2.15 MB vs 5.85 MB, and GMACs at 64 px are 0.025 vs 0.077.
  - With a random-init backbone, the PE memory detector was weaker (image AUROC 0.874 vs 0.998).
- **Deployment:** the NumPy export is 533 KB with max |Δ| 8e-7 vs torch and 100% argmax agreement. It
  runs at 3.6 ms/img (b1), which is faster than torch-CPU PE (5.2 ms) but slower than torch-CPU CNN.

**Reading against the kill criterion (§4):** on these proxies PE-GADTRN does *not* beat the matched
CNN on accuracy at equal size (−3.8 pp for M vs w64, outside the seed spread) or on data efficiency.
Its real advantages so far:
- about 3× fewer MACs and 38% fewer params (S)
- 19% less training wall-clock (S vs w64)
- batch throughput on CPU
- a 2.7× smaller memory bank

That is a footprint/throughput story, not an accuracy story. MVTec AD 2 remains the decisive test,
but these priors are unfavourable. Per the archive, longer training (160 ep) narrows the gap but
does not close it (v43: −1.31 pp).

**Methodology note:** the first overnight batch was invalid. A fixed 0.9995 EMA has a ~2000-step
time constant, which v43's 31k-step runs never exposed. At 40 epochs, and especially in small-data
runs, the EMA stayed near init (CNN 10–25% EMA accuracy at train loss 0.97). It is fixed with timm
warmup `min(d,(1+n)/(10+n))`. Raw-model accuracy is now logged every epoch, and there is a
regression test. The invalid runs are kept in `runs/old_ema/` on the cluster.

---

## 5. Ant Farm integration (Stage 3 preparation; perception-only)

What Ant Farm looks like today (from `Project Ant Farm` @ 2026-11):
- ants are rows of a stacked per-layer bank (`RotationAntBank`), routed top-k inside `ColonyV2`;
  the contract is `[T, d_model] → [T, d_model]`
- communication is tensor-level, with **zero-initialised** message projections (`TownComm.proj`,
  `RotTownComm.alpha`), so a new pathway starts as an exact no-op
- grow-an-ant adds rows and freezes old ones. The large-roster plan requires a stable 128-bit ant ID
- no vision, audio or multimodal code exists yet. `REASONING_LITE_PLAN.md` says to use perception
  *tools* first and native vision only as a capped pilot

The design follows those rules:
1. **No forced tokenisation.** `PerceptionPacket` carries the spatial lattice `(B, T, C)` + grid,
   pooled embedding, closed-set labels, confidence, anomaly score and map, modality tag, timestamp,
   content-hash memory key, label-schema fingerprint and a 128-bit ant ID.
2. **Independently trainable and replaceable.** No `antfarm` import. The only coupling is the tensor
   contract. A new defect class is a closed-form column, and a new vision skill is a new ant.
3. **Zero-init entry.** `ColonyAdapter.prefix_tokens()` maps a packet to `[B, ≤16, d_model]` rows to
   prepend to a colony's stream. All entry weights are zero, so attaching a vision ant leaves the
   colony bit-identical until trained. *Asserted in tests.*
4. **Phase 1 = tool, not tensor.** Consistent with Ant Farm's perception-tools-first plan, the first
   integration should pass `PerceptionPacket.summary()` (structured JSON) to the colony as tool
   output. The tensor adapter is for the capped native pilot, gated on Stage 1.

Audio (Stage 2) reuses this packet with `modality="audio"` and a spectrogram front-end. The
temporal/complex-rotation variant is not started; per the proposal it must be adapted to
time-frequency structure, not assumed to transfer.

---

## 6. Known risks and honest caveats

- **CNNs still lead on CIFAR-10** at matched params (v43: −1.31 pp at 5% fewer params). PE-GADTRN's
  case rests on compute/footprint, data efficiency and deployment, not raw accuracy.
- **Rotation may be inert or harmful.** It is 552 of 138,106 params (0.4%) in preset S. Archive:
  removing early vision "rotations" helped MNIST (0.972 vs 0.928), although those were free matrices,
  not orthogonal ones. Run the `givens_rounds=0` arm before claiming anything about the rotation.
- **Latency.** v43 measured PE-GADTRN slower per image than the CNN on GPU (0.047 vs 0.010 ms) and
  attributed it to unfused Givens. In this engine the rotation is folded away entirely at export,
  so deployed latency is set by the depthwise and matmul kernels alone. Still to measure on device.
- **Analytic initialisation.** Ant Farm found closed-form warm starts inert for whole-network final
  accuracy but useful for *readouts of new ants* (0.57× steps). We therefore use closed form only for
  the readout and for adaptation, where it is exact. We do not claim it speeds backbone training.
- **MVTec licensing** is non-commercial. Benchmark claims for sales material need a licence check or
  customer data.
- The synthetic texture dataset is a **smoke test**, not evidence.

---

## 7. Roadmap

| stage | deliverable | gate |
|---|---|---|
| 1a ✅ | faithful model, baselines, anomaly paths, few-shot, export, packet; 27 tests | done |
| 1a′ ✅ | CIFAR-10 proxies at 40 ep (§4b): CNN leads by 5 pp; rotation inert; footprint win | done |
| 1b | CIFAR-10 3-seed reproduction (160 ep) on GPU, within ~1 pp of v43 | reproduce or explain |
| 1c | MVTec AD 2 benchmark across all arms and N-shot sweep | §4 criteria / kill criterion |
| 1d | backbone pretext pretraining on unlabeled industrial images (for PatchMemory) | beats random and CIFAR-init |
| 2 | audio ant: spectrogram + complex-rotation variants, sound events first | beats matched CNN on ESC-50 |
| 3 | colony integration: tool-output first, then the zero-init tensor adapter pilot | Ant Farm review |
| 4 | M1 8 GB end-to-end: memory, startup, throughput, power; desktop app shell | — |
