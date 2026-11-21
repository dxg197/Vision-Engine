# Diamond Photo Measure 3D and Vision integration 0.2.1

## Virtual-world validation and free-use policy

This update adds a deterministic virtual scene generator and a benchmark that
compares image-derived reconstruction with hidden simulator ground truth. Run
`python scripts/run_virtual_benchmark.py --output local-output/virtual-benchmark`
after installing `requirements-spatial.txt`. Read `docs/VIRTUAL_LAB_HANDOFF.md`
for the recorded results, input/truth separation, and realistic validation limits.

The proposed **Free Personal and Internal Business Use License** allows company
use while reserving resale and integration into paid products/services. Read
`LICENSING_POLICY.md` and `LICENSE-DRAFT.txt`. The draft needs the actual rights
holder and legal adoption before public release; it is not an open-source grant.

The 0.2.0 spatial functionality below remains available. The new benchmark does
not change the reconstruction algorithm to make its scores pass.

**Observed limitation:** the virtual low-texture case was accepted despite large
depth errors, and the baseline retained some severe point outliers. Passing the
current geometric checks is not a per-point accuracy guarantee. Stronger
uncertainty and acceptance checks are required before inspection deployment;
the handoff and recorded benchmark retain the full error distributions.

This release adds **3D Scan** as the default local interface, calibrated moving-camera reconstruction, automatic reference-marker detection, optional dense surface samples, multi-object spatial association, native capture screens, and a Vision integration bridge.

Start with [START_HERE.md](START_HERE.md), [the spatial handoff](docs/SPATIAL_HANDOFF.md), and [the native integration guide](docs/SPATIAL_MOBILE.md). Install `requirements-spatial.txt` for the new mode. The original Measure, Compare, and Inspect interfaces remain at `/photo`.

The native shell captures and exports calibrated frames. Reconstruction currently runs in this local Python application or a Diamond Desktop worker; it has not been ported into the phone. Physical accuracy, device builds, and production defect models require validation.

## Existing two dimensional SDK

The following sections describe the earlier 0.1.0 image and frame-analysis API, preserved for compatibility.

# Photo Measure Vision integration kit

Version 0.1.0 · Developer handoff dated 20 November 2026

A local, multi-object pipeline for **Measure**, **Compare**, and **Inspect**, with a development UI, short-video sampling, batch-approved reference banks, and an adapter for Diamond's existing host inspection store. Start with [START_HERE.md](START_HERE.md).

The included image detector is a transparent baseline for separated objects on a plain background. Production Vision instance masks can replace that detector through an in-process callback. No trained neural model weights are included, and no score is presented as a defect probability.

## What works

| Mode | Question | Implemented behavior |
|---|---|---|
| Measure | How large is each visible item? | Measures silhouette dimensions and area in pixels; a valid coplanar rectangle adds metric estimates. |
| Compare | Which item differs from the group? | Groups by family; finds a consistent strict majority of at least three items; flags outliers or returns ambiguous/unassessed. |
| Inspect | How does each item compare with approved examples or limits? | Uses a versioned, hashed, operator-approved reference bank and optional dimensional bounds; returns review findings. |

All modes accept stills. The video wrapper samples a bounded clip, analyzes each frame, and tracks unambiguous continuity. Physical video measurements require a calibration for each exact frame. Repeated frames do not add independent confidence.

## Setup and commands

```sh
python3 -m pip install -r requirements.txt
python3 -m photo_measure_vision serve
```

The development UI runs at http://127.0.0.1:8765. No account, API key, or cloud inference is required. Use an isolated virtual environment as shown in START_HERE.

Compare a synthetic scene:

```sh
python3 -m photo_measure_vision analyze examples/batch_scene.png \
  --mode compare --config examples/image_config.json \
  --output local-output/compare.json
```

Create an explicitly approved bank from the synthetic known-good scene:

```sh
python3 -m photo_measure_vision analyze examples/known_good_scene.png \
  --mode measure --config examples/image_config.json \
  --output local-output/good.json
python3 -m photo_measure_vision enroll local-output/good.json \
  --ids item-001 item-002 item-003 item-004 item-005 item-006 \
  --approved-by synthetic-example-operator --comparable-pose \
  --limits examples/limits.json --output local-output/bank.json
python3 -m photo_measure_vision analyze examples/batch_scene.png \
  --mode inspect --config examples/image_config.json \
  --bank local-output/bank.json --output local-output/inspect.json
```

The last command produces five reference-consistent items and one outside-spec-estimate. These commands approve **synthetic fixtures** only. Review real items independently before enrolling them; group agreement does not prove that they are good.

Video import requires FFmpeg and ffprobe:

```sh
python3 -m photo_measure_vision analyze examples/batch_video.mp4 \
  --video --mode compare --config examples/video_config.json \
  --output local-output/video.json
```

## In-process Python API

```python
import json
from pathlib import Path
from photo_measure_vision import analyze_image, enroll_reference_bank

config = json.loads(Path("examples/image_config.json").read_text())
report = analyze_image(
    Path("examples/batch_scene.png").read_bytes(),
    mode="compare", **config,
)
for item in report["objects"]:
    print(item["instance_id"], item["metrics"], item["assessment"]["status"])
```

The callback interface is `mask_provider(oriented_rgb_pil_image, context) -> list[dict]`. Each dictionary has `instance_id`, a full-raster Boolean NumPy `mask`, and optional `family`. Supply the actual verified provider `model_id`, `version`, and artifact `sha256` as `provider_identity`. The SDK rejects missing identities, mismatched mask sizes, overlapping/disconnected masks, duplicate IDs, and invalid calibration. It does not claim an unavailable Vision Engine callable signature.

For production decoded video, call `analyze_frames` with `image`, `timestamp_s`, `frame_index`, and `orientation_normalized=True` per frame. Supply `calibrations={frame_index: calibration}` only for frames with valid scale evidence. The `analyze_video` wrapper uses FFmpeg subprocesses for development; the Station adapter never launches it.

## Integration files

| File | Responsibility |
|---|---|
| `photo_measure_vision/pipeline.py` | Source identity, reports, modes, decoded-frame orchestration |
| `photo_measure_vision/geometry.py` | In-process homography and pixel-cell silhouette measurements |
| `photo_measure_vision/images.py` | Original-byte hash, normalized raster, baseline detector, mask validation |
| `photo_measure_vision/comparison.py` | Peer features and conservative majority comparison |
| `photo_measure_vision/references.py` | Batch approval, reference provenance, inspection and limits |
| `photo_measure_vision/tracking.py` | Provisional continuity with ambiguous associations retired |
| `photo_measure_vision/station_adapter.py` | Existing InspectionStore attempt/evidence/result binding |
| `examples/station_bridge_example.py` | Full pipeline-to-host mapping and pinned executor manifest |
| `examples/measurement_records.py` | Legacy Photo Measure measurement records plus sidecar provenance |
| `photo_measure_vision/server.py` and `ui/` | Loopback development app |

## Verify

```sh
python3 -m unittest discover -s tests -v
python3 scripts/generate_examples.py
```

An optional actual-host conformance run uses an authorized local copy of the inspected `gg_llm/business/inspection.py` source:

```sh
DIAMOND_INSPECTION_SOURCE=/absolute/path/inspection.py \
  python3 -m unittest discover -s tests -v
```

That private host source is not copied into this package. The optional browser test requires Node, Playwright, and a permitted Chromium installation; see `scripts/test_ui.cjs`. See [docs/VALIDATION.md](docs/VALIDATION.md) for the actual environment and test results.

## Limits and deployment status

This kit has not been merged into Diamond, built as a native iOS/Android release, or field validated. The Python SDK is a direct Desktop/Vision integration target; the current mobile shells still need capture, inference/runtime, and review wiring. The original Photo Measure app remains included in the full handoff for its existing size, distance, box, and room workflows.

No claim is made that an arbitrary photograph determines true scale, hidden geometry, surface defects below its resolution, or camera distance. Same-plane calibration cannot measure raised 3D surfaces correctly. A group in which every item shares a defect may appear peer-consistent. Reference inspection requires known-good examples that cover legitimate variation.

Reference banks intentionally bind the source implementation, provider, feature schema, and detector settings. After changing those inputs, re-enroll or explicitly migrate and validate the bank. Hashes provide content integrity; they are not signatures or evidence that an operator is authorized.
