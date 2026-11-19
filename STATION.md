# Inspection Station

Per-SKU visual anomaly screening, set up on the line from about 20 good parts. It runs offline, with no cloud and no ML engineer.

## Operator workflow

| Step | What happens | Code |
|---|---|---|
| **Enroll** | The operator shows the station good parts of a new SKU. The station builds a model in seconds, with no training. It also sets a pass/fail threshold from those good parts alone: it scores each part against the others, then takes the mean plus 3 SD, never below the highest of those scores. | `Station.enroll` |
| **Inspect** | Each part gets one of four outcomes, plus a score in threshold units and a heatmap of where it looks wrong. **PASS**: comfortably under the threshold. **CHECK**: just under it, so a person should look. **FAIL**: over the threshold. **RETAKE**: the station can't judge the image, because it's blank or dark, or doesn't look like the selected product. A RETAKE is never reported as a pass or a fail, and the station refuses to learn from it. | `Station.inspect` |
| **It's actually OK** | Fixes a false alarm. The part's unfamiliar regions are added to the SKU's memory, so similar parts pass next time. Corrections are kept first when memory is trimmed, but may use at most half the memory budget. | `Station.mark_ok` |
| **Confirm defect** | Logs the defect. Once any defects are confirmed, the threshold is lowered to catch as many of them as possible while the false-alarm rate on labelled good parts stays at or below `max_far` (5% by default). | `Station.mark_defect` |
| **Changeover** | Switches the active SKU. Each SKU is one file of about 120 KB at the defaults, so one device holds hundreds. | `Station.changeover` |
| **Bundles** | Exports or imports SKU files with a manifest and a SHA-256 hash per file, for updates over slow plant links. The station refuses a bundle if any hash or the backbone fingerprint doesn't match, and keeps its own copy of a SKU when the bundle's copy is older. | `Station.export_bundle`, `Station.import_bundle` |

Every action is appended to `audit.jsonl` in the station folder, with exactly the same keys as before. Diamond's file adapter rejects unknown keys, and a test pins the key sets. Every inspection and review is *also* written to `results.jsonl` as a signed, hash-chained `gg-inspection-result/1` record (see *Evidence records* below). 3D spatial results signed with the station's identity go to a separate chain, `spatial_results.jsonl` (`gg-spatial-result/1`; see `docs/SPATIAL_CORE.md`).

## Running it

```bash
# command line
python -m vision_engine.cli station enroll photos/BRK-4471/good --sku BRK-4471 --root stations/line1
python -m vision_engine.cli station inspect photos/today --sku BRK-4471 --root stations/line1
python -m vision_engine.cli station ok photos/today/false_alarm.png --sku BRK-4471 --root stations/line1
python -m vision_engine.cli station list --root stations/line1
python -m vision_engine.cli station export --bundle line1.zip --root stations/line1

# operator web page (local only: binds 127.0.0.1, no authentication)
python -m vision_engine.cli station serve --root stations/line1 --port 8765
```

The page has a large PASS / CHECK / FAIL / RETAKE panel, a heatmap overlay, the two feedback buttons, enrolment from uploaded photos, camera capture (works on localhost), the SKU table and recent activity.

## Design

- **One frozen feature backbone per station.** It is shared by every SKU and identified by a fingerprint of its weights and settings. A SKU file built on a different backbone is refused.
- **Swappable backbones.** Any `vision_engine.cli._backbone` name works (`pe_gadtrn_*`, `pe44_*`, `cnn_w*`), as do the ImageNet-pretrained `resnet18_in` and `wrn50_in`. `wrn50_in` is the reference backbone used by PatchCore. Neither ImageNet model needs torchvision: see `vision_engine/pretrained.py`, with weights in `data/weights/` or `$VE_WEIGHTS`. The product is the workflow; the backbone that wins at each memory budget gets shipped.
- **Per-SKU memory.** A greedy k-center coreset of normal patch features, randomly projected to 128 dimensions. The projection is stored as a seed, not a matrix. Memory is stored as uint8 with a per-dimension scale, and calibration is done against the quantised memory.

## Evidence so far

- 8 station tests in `tests/test_station.py`, each with a planted failure.
- End-to-end CLI and web API smoke tests on synthetic parts: 12 of 12 correct from 20 good parts, with ResNet-18.
- **VisA few-shot benchmark:** `scripts/station_bench.py`, all 12 categories at 5, 10 and 20 shots. VisA is licensed CC BY 4.0, so results can support commercial claims; MVTec data cannot.
  - It reports image and pixel AUROC, plus false-alarm and miss rates at the good-only threshold.
  - It also measures one shift of operator feedback: every error in shift 1 is corrected, then rates are re-measured on shift 2.
  - Results are written to `runs/station/`.

## Known limits

- The good-only threshold is conservative at 5 shots: few false alarms, many misses. Defect feedback is what moves it.
- The web page has no authentication. The server refuses to start on anything but loopback (127.0.0.1 or ::1).
- Scores of parts marked OK are recorded after the memory update, and enrolment scores come from the cross-fold step. Both are approximations of how those parts would score against the current memory.

## Evidence records (`gg-inspection-result/1`)

Code: `vision_engine/evidence.py`. Schema envelope: the proposed `gg-spatial-result/1` from the GG Spatial handoff (2026-11-18), as a separate schema: a 2D anomaly score is not a physical measurement, and `units` and `not_measured` say so.

- **Contents.** One JSON line per inspection (`operation: inspect_2d`) and per operator review (`operation: review`, linked by `reviews_result_id`). Each record carries:
  - `station_id`, `result_id`, `request_id`
  - the model fingerprint
  - the SHA-256 of the analysed pixels, and of the source file where there is one
  - `outcome`, `status` (`ok`, or `insufficient_data` for a RETAKE)
  - `measurements`, `quality_flags`, `not_measured`
  - `review_status` (`unreviewed` until an operator reviews it)
- **Tamper evidence.** `record_hash` is SHA-256 over the RFC 8785 canonical JSON. `previous_audit_hash` chains each record to the one before. `Station.verify_results()`, or `GET /api/verify`, catches edited, deleted, inserted or reordered lines and forged signatures.
- **Signatures.** Ed25519 when the `cryptography` package is installed; the public key is in `station.json`, so anyone can verify. Otherwise HMAC-SHA256 with the station-local key. `station.key` is created with mode 0600 and never leaves the station.
- **Retries.** A repeated `request_id` returns the stored record and writes nothing.
- **Phone app.** The phone writes the same records, hash-chained but unsigned (signing algorithm `none`). They can be exported from *Today → Results* and checked with `evidence.verify_export`. Hashes are byte-identical between Python and JavaScript, and the tests check both directions.
- **Limits.** A hash proves which record and which image were logged, not that the verdict is right.

## Outcome policy on real parts (VisA, 12 categories, 20 good parts, ResNet-18)

| Part type | pass | check | fail | retake |
|---|---|---|---|---|
| good parts | 84.9% | 12.4% | 2.7% | 0.0% |
| defective parts | 51.4% | 22.9% | 25.7% | 0.0% |
| another product's parts (wrong SKU) | 0.0% | 6.0% | 77.3% | 16.7% (65.4% after tuning, below) |

- The CHECK band (`review_band`, default 0.15 of the threshold) nearly doubles the defects that reach a person, from 25.7% to 48.6%. The cost is checking about 12% of good parts.
- No genuine part abstained, and no wrong-SKU part passed.
- **Tuning the RETAKE cut-off.** The cut-off is the median patch score as a fraction of the threshold, meaning "most of the image is unlike the product". It was 1.0 in the run above and is now 0.8. On these parts, the highest good-part value was 0.747 and the highest defect value 0.713. At 0.8, 0% of good parts and 0% of defects go to RETAKE, against 65.4% of wrong-product parts (16.7% at 1.0). The cut-off is validated only for ResNet-18 at 20 good parts; re-check it with `scripts/outcome_check.py` when the backbone changes.
- Source: `scripts/outcome_check.py`, results in `runs/station/outcomes.json` on the research cluster.

## Hardening

- **Weights.** Loaded with `torch.load(weights_only=True)` (tensors only). SKU files are loaded with `np.load(allow_pickle=False)`.
- **SKU files.** Refused if symlinked, too large (over 64 MB), or containing a different SKU name from the file name.
- **Bundles.** Checked in full before anything is written: entry names must be plain `<name>.sku`, entry and total sizes are capped, and the hash, backbone fingerprint and SKU name are verified for every entry.
- **Images.** Files over 64 MB, or over 50 megapixels, are refused (decompression-bomb guard).
