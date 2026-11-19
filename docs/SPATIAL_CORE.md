# Spatial core (GG Spatial Intelligence, work package P1)

Status: **built 2026-11-18.** Classical and deterministic: FPFH features, RANSAC, Kabsch, ICP.
There are no learned weights, no torch, no GPU and no training. The DTRN and learned-descriptor
arms (handoff P2: matched learned baseline, PE-GADTRN descriptor, frozen and identity controls) are
**not started**. Nothing here is evidence for or against DTRN.

Code: `vision_engine/spatial/`. Tests: `tests/test_spatial_*.py`. Benchmark:
`scripts/spatial_bench.py`. Design input: the GG Spatial Intelligence product handoff v0.1
(2026-11-18), section 4 (processing chain and mathematical contract), section 6 row P1, and
section 7, plus its `schema_spatial_result_v1.json`.

**Source of truth for the schema:** `vision_engine/spatial/schema_spatial_result_v1.json`, sha256
`ad1b9e2925c8c80213402df21b5ce80ea28dca9ec816d3b65bf58287a606c71c`. Diamond keeps a verbatim copy,
so any edit here must be copied there and the hash re-announced. It extends the handoff's draft
(sha256 `eb02666c…a5b9`) with:

* `seq` (integer ≥ 1) and `record_hash` (`^[0-9a-f]{64}$`), both required;
* `previous_audit_hash`, now required and never null: `^([0-9a-f]{64}|genesis)$`;
* `signature`: null or `{"alg": "ed25519", "key_id": ^[0-9a-f]{16}$, "value": string}`, with no
  other keys.

## Using it

```bash
python3 -m vision_engine.spatial register --source scan.ply --source-units mm \
    --target reference.ply --target-units m --source-frame camera_A --target-frame reference \
    --station-id line-1 --sku-id BRK-4471 --out result.json [--sign-key key.pem] [--previous last.json]
python3 -m vision_engine.spatial compare  ...same arguments... [--transform result.json]
python3 -m vision_engine.spatial validate result.json [--public-key key.pub]
python3 -m vision_engine.spatial keygen --out key.pem --public-out key.pub

# signed by an Inspection Station's own identity, appended to its spatial_results.jsonl
python3 -m vision_engine.spatial register ...files, units, frames... --station-root stations/line1 \
    [--request-id job-123] [--out result.json]
python3 -m vision_engine.spatial compare  ...same... --station-root stations/line1 [--transform result.json]
python3 -m vision_engine.spatial verify-log  --station-root stations/line1
python3 -m vision_engine.spatial station-key --station-root stations/line1   # public key for Diamond
python3 -m vision_engine.spatial station-init --station-root stations/new    # only for a folder with no identity
```

Exit codes:

| Code | Meaning |
|---|---|
| 0 | A valid result was produced. Its `status` can still be an abstention; stderr prints the status, flags and reason. |
| 1 | `validate` found the record invalid, or the signature does not verify; `verify-log` found a bad line. |
| 2 | Refused. Causes: bad or missing units, an unreadable, oversize or symlinked file, a bad transform or key, an output file that already exists, or `--backend open3d` without open3d installed. |

`--out` never overwrites a file. Without `--out`, the JSON goes to stdout.

Python:

```python
from vision_engine.spatial import load_cloud, register_clouds, compare_reference
src = load_cloud("scan.ply", "mm")
ref = load_cloud("reference.ply", "m")
res = register_clouds(src, ref, station_id="line-1", source_frame="camera_A", target_frame="reference")
res2, per_point_m = compare_reference(src, ref, transform_result=res, station_id="line-1",
                                      source_frame="camera_A", target_frame="reference")
```

## Conventions

* **Units.** The caller declares each input's unit: `m`, `mm`, `cm` or `in`. The loader multiplies
  by the stated factor to get meters. Units are never inferred. A wrong declaration is never
  fixed: if the two clouds' RMS extents differ by more than 4x, the run abstains with
  `scale_mismatch_suspected`. The solver has no scale term, so a unit error cannot be absorbed.
* **Transform.** `T_source_to_target` is 4×4 homogeneous and maps a source point in meters to
  `R p + t` in the target frame, also in meters. Frames are right-handed.
  `geometry.validate_transform` requires all of the following:
  * every entry is finite;
  * the last row is exactly `[0, 0, 0, 1]`;
  * `det(R)` is within 1e-6 of 1;
  * `RᵀR` is within 1e-6 of I.

  A reflection (det < 0) is refused, never relabeled as a rotation. Kabsch applies the SVD sign
  correction, so it never returns one, and `clean_transform` refuses det ≤ 0 instead of
  "fixing" it.
* **Angles.** Radians are used internally. Reports use degrees, in fields named `*_deg`.
* **Frames.** The record uses `source_frame` and `target_frame`, the schema's names. The product
  doc's `frame_source` and `frame_target` are rejected, because the schema forbids extra fields.

## Pipeline (`registration.register`)

1. **Pre-checks on the full clouds.** These run before any registration:
   * at least 50 points;
   * global PCA eigenvalue fractions. A cloud is linear if λ0+λ1 < 1e-3, and planar if
     λ0 < 1e-3;
   * the extent ratio between the two clouds (the units check above).
2. **Voxel downsample.** Each occupied voxel becomes the centroid of its points. Output is sorted
   by voxel key, so the order doesn't depend on input order. The automatic voxel size targets
   `min(3000, n_target/3)` voxels on the target; the same size is used for both clouds.
3. **Outlier flags.** Points are flagged, not deleted from the input; the counts go into the
   result. Two rules:
   * **Sparse voxel:** a voxel backed by fewer than max(2, 0.25 × median) raw points. This rule
     is active only when the median voxel holds 3 or more points.
   * **Statistical:** mean 16-NN distance > mean + 3σ.
4. **Normals.** PCA over neighbours within 3 voxels (at most 30). The normal is oriented away
   from the cloud centroid.
5. **FPFH-33.** Radius 5 voxels, at most 100 neighbours. This is the Rusu 2009 / Open3D
   formulation, in NumPy with scipy `cKDTree`.
6. **Matching.** Mutual nearest neighbours in feature space, with Lowe ratios reported as an
   ambiguity readout (they are not probabilities). If fewer than 30 mutual matches exist, or the
   mutual set has no RANSAC consensus, the run retries on every forward match.
7. **RANSAC.** Seeded, over 3-point minimal sets:
   * edge-length similarity check of 0.9;
   * non-degenerate triangles only;
   * batched Kabsch with scale fixed at 1;
   * each batch is pre-scored on 256 correspondences, and its top 8 hypotheses are scored on all;
   * adaptive stop at 99.9 % confidence, at most 20,000 hypotheses;
   * a final refit on the inliers.
8. **ICP.** Point-to-point on the coarse clouds, then linearised point-to-plane on a finer copy
   (voxel/2, at most 20k points), at most 30 iterations each. An ill-conditioned point-to-plane
   system keeps the point-to-point answer and flags it.
9. **Symmetry probe.** The answer is re-started from 3 RANSAC runners-up and from 90°, 180° and
   270° turns about each principal axis. Each start is refined by ICP. An end pose that differs
   by more than 10° and has truncated RMSE within 1.2× of the answer's makes the result
   ambiguous. Truncated RMSE is `sqrt(mean(min(d, τ)²))` over all source points.
10. **Evaluation.** Every evaluation threshold τ is 1.5 voxels.

All parameters are in `RegistrationParams`. `model_hash` is the sha256 of the canonical JSON of
the algorithm description plus every parameter, so changing any default changes the hash.

### Measurements (all in `measurements`, meters unless named otherwise)

| Field | Definition |
|---|---|
| `fitness` | Share of fine source points with a target point within τ (Open3D's definition). |
| `coverage` | Share of fine target points with a source point within τ. |
| `overlap_estimate` | Point-count-weighted mean of fitness and coverage. |
| `rmse_m` | RMS of source-to-target nearest distances over the source inliers. |
| `inlier_ratio` | Share of feature correspondences that agree with the final pose within τ. |
| Counts and settings | `n_*`, `voxel_size_m`, `inlier_threshold_m`, `ransac_*`, `icp_*`, `match_*`, `source/target_outliers_flagged`, `*_planarity_index`, `*_linearity_index`, `extent_ratio_source_to_target`. |
| Pose summary | `rotation_deg`, `translation_m`, `transform_det`. |
| Symmetry probe | `ambiguity_alt_score_ratio`, `ambiguity_alt_rotation_deg`. |
| `elapsed_s` | Wall time of the run. |
| `abstain_reason` | Plain-language reason, when the run abstains. |

`compare` adds the following. The distance is **unsigned** and nearest-POINT: no inside/outside
sign, and it over-reads by up to about half the reference's point spacing.

| Field | Definition |
|---|---|
| `distance_kind` | Always `"unsigned_nearest_point"`. |
| `distance_mean_m`, `distance_median_m`, `distance_p95_m`, `distance_max_m` | Statistics of the per-point distances. |
| `n_compared` | Number of points compared. |

Signed distance is not in v1.

`uncertainty` is always `{"translation_std_m": "not_calibrated", "rotation_std_deg":
"not_calibrated"}`. Nothing here is calibrated.

`not_measured` always lists `absolute_pose_accuracy`, `sensor_calibration`,
`uncertainty_calibration` and `signed_surface_deviation`. A `register` result also lists
`surface_deviation`.

## Abstention: what refuses, what flags, and why

| Flag | Status | Trigger |
|---|---|---|
| `too_few_points` | insufficient_data | Fewer than 50 points before or after downsampling and filtering. |
| `degenerate_linear` / `degenerate_planar` | insufficient_data | Global PCA shape test. A flat or line-like cloud leaves the pose under-constrained. |
| `scale_mismatch_suspected` | insufficient_data | The clouds' RMS extents differ by more than 4×. Check the declared units. |
| `too_few_correspondences` | insufficient_data | RANSAC has no hypothesis. |
| `no_consensus` | insufficient_data | Either: RANSAC finds fewer than 12 inliers, or fewer than 1 % of correspondences agree with the final pose (the fit is not supported by the features). |
| `insufficient_overlap` | insufficient_data | `overlap_estimate` < 0.3 or `fitness` < 0.3. |
| `non_finite_result` | insufficient_data | The solver output fails `validate_transform`. |
| `ambiguous_symmetric_solution` | review_required | The symmetry probe found a different pose that fits about as well. |
| `low_inlier_ratio` | review_required | 1–2 % of correspondences agree with the final pose. |
| `high_residual` | review_required | `rmse_m` > 0.6 τ. |
| `icp_not_converged` | review_required | The last ICP step was still larger than 0.01° or 0.01 voxel. |
| `point_to_plane_ill_conditioned` | review_required | The point-to-plane 6×6 system has condition number > 1e6. |

How status and the transform relate:

* `insufficient_data` results carry `T_source_to_target: null`.
* `review_required` results keep the transform for a person to look at.
* `review_status` is `review_required` on everything the engine emits.

Input refusals raise; they produce no result. They cover:

* undeclared or unknown units;
* non-finite coordinates or normals (refused, never dropped);
* a symlink, directory, FIFO or missing file;
* a file over `max_bytes` (default 512 MiB) or with more than `max_points` points (default 5M);
* malformed or truncated files;
* big-endian or vertex-not-first PLY;
* binary PCD.

The thresholds above are **engineering defaults chosen on synthetic data, not calibrated limits**.
They are recorded in `model_hash` and must be re-set on real station data.

## Result, audit chain and signature (gg-spatial-result/1)

`result.build_result` fills every schema field. Every record is checked by `validate_result`,
both before it is returned and again before `write_result` writes it. The checks are:

* the schema, through a dependency-free validator. It supports exactly the keywords the schema
  uses and raises on any other keyword, so a schema change can't be silently skipped;
* transform validity;
* `ok` requires a transform; `insufficient_data` forbids one;
* `input_hashes` and `model_hash` are `sha256:<64 hex>` (file and parameter identity);
* `record_hash` equals the recomputed hash of the record;
* `seq` 1 goes with `previous_audit_hash` `"genesis"`, and only with it;
* the signature's form (verifying it needs the public key: `signing.verify_result` or
  `validate --public-key`).

`input_hashes` holds the sha256 of the exact file bytes that were parsed. For in-memory arrays it
is the sha256 of `b"gg-spatial-array/1\n" + shape + float64-LE bytes`. `provenance` keeps the
file **basenames** only, the declared units, the solver and the seed.

Results are signed **exactly like the Station's evidence log**. `signing.py` imports
`vision_engine/evidence.py` rather than copying it. This is the contract Diamond verifies:

```
record_hash = evidence.record_hash(r)
            = sha256(evidence.canonical(r without "record_hash" and "signature")).hexdigest()
              # RFC 8785 / JCS canonical JSON; bare lowercase hex, no prefix
previous_audit_hash = previous result's record_hash, or evidence.GENESIS ("genesis") for a
              station's first result (seq 1); never null
seq         = 1, 2, 3 ... per station, consecutive
signature   = {"alg": "ed25519",
               "key_id": sha256(raw 32-byte Ed25519 public key).hexdigest()[:16],
               "value": standard base64 of the 64-byte Ed25519 signature over
                        bytes.fromhex(record_hash)}
              or null when unsigned. Spatial results are never HMAC-signed.
```

`--previous RESULT.json` chains the new result:

* `previous_audit_hash` = that result's `record_hash`;
* `seq` = its `seq` + 1;
* the previous result must itself be valid;
* a record from a different station is refused.

Signing is optional:

* An unsigned record has `"signature": null`.
* Signing needs `cryptography`.
* Private keys are read only from the path the caller passes: PEM PKCS#8 (unencrypted) or a raw
  32-byte seed. The raw seed is the Station's `station.key` format. A symlinked key file is refused.
* `keygen` writes only to the path given, with mode 0600, and never overwrites.
* A private key is never printed.
* `record_hash` excludes the signature, so signing never changes it.
* `sign_result` refuses a record whose `record_hash` doesn't match its contents.
* A test checks a signed spatial result with the Station's own `evidence.verify_signature`.

### Signing with the Station's own identity (`--station-root`)

`--station-root DIR` makes the Inspection Station in `DIR` the signer instead of a key file the
caller passes (`spatial/station_log.py`). It cannot be combined with `--station-id`, `--sign-key`
or `--previous`.

* `station_id` and the key come from `DIR/station.json` and `DIR/station.key`. They are read,
  never created: a missing `station.json` is refused with how to create one (`station-init`, or
  running the Station there once), and a folder without `station.key` is refused rather than
  writing an unsigned record. `station-init` refuses a folder that already has either file, and
  refuses without `cryptography`.
* An `hmac-sha256` Station is refused: Diamond verifies with the public key and can't check HMAC.
  A Station first started by `station.py` on a machine WITHOUT the `cryptography` package gets an HMAC identity, and
  its 3D results can't be signed. Before a Station's first start, install `cryptography` or run
  `python3 -m vision_engine.spatial station-init --station-root <folder>` (which `station.py` then loads unchanged).
  Station sessions verified this on 7356e0b.
  `station.json`'s `key_id` must equal sha256(public key)[:16], and `station.key` must be the
  private half of that public key.
* Results are appended to `DIR/spatial_results.jsonl`, a chain separate from `results.jsonl`:
  seq 1 with `previous_audit_hash` `"genesis"`, then the previous spatial `record_hash`. Only
  `gg-spatial-result/1` lines belong there; an inspection record replayed into it fails.
* Every append takes an exclusive lock on `DIR/spatial_results.jsonl.lock`, re-reads and verifies
  the whole log (no per-process cache), re-chains, seals and signs the record, checks the
  signature against `station.json`, then appends one line (`O_APPEND`, fsync). Two processes
  can't fork the chain. A log that fails verification is never appended to.
* A `request_id` already in the log returns the stored record and writes nothing to the log
  (stderr says so). `--out` gets the logged record too; a retry with the same `--out` that already
  holds it is accepted.
* `verify-log` walks the log (schema, semantic checks, seq, chain, station_id, Ed25519 signature
  against `station.json`, duplicate request_ids) and prints `{"ok", "records", "first_error":
  {"line", "reason"}}`; exit 1 on the first bad line.
* `station-key` prints `station_id`, `alg`, `key_id` and the base64 raw public key (never the
  private key). The owner pins it in Diamond with
  `gg-llm inspection spatial-trust <station_id> --key <base64>`.
* A test re-implements Diamond's check independently (sha256 of the canonical record without
  `record_hash`/`signature`, Ed25519 over the hash bytes, key_id, seq/previous chain).

## Measured (research VM, 2026-11-18)

**The VM is not the reference 8 GB M1. The handoff's ≤ 2 s p95 target on the M1 is therefore
neither met nor missed here.** Test machine:

| Item | Value |
|---|---|
| CPU | Intel Xeon Gold 6455B, 8 vCPU |
| OS | Linux 6.1 (Amazon Linux 2023) |
| Python | 3.9.25 |
| Libraries | numpy 2.0.2, scipy 1.13.1 |

Command:

```bash
python3 scripts/spatial_bench.py --trials 20 --accuracy-seeds 20
```

Each timing trial is a fresh process. It loads two binary PLY files of 50,000 points (source in
mm, target in m), hashes them, registers them, and builds and validates the result. The data is a
synthetic ~10 cm lumpy part with 0.2 mm noise and a random SE(3).

| Metric | Value |
|---|---|
| Wall time, 50k + 50k points | p50 0.823 s, **p95 0.834 s**, max 0.837 s (20 trials) |
| ...of which file load + hash | 0.004 s |
| Peak RSS (whole process) | 158 MiB |
| Peak RSS, incremental over the imported process | **101 MiB** |
| Error vs ground truth | RRE 0.022°, RTE 0.16 mm; status `ok` |

Accuracy sweep, 20 seeds each, 20k-point synthetic part. A case is recovered when RRE ≤ 2° and
RTE ≤ 5 mm.

| Case | Recall | Status counts | Wrong but `ok` | Worst recovered |
|---|---|---|---|---|
| Full view, 0.2 mm noise | 20/20 | 20 ok | 0 | RRE 0.07°, RTE 0.38 mm |
| 60 % partial view, 0.3 mm noise, 5 % uniform outliers | 19/20 | 19 ok, 1 insufficient_data | 0 | RRE 0.24°, RTE 1.66 mm |

The test suite runs on the same VM:

```bash
python3 -m pytest -q tests/test_spatial_*.py
```

Result: 97 passed, 0 skipped. The signing tests ran (`cryptography` 50.0.2 installed).
Without it they skip and say so.

The same 97 also pass in a venv with **no torch** (numpy, scipy, pytest, cryptography only). The
full Vision Engine suite (`python3 -m pytest -q tests`, with torch) gives 185 passed and 2
skipped; the skips are the mobile-parity tests, which need Node 18 or newer.

The timing and accuracy figures above were measured before the switch to the Station signing
format. That switch changed only how the result is hashed and signed, not the registration path.

## Dependencies

| Package | Role |
|---|---|
| `numpy` | Required. |
| `scipy` | Required, for `scipy.spatial.cKDTree` and `scipy.sparse` in FPFH. scipy is already one of Vision Engine's dependencies (README install line; `metrics.py` uses it). |
| `cryptography` | Optional, only for signing and verifying. |
| `open3d` | Optional. Used only for `--backend open3d`, and only when it imports. Requesting it without it installed is a refusal, never a silent fallback. |

The spatial modules import no torch. A test proves this by importing them with torch blocked.

`vision_engine/__init__.py` resolves its torch-based public names (`build_model`, `CompactCNN`,
...) lazily, through a module `__getattr__` (PEP 562). As a result, `import vision_engine.spatial`,
`import vision_engine.evidence` and `python3 -m vision_engine.spatial` work without torch. Two
tests run a subprocess with torch blocked: one imports the spatial core, the other runs the
spatial CLI.

## Honest limits

* **Synthetic data only.** All numbers come from seeded synthetic parts: a lumpy closed surface
  and a box, with Gaussian noise and uniform outliers. No real scanner, part, CAD file or customer
  data was used. Registration recall on 3DMatch/3DLoMatch was not run.
* **Thresholds are uncalibrated.** Every abstention threshold and the symmetry ratio are defaults
  chosen on that synthetic data.
* **Normal orientation.** Normals are oriented away from each cloud's own centroid. That is
  consistent for closed, roughly convex parts. On partial views of concave parts some normals
  flip between scans, which weakens FPFH. A scanner viewpoint or consistent propagation (Hoppe)
  would fix it; neither is implemented.
* **FPFH and noise.** FPFH is noise-sensitive. At 0.3 mm noise on a 10 cm part, correct
  forward matches fall from ~15 % to ~5 %, which is why the forward-match fallback exists.
  Smooth parts with few features are weak for any FPFH pipeline.
* **Symmetry probe coverage.** The probe tries 90°, 180° and 270° turns about principal axes plus
  RANSAC runners-up. A symmetry it never starts near (for example 72° on a 5-fold part) may be
  missed when ICP does not slide there.
* **Distances.** Nearest-point, unsigned. There is no mesh input (STL/OBJ), so there is no
  point-to-surface or signed distance yet.
* **Formats.** PCD ascii only; PLY must have vertex as the first element, ascii or
  binary_little_endian; XYZ has 3 or 6 columns.
* **Open3D path.** `open3d_backend.py` follows the Open3D 0.17+ API but is **not exercised by any
  test** (open3d is not installed on the VM).
* **Hashes.** A hash proves the identity of the file, not that a measurement is physically
  correct. A signature proves which key signed the record, not that the station was calibrated.
