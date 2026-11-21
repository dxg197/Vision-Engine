# Pre-registration: regression test of the bug-hunt fixes (held-out)

Written 2026-11-21, before rendering any scene for this test.

## Purpose

The bug hunt changed several things that alter reconstruction results:

- **Grey conversion:** OpenCV's 15-bit weights.
- **SIFT:** `fastAtan2` emulation, keeping keypoints tied at the feature cap,
  and a corrected octave guard.
- **Per-point refinement:** soft-L1 applied per residual component, and a fit
  that fails when it exhausts its iteration budget, as scipy does.
- **AR-pose refinement:** accepted only if the initial error is at least
  0.5 px and falls by at least 20%.
- **Track rebuilding:** after an accepted refinement, tracks are rebuilt with
  the refined poses.
- **Tracking state:** ARCore's `"tracking"` is accepted.

These changes were made after the pre-registered tests above. This test checks
that the new core is no worse than the old one on scenes neither has seen.

## Compared binaries

- **Old:** `runs/photo-measure/refine-heldout/pm-reconstruct.frozen`, the core
  tested in `PREREG_POSE_REFINEMENT.md`.
- **New:** built from the code below.

Both use default options. No marker reference is passed.

## Frozen code (SHA-256)

- `core/src/ffi.rs` `e54d52484ddbafc0a23f0593e5b8fd243a1c0359d49cf0fbae9c2a64d274a6fd`
- `core/src/geometry.rs` `0f74e97b8866019901030a62070159cfc921a63ec6252fb036f5238c26d4deed`
- `core/src/lib.rs` `dd88b2afa7b9e3341af5b2593a5c683638805bb91bd6cf62b1f3be88dd9071b3`
- `core/src/marker.rs` `2326c3da7b35a3ba3473c152f63b61a76eb01a9d3179eb6f821c8030f693fc89`
- `core/src/raster.rs` `fc8df30e07ad9bb0112906da70b63b021c56b4d4718a5e58400ce465d67cbc3b`
- `core/src/reconstruct.rs` `766833fc81dabc937ba03ba271b93b3a93cf15d3cc8d575120ee3ca2b79b94a1`
- `core/src/refine.rs` `ca1ea9da74c947c3eb3e49c9db97d42de77f7daa1febbe931af9d6a868b1dc81`
- `core/src/scale.rs` `5660c3a6ecb67d8869dea017dda3bdfb48bad6bab177d783a2f3b7ed01f777d4`
- `core/src/sift.rs` `ee1017f8ae4c1cf3225b5b5f9dc6a8e846ff6002779ff7389d18a4a4eb7ecd82`
- `photo-measure-vision-integration/scripts/compare_rust_native.py` `625cdb8c13e680b7cf700e8ee8caea0c477fd6635c0cf43790f418fb5e1dad1f`
- `photo-measure-vision-integration/scripts/score_bugfix_regression.py` `c8214f1112ad3d44a0fc6bd2cbb38fbe804d56644e46c3795d131c1584168460`

## Held-out set

- **Seeds:** 1111, 1212 and 1313 (never rendered); line and handheld paths; the
  six default scenarios. That is 36 cases.
- **AR stand-in poses:**
  - jitter: 5 mm, 0.3°;
  - drift: 3 mm and 0.15° per frame;
  - none: exact poses.
- **Runs:** `PM_SKIP_PYTHON=1`, one per binary per noise model.

## Criteria

All must hold, for each noise model. "Textured" means the baseline,
blur_noise and size_outlier scenes where both binaries reconstruct.

- **B1:** pure_rotation and missing_reference give the same status with the
  old and new binaries.
- **B2:** the new pooled off-surface share (points more than 50 mm from every
  true surface) is no more than 1 percentage point worse than the old one.
- **B3:** the new median of per-case median object error is at most 1.1 × old
  + 0.5 mm.
- **B5:** the new binary releases at least 90% as many points as the old one,
  over textured cases.
- **B4 (exact poses only):** no case gets worse by more than max(2 mm, 25%).

## Result (run 2026-11-21; `runs/photo-measure/bugfix-regression/score.txt`)

**PASSED.** All 13 checks were met, and no case was harmed under any noise model.

| Noise | Off-surface share (old → new) | Median object error (old → new) | Released points (old → new) |
|---|---|---|---|
| Jitter | 2.4% → 1.1% | 14.4 → 13.7 mm | 8,869 → 12,152 |
| Drift | 8.7% → 8.1% | 17.4 → 17.1 mm | 11,954 → 13,129 |
| Exact poses | 0.41% → 0.38% | 1.74 → 1.63 mm | 13,264 → 13,273 |

The only status change was seed1313-handheld/low_texture under jitter, which
moved from retake to reconstructed. Every textured case reconstructed in both
binaries (18 of 18 per noise model).
