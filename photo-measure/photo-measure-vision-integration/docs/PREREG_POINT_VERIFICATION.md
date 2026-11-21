# Pre-registration: multi-view point verification (held-out test)

Written 2026-11-21T06:35Z, **before** any held-out scene was generated or scored.
If a criterion fails, the failure is reported as is. The parameters below are not
retuned on these scenes; any later change needs new, unseen seeds.

## What was found on the development scenes (seed 20261120 only)

- Gross errors (points > 50 mm from any true surface near their observations) are
  wrong correspondences, not pixel noise. Re-triangulating them with the TRUE camera
  poses moves them only 5-20 mm.
- The main mechanism is scale-space phantoms: SIFT blob centres on blank surfaces
  (one had a perfectly flat 25x25 px window) whose position is set by edges at
  different depths. Under a sideways sweep a blend of two depths moves exactly like
  one point, so epipolar, reprojection and photometric checks all pass.
- Tried and rejected: photometric re-verification (small and scale-sized patches),
  feature size, local-contrast tests, and Shi-Tomasi corners with SIFT descriptors.
  Corners made it worse (off-surface 4.6% -> 10.6%).

## Frozen rule (code: `_verify_points` in `spatial_reconstruction.py`)

One precision target rho = 0.02 of the camera-to-point range:

1. at least 3 views;
2. max parallax >= 1/(f * rho) radians (f in pixels);
3. at least 3 other triangulated points within rho * range.

Passing points are released in `points`; the rest move to `withheld_points` with
reasons. Measurement eligibility needs >= 25 released points.

Code fingerprints (sha256):

- `photo_measure_vision/spatial_reconstruction.py` bafc81c2f822764f274b8dc4550a159c7ba392c4d2ec99e8b659ad033a73e5cf
- `photo_measure_vision/virtual_scene.py` a8f5e32e923512356cc77b68179707f861ddcbb988880328ffe90872f9782aa6
- `photo_measure_vision/virtual_benchmark.py` 27f14c689c240e918b29ecef5286b545c9c6d2f18025e206eb7dc01ebac7a97e

## Held-out set

Seeds 101, 202, 303 (new textures and noise) x all six scenarios x two camera paths:
`line` (the original sideways sweep) and `handheld` (new: seeded vertical and depth
wobble, aiming jitter, +/-6 deg roll). 36 cases. None of these seeds or the handheld
path was used during development.

"Before" for each case is every triangulated point of the same run (released plus
withheld), which is exactly what the unmodified pipeline released.

## Scoring

- Surface distance (`scripts/score_surface_distance.py`): for each point, the median
  over its observations of the distance to the nearest true surface point within 3 px
  of the observation. Covers every surface (objects, floor, wall, marker).
- Official evaluator (`virtual_benchmark.py`): object-point depth error and visible
  span error, unchanged except that withheld points are scored separately.

## Criteria (all must hold)

- C1: pooled over all reconstructed held-out cases, released points > 50 mm off-surface <= 1.0%;
  and <= 3% in every individual case.
- C2: in every textured case (baseline, size_outlier, blur_noise), no released point is > 100 mm off-surface.
- C3: in every reconstructed case, the official median object depth error of released points is no
  more than 2 mm worse than before; in textured cases the official maximum is <= 100 mm.
- C4: every pure_rotation and missing_reference case is still `retake`.
- C5: every textured case stays measurement-eligible (>= 25 released points).
- C6: in every textured case, the official visible-span relative error is <= 3% for every object.

Low-texture cases have no eligibility requirement: withholding them is acceptable.

## Result (scored 2026-11-21 with `scripts/score_heldout.py`; full table in the run log)

**Verdict as pre-registered: FAILED (C2 in 10 of 18 textured cases; C6 once). C1, C3, C4, C5 met.**

- C1 met: pooled released points > 50 mm off-surface 32/8319 = 0.38% (before: 5.0-15.8% per case); every case <= 1.8%.
- C2 failed: 26 released points in 10 textured cases are 117-529 mm off-surface by the pre-registered metric (3 more, in low_texture cases, are outside C2).
- C3 met: released object-depth medians equal or better in every case; worst official object-point error 25-83 mm (before: up to 754 mm).
- C4 met: all 12 rotation-only and missing-reference cases asked for a retake.
- C5 met: all 18 textured cases stayed measurement-eligible.
- C6 failed once: seed202-handheld/baseline visible-span error 3.6% (limit 3%).

Caveat found while scoring: the low_texture scene has no textures, so the seed does not change it; its
`line` variant renders identically to the development scene and is not a held-out test. Its `handheld`
variants are new.

### Post-hoc (NOT pre-registered; explains, does not overturn, the verdict)

All 29 released points > 100 mm by the pre-registered metric (26 textured, 3 low_texture) lie 5.6-25.8 mm from the nearest true surface anywhere in the scene
(`nearest true surface` = distance to the analytic boxes, floor and wall). They sit just beside box
silhouettes: their 3D neighbours are accurate (3-13 mm) but the pixels they were seen at look past the
edge at a surface behind. Most are on the straight `line` sweep. Any rule change to address them must be
tested on new seeds, not these.
