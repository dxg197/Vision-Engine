# Pre-registration: marker scale check for AR poses (held-out test)

Written 2026-11-21, before the scale check has run on any held-out scene.

## What is tested

An AR session can get metric scale wrong, and the images cannot show it.
The optional check guards against this:

- The phone shows a printed DICT_4X4_50 marker whose side length is known.
- `core/src/marker.rs` (pure Rust) detects the marker in each frame.
- `core/src/scale.rs` triangulates its four corners with the refined AR poses.
- It compares six side estimates with the printed size: the four sides, and
  the two diagonals divided by √2.

The check gives one of three verdicts:

| Verdict | Condition | Effect |
|---|---|---|
| `inconsistent` | Ratio differs from 1 by more than 2% | Status becomes `retake` (reason `ar_scale_disagrees_with_reference`) |
| `not_checked` | Fewer than 2 tracked views, too small, duplicate ID, corner not triangulated, or shape spread above 3% | Not blocking |
| `consistent` | Otherwise | — |

The check never rescales anything.

## Development observations (seed 20261120 only, jitter noise)

| AR scale | Result |
|---|---|
| 1.00 | 4 of 4 marker scenes consistent; ratio error 0.02–1.37% |
| 1.03, 1.05, 0.95 | 4 of 4 flagged at each scale |

Other dev results:

- **missing_reference** gave `not_checked`.
- **pure_rotation** gave `not_checked` (corner not triangulated).
- **Rust detector against OpenCV ArUco:** both found the marker in the same 40
  of 48 frames. Mean corner bias against the true projection was ≤ 0.1 px, and
  side-length ratio was 0.9985 ± 0.0067.

## Frozen code (SHA-256)

- `core/src/marker.rs` `7831077115c357bf448f58b76818710deda76fccf1770329a0dbf94e29fc5955`
- `core/src/scale.rs` `2cf753f36b422b4bc6e414684d9d7800c758d40005bf659913f963cc197ac2ae`
- `core/src/reconstruct.rs` `8f52562e06aca55bc6f134d05e7fe0f568df26222dde5fb1f946aeabbbbb872e`
- `core/src/refine.rs` `a4845db449594735a1c0a06585af8feef1f5dbba6d304c1c415a4c48f4bfc566`
- `scripts/compare_rust_native.py` `c7ddcba20bb5359b769d1814889da1c7a51af0c56d35040d816b24d477d20053`
- `scripts/score_scale_heldout.py` `b7dad368cdd9389940cb4e645c48e3708557532a133975bd9e861f32d5c2dcff`

## Held-out set

These are the 36 scenes rendered for `PREREG_POSE_REFINEMENT.md`:

- seeds 404, 505 and 606;
- line and handheld camera paths;
- six scenarios each.

The scale check has never run on them.

**AR stand-in poses:**
- Jitter noise (5 mm, 0.3°), with camera centres multiplied by the AR scale:
  1.00, 1.05 and 0.95.
- Descriptive only: drift noise at 1.00.

Options are the defaults (refinement on), with `PM_REFERENCE=1`.

## Criteria

All must hold. "Marker cases" means the baseline, blur_noise, low_texture and
size_outlier scenes, 24 in total.

- **S1:** at AR scale 1.00, no case is flagged `inconsistent`.
- **S2:** at 1.05 and at 0.95, every marker case that is checked is flagged
  `inconsistent`.
- **S3:** at 1.00, the check runs (verdict other than `not_checked`) in at
  least 90% of marker cases.
- **S4:** every missing_reference case is `not_checked`.
- **S5:** at 1.00, the median |ratio − 1| across checked cases is at most 0.75%.

## Result v1 (run 2026-11-21; `runs/photo-measure/scale-heldout/score.txt`)

**FAILED.** Four of five criteria were missed.

| Criterion | Outcome |
|---|---|
| S1 no false alarm at 1.00 | **FAIL**: 5 of 21 checked cases flagged at the true scale |
| S2 all checked cases flagged at ±5% | **FAIL**: 2 cases missed |
| S3 check runs in ≥ 90% of marker cases | **FAIL**: 21 of 24 |
| S4 missing_reference never checked | PASS |
| S5 median ratio error ≤ 0.75% | **FAIL**: 1.31%, max 4.6% |

### Post-hoc (not pre-registered)

**The marker detector is not the cause.** With the true poses, the Rust
corners give a ratio within 0.25% of the truth in every case.

**The error comes from the AR pose noise.** With 5 mm and 0.3° per frame, a
0.45 m sweep and the marker about 1.7 m away, ratio errors reach ±4%. The
refined poses do no better.

**A leave-one-view-out spread underestimates the error** (RMS z = 4.5).
Refinement makes the poses agree with each other. Their common scale stays
where the AR prior puts it, so dropping one view changes little.

**Theory predicts the error.** The common-scale uncertainty is about
σ_center / √(Σ|Cᵢ − C̄|²), roughly 1.4% at 5 mm, against 1.9% RMS observed.

**Conclusion:** at this sweep length, a fixed 2% tolerance is below the noise
floor.

## v2 rule (pre-registered 2026-11-21, before rendering its held-out scenes)

**The rule:**

- σ_ratio = √(σ_prior² + σ_jackknife²), where:
  - σ_prior = 0.01 m / √(Σ|Cᵢ − C̄|²), using the refinement prior;
  - σ_jackknife is the leave-one-view-out spread.
- `verified_within` = max(2%, 3σ_ratio).
- If `verified_within` exceeds 10%, the verdict is `not_checked`, reason
  `camera_sweep_too_short_for_scale_check`.
- Otherwise the verdict is `inconsistent` when |ratio − 1| > `verified_within`.

The report states `verified_within`, so the app can say "scale verified to
±x%".

**Development results on seed 20261120 (jitter):**

- At 1.00: all 4 marker scenes consistent, with `verified_within` 7.3–8.1%.
- At 1.15 and at 0.85: all 4 flagged at each scale.

**Frozen code (SHA-256):**

- `core/src/marker.rs` `7831077115c357bf448f58b76818710deda76fccf1770329a0dbf94e29fc5955`
- `core/src/scale.rs` `f91885d5eec6bc1c2d0ff8deee1026187efabe53117a0423e7e1aa98904c2b57`
- `core/src/reconstruct.rs` `8f52562e06aca55bc6f134d05e7fe0f568df26222dde5fb1f946aeabbbbb872e`
- `core/src/refine.rs` `a4845db449594735a1c0a06585af8feef1f5dbba6d304c1c415a4c48f4bfc566`
- `scripts/compare_rust_native.py` `c7ddcba20bb5359b769d1814889da1c7a51af0c56d35040d816b24d477d20053`
- `scripts/score_scale_heldout_v2.py` `d839a1746bea38461c87a5a0e8cff0c66935306deea60b4789c2845df21c8bf7`

**Held-out set:**

- Seeds 707, 808 and 909 (never rendered); line and handheld paths; the six
  default scenarios. That is 36 cases.
- Jitter noise at AR scale 1.00, 1.05, 0.95, 1.15 and 0.85.
- Drift noise at 1.00.
- `PM_REFERENCE=1` and default options for every run.

**Criteria (all must hold; marker cases are baseline, blur_noise, low_texture
and size_outlier, 24 in total):**

- **T1:** no `inconsistent` verdict at 1.00, under jitter or drift.
- **T2:** at 1.15 and 0.85, every checked marker case is `inconsistent`.
- **T3:** at 1.00, 1.05 and 0.95, |ratio / true scale − 1| ≤ `verified_within`
  in at least 95% of checked runs.
- **T4:** every missing_reference case is `not_checked`.
- **T5:** at 1.00 under jitter, the check runs in at least 80% of marker cases.

**Reported without a criterion:** the detection rate at ±5%, and the median of
`verified_within`.

## Result v2 (run 2026-11-21; `runs/photo-measure/scale2-heldout/score.txt`)

**PASSED.** All five criteria were met.

| Criterion | Outcome |
|---|---|
| T1 no false alarm at the true scale | 0 false alarms, under jitter and drift |
| T2 gross errors flagged | Every checked case at 1.15 and 0.85 |
| T3 reported bound covers the true error | 63 of 63 checked runs |
| T4 missing_reference never checked | Met |
| T5 check runs at the true scale | 21 of 24 marker cases |

Of the 3 marker cases not checked:
- one had a sweep too short for the check;
- two were low_texture scenes where a marker corner could not be triangulated.

**What it means:** the check is honest but coarse. The median `verified_within` is
7.3%, so it catches gross AR scale failures of around 10% or more. Errors of
±5% are mostly within its bound: only 3 of 42 were flagged.

To verify scale more tightly, a capture needs one of:
- a longer sideways sweep;
- the marker closer to the camera;
- AR poses better than the conservative 1 cm prior.

The app must show "scale verified to ±x%" from `verified_within`. It must
never show a bare "verified".
