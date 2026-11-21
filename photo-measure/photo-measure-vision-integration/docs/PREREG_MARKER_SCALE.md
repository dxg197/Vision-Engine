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

## Result

Not yet run.
