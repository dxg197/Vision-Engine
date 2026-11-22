# Pre-registration: credit-card and US-banknote reference detection (held-out test)

Criteria written 2026-11-21, before any card or banknote detector code exists.
Frozen code fingerprints and the dev results are added in a second commit, made
before the held-out run.

## What is tested

Diamond Mobile asked for two more references in `core/src/reference.rs`:

- an ID-1 card (a credit card), 85.60 × 53.98 mm with 3.18 mm corner radius;
- a US banknote, 156 × 66.3 mm.

The paper detector looks for bright, near-white regions with sharp corners, so
it cannot find either. Cards are coloured, glossy and rounded. Banknotes are
green or grey and printed edge to edge. Both need an edge-based quadrilateral
finder that allows for rounded corners.

The rule matches the paper detector: return nothing rather than a wrong
reference. A wrong match silently scales every measurement, so false matches
are judged far more strictly than misses.

## Synthetic renders (dev and held-out use the same generator)

- **Raster and camera:** 1024 px longest side (the Diamond limit), random
  portrait or landscape.
- **Reference size:** 4–25% of the image area.
- **Pose:** in-plane rotation 0–360°, tilt 0–40° from facing the camera.
- **Lighting:** brightness gradient, with a soft shadow in 30% of renders.
- **Image degradation:** 0–1.5 px blur, sensor noise, and JPEG quality 70–95.
- **Card faces:** solid, gradient or patterned colours, including white and
  near-black. 30% have an embossed number band and a chip. Corners are rounded
  at the true radius.
- **Banknote faces:** procedurally printed patterns: a green or grey
  background, fine guilloche lines, a portrait-like dark oval, borders and
  numerals. These are not reproductions of real notes.
- **Backgrounds:** wood grain, fabric weave, desk laminate, granite speckle,
  and paper.
- **Negatives, which must return nothing:**
  - no reference at all;
  - distractor rectangles: a phone with a black screen and rounded 19.5:9
    corners, a book cover (about 1.5), a sticky note (1.0), a business card
    (1.75 at 89 × 51 mm), a coaster (round), a playing card (1.4 with rounded
    corners), a TV-remote outline;
  - a card or banknote cut off by the image border.

**Outcomes for each render:**

- **Hit:** the right reference, with corner RMS error ≤ 3 px against the true
  projection. For a rounded card, the truth is the intersection of its straight
  edges.
- **Wrong:** any other returned reference or quad, including the right
  reference with corner RMS above 3 px.
- **Miss:** nothing returned.

## Criteria (all must pass)

| # | Criterion | Threshold |
|---|---|---|
| C1 | Card hit rate (positives, all backgrounds) | ≥ 80% |
| C2 | Banknote hit rate | ≥ 70% |
| C3 | Wrong outcomes among all positive renders (cards + banknotes) | ≤ 1% |
| C4 | Any detection on negative renders (including distractors) | ≤ 2% |
| C5 | Business card reported as an ID-1 card | ≤ 5% of business-card negatives |
| C6 | Paper fixtures unchanged: letter, A4 and legal results identical to before | 100% |

**Reporting rules:**

- Descriptive results: hit rate by background, tilt bin, size bin and face
  type, and median corner error.
- Failure is reported as it comes out. Thresholds are not retuned after the
  held-out run.

**C5 rationale:** a business card (89 × 51 mm, aspect 1.745) differs from an
ID-1 card (aspect 1.586) by 10% in aspect. Under tilt, without intrinsics, the
two can be confused. C5 bounds that confusion. The result report must show
both cases, with intrinsics and without.

## Seeds

- **Dev:** 1–2000.
- **Held-out:** 900001–902000, never rendered before the frozen commit. That is
  2000 renders: 700 cards, 700 banknotes and 600 negatives.

## Clarifications made before the held-out run

Decided 2026-11-21, after the first dev results (seeds 1–2000) showed the
no-intrinsics mode failing C1, C2 and C3, and before any held-out seed was
rendered:

1. **C1–C4 are judged in the with-intrinsics mode only.** Diamond Mobile
   always has camera intrinsics. Each render is run with its true intrinsics
   for the verdict.
2. **Without intrinsics, cards and banknotes are refused.** The shipped
   behaviour is narrowed: `detect_reference` with `id1_card` / `us_banknote`
   and no `intrinsics` returns `{"ok": null, "reason": "card and banknote
   references need camera intrinsics"}` and does not guess from the image
   aspect (this also removes a legal-paper-shaped outline, aspect 1.647,
   matching as an ID-1 card). The scorer still runs every render without
   intrinsics and reports, descriptively, how many were refused for that
   reason; any reference returned there would be listed.
3. **No threshold is relaxed.** C1–C6 and their thresholds are unchanged. C5
   is still reported for both modes; without intrinsics it is 0 by
   construction.

After these decisions there was one more development round on dev seeds
1–2000 only (more card recall on granite and patterned faces; more margin on
C3, preferring refusals to wrong answers). The generator was not changed. The
scorer was changed only to apply clarification 1 (verdicts from the
with-intrinsics mode, the no-intrinsics mode labelled descriptive, and the
refusal count added); no scoring bug was found. The frozen fingerprints and
dev results below are those of the re-frozen code.

## Frozen code (added before the held-out run)

SHA-256 of the re-frozen code, taken 2026-11-21 before any held-out seed was
rendered (the first freeze was never committed or run on held-out seeds):

| File | SHA-256 |
|---|---|
| `core/src/reference.rs` (detector and matching) | `c4fd6e48e789786d7ecb02f26d9a12fe8adaeaf13b24648aab75f81df7b009b4` |
| `scripts/render_card_bill.py` (generator) | `228f686ce8dcd37d896ae53bed5401a7077a5e4fb9aeaa352839896711f01508` |
| `scripts/score_card_bill.py` (scorer) | `85708f8a27c779187dace3a70e59fb7da7eda674ab99c46b40595bbaff580727` |
| `core/examples/reference_eval.rs` (runs the detector on the renders) | `96ff53b1ef39b50a8050a78edfcf6f1c92e8fa8255422136c6c64d69b3e688e8` |
| `docs/verification/card_bill_paper_baseline.jsonl` (C6 baseline, paper results before the change, from `0df08a6`) | `3cd8e2dd6f2928a011fef04f33b5aa9fc1fbf7f6a286d0180afec5898f728521` |

**Held-out procedure (after the freeze commit only):**

```
python scripts/render_card_bill.py --out <DIR> --first 900001 --last 902000 --held-out
cd ../core
cargo run --release --features cli --example reference_eval -- renders <DIR> 900001 902000 <RESULTS>
cargo run --release --features cli --example reference_eval -- paper <PAPER_NOW>
cargo test --release --test paper_parity && cargo test --release --no-default-features --test paper_parity
cd ../photo-measure-vision-integration
python scripts/score_card_bill.py --renders <DIR> --results <RESULTS> --first 900001 --last 902000 \
    --paper-baseline docs/verification/card_bill_paper_baseline.jsonl --paper-now <PAPER_NOW> --paper-tests-passed
```

**Protocol details fixed by the frozen code** (the criteria above are unchanged):

- Every render is run through `detect_reference` with `references: ["id1_card",
  "us_banknote"]` and `profile: "diamond-mobile"`, once with the render's true
  intrinsics and once without. C1–C5 are judged on the with-intrinsics runs
  (see the clarifications above); the no-intrinsics runs are reported
  descriptively (refusal count).
- Generator choices the spec left open: 4:3 raster (1024 × 768 or 768 × 1024);
  focal length 0.75–1.25 × 1024 px, principal point within 1 % of the centre;
  tilt uniform in 0–40° about a random in-plane axis; area measured on the
  straight-edge rectangle; blur is a Gaussian with sigma 0–1.5 px; noise
  sigma 1–4 levels; brightness gradient amplitude 10–50 % with exposure
  0.85–1.1; shadow blur sigma 4–12 px, offset up to 12 px, darkening 25–50 %;
  cut-off references have 15–50 % of their area outside the image; distractors
  use the same 4–25 % area and pose rules, one per negative render, and occur
  only in negatives; banknote 156 × 66.3 mm as written above (the detector's
  table uses 155.956 × 66.294 mm, 0.03 % different). Of every 20 consecutive
  seeds from 1 mod 20, 7 are cards, 7 banknotes and 6 negatives, and the
  negatives cycle through ten types (none, phone, book, sticky note, business
  card, coaster, playing card, TV remote, cut card, cut banknote): 60 of each
  per 2000 seeds, the same split for dev and held-out.
- Corner RMS is the minimum over the four cyclic starts of the clockwise
  corners (corner order is not part of a hit).
- C6 is checked as: `detect_reference` output on every paper fixture (default
  request, the fixture's tap, and its intrinsics) byte-identical to the
  baseline above, and the paper parity tests passing in both the parallel and
  serial builds.

## Dev results (seeds 1–2000; not the held-out test)

Re-frozen detector as above, after the clarifications. Detection takes a
median 28 ms per call with intrinsics (max 227 ms; release build, 1024 px);
without intrinsics a card or banknote request returns at once.

| # | Threshold | With intrinsics (judged) |
|---|---|---|
| C1 card hit rate | ≥ 80 % | 68.6 % (480 / 700) — fail |
| C2 banknote hit rate | ≥ 70 % | 77.4 % (542 / 700) — pass |
| C3 wrong among positives | ≤ 1 % | 0.36 % (5 / 1400, all banknotes) — pass |
| C4 detections on negatives | ≤ 2 % | 0 % (0 / 600) — pass |
| C5 business card as ID-1 | ≤ 5 % | 0 % (0 / 60) — pass |
| C6 paper unchanged | 100 % | pass: outputs byte-identical to the baseline, parity tests pass (serial and parallel) |

Without intrinsics (descriptive): all 2000 renders refused with "card and
banknote references need camera intrinsics"; no reference returned, so C5
without intrinsics is 0 / 60.

Median corner RMS of hits: card 0.06 px, banknote 0.09 px. The serial build
(`--no-default-features`) gave output identical to the parallel build on all
2000 dev renders in both modes.

Descriptive, with intrinsics (hit rate):

- Cards by background: fabric 73 %, granite 31 %, laminate 80 %, paper 83 %,
  wood 72 %. By face: solid 83 % (with emboss and chip 89 %), gradient 82 %
  (85 %), patterned 42 % (32 %). White faces 54 %, gold 58 %. By tilt: 0–10°
  68 %, 10–20° 66 %, 20–30° 71 %, 30–40° 69 %. By size: 4–8 % 65 %, 8–12 %
  68 %, 12–18 % 67 %, 18–25 % 72 %.
- Banknotes by background: fabric 85 %, granite 78 %, laminate 69 %, paper
  66 %, wood 90 %. Green 77 %, grey 77 %. By tilt: 78 %, 84 %, 77 %, 72 %. By
  size: 71 %, 77 %, 79 %, 80 %.

Compared with the first freeze (same dev seeds, with intrinsics): C1 67.0 % →
68.6 %, C2 77.9 % → 77.4 %, C3 1.00 % → 0.36 %, C4 0.17 % → 0 %. Changes in
the second round: edge refinement averaged over ±3 px along the edge; the
outermost check requires a candidate outer edge to be found consistently
along the whole edge and uses a lower floor scaled to the background's own
gradient; a minimum outline score of 0.5; card and banknote aspect
tolerance with intrinsics 0.8 % (was 1.2 %); 64 candidate lines (was 48).
The detector still fails C1 on dev. Most card misses never get a candidate
outline: the four edges of cards on granite or with patterned faces do not come out
as lines, so no outline is proposed. The remaining wrong answers are
banknotes whose sides mix the paper edge and the printed border band in a
combination that happens to have the note's aspect.

## Held-out results (seeds 900001–902000)

Run 2026-11-21 on the frozen commit `9355829`, exactly as in the held-out
procedure above: 700 cards, 700 banknotes, 600 negatives, each run with its
true intrinsics (judged) and without (descriptive). Nothing was changed after
the results were seen; the five frozen files' SHA-256s matched the table above
before and after the run. No step crashed.

| # | Criterion | Threshold | Held-out (with intrinsics) | Verdict |
|---|---|---|---|---|
| C1 | Card hit rate | ≥ 80 % | 66.1 % (463 / 700; 237 missed, 0 wrong) | **FAIL** |
| C2 | Banknote hit rate | ≥ 70 % | 78.0 % (546 / 700; 149 missed, 5 wrong) | PASS |
| C3 | Wrong among positives | ≤ 1 % | 0.36 % (5 / 1400, all banknotes, corner RMS 10–22 px) | PASS |
| C4 | Any detection on negatives | ≤ 2 % | 0.17 % (1 / 600: a business card reported as `us_banknote`) | PASS |
| C5 | Business card as ID-1 | ≤ 5 % | 0 % (0 / 60) | PASS |
| C6 | Paper fixtures unchanged | 100 % | outputs byte-identical to the baseline; parity tests pass (parallel and serial) | PASS |

**Overall verdict: FAIL** (all criteria must pass; C1 fails).

Without intrinsics (descriptive): all 2000 renders were refused with "card and
banknote references need camera intrinsics"; no reference was returned (C5
without intrinsics 0 / 60).

Median corner RMS of hits: card 0.07 px, banknote 0.09 px. Detection time with
intrinsics: median 51 ms, max 475 ms (release build, 1024 px; the laptop was
under heavy load from other processes during the run, so these times are
higher than the 28 ms measured on dev).

Descriptive, with intrinsics (hit rate, n in brackets):

- Cards by background: fabric 73 % (157), granite 32 % (132), laminate 81 %
  (119), paper 82 % (157), wood 61 % (135). By face: solid 81 % (137), solid
  with emboss and chip 74 % (62), gradient 76 % (164), gradient with emboss
  79 % (80), patterned 45 % (183), patterned with emboss 50 % (74). By colour:
  blue 67 %, gold 54 %, green 78 %, navy 77 %, near-black 67 %, orange 69 %,
  purple 64 %, red 65 %, silver 59 %, white 61 %. By tilt: 0–10° 68 %, 10–20°
  64 %, 20–30° 69 %, 30–40° 62 %. By size: 4–8 % 63 %, 8–12 % 67 %, 12–18 %
  63 %, 18–25 % 71 %.
- Banknotes by background: fabric 93 % (137), granite 75 % (122), laminate
  70 % (155), paper 63 % (140), wood 90 % (146). Green 80 % (333), grey 76 %
  (367). By tilt: 0–10° 81 %, 10–20° 83 %, 20–30° 74 %, 30–40° 74 %. By size:
  4–8 % 69 %, 8–12 % 76 %, 12–18 % 78 %, 18–25 % 88 %.
- Negatives by type (detections / 60): none 0, phone 0, book 0, sticky note 0,
  business card 1 (as `us_banknote`), coaster 0, playing card 0, TV remote 0,
  cut card 0, cut banknote 0.

Held-out results track the dev results closely (dev: C1 68.6 %, C2 77.4 %, C3
0.36 %, C4 0 %). The detector is reliable when it answers (no wrong card,
0.36 % wrong banknotes) but misses a third of cards, mostly on granite, on
wood, and with patterned faces. Card and banknote references therefore do not
meet the pre-registered bar; per the reporting rules, thresholds are not
retuned after this run.

## Outcome

The pre-registered test FAILED (C1). As decided before the run, card and
banknote references are switched off in the shipped crate: `detect_reference`
and `pm_detect_reference` refuse `id1_card` and `us_banknote` with the message
"id1_card and us_banknote references are switched off: they failed their
pre-registered held-out test; use a sheet of paper". Banknotes passing C2 on
their own is not used to enable them: that would be a decision made after seeing
the result. The detector stays in the code behind the `experimental-cards`
Cargo feature for research. Reproducing the run needs that feature
(`--features cli,experimental-cards`). Any future attempt needs a new
pre-registration with new held-out seeds.
