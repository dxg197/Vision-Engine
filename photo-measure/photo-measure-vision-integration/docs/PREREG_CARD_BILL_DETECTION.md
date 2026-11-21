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

## Frozen code (added before the held-out run)

To be filled with the SHA-256 of `core/src/reference.rs`, the generator and the
scorer.
