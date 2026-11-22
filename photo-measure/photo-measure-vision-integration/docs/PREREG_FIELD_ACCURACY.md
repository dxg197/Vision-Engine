# Pre-registration: first field accuracy check on a real phone

Written 2026-11-21, before any field measurements were taken. David takes the
measurements with the iPhone app; a tape measure is the reference.

## What is tested

The free app's measurement methods on one real phone (iPhone 13 mini, no
LiDAR), in an ordinary home. This is a first field check, not a validation
study. One phone, one person, one home: the results describe this setting
only. They do not certify accuracy.

## Protocol

For each method, take at least **5 measurements of different things**. Do not
repeat the same item. For each one, record:

- what was measured;
- the tape-measure value;
- the app's value, and its range if one is shown;
- for photo methods, roughly how far the item is from the reference
  (for example "next to the paper" or "2 paper-widths away").

Rules:

- Use the tape to the nearest 1/8 in, along the same line the app measures.
- Report every measurement taken, including failures, refusals and
  "Unreliable" results. Never re-take a measurement because its result looked
  wrong. If the app refuses or cannot find the reference, record that as an
  outcome.

| Method | What to measure |
|---|---|
| M1 Object size, letter paper (detected or tapped) | Items on the same wall as the paper: frame widths and heights, outlet covers, the TV frame |
| M2 Object size, known length (2 points) | Items on the same wall, photographed square-on |
| M3 Live camera, distance to a floor point | Floor spots 4–15 ft away (mark them with tape) |
| M4 Live camera, distance to a wall | Walls 4–15 ft away, measured horizontally from the phone |
| M5 Live camera, height | Doors, cabinets, furniture 2–8 ft tall |
| M6 Height and angle | Bottom of a wall or object 5–15 ft away |

## Criteria (judged per method)

The relative error is |app − tape| / tape.

| # | Criterion | Threshold |
|---|---|---|
| A1 | Median relative error, M1 (results not marked Unreliable) | ≤ 3% |
| A2 | Median relative error, M2 | ≤ 5% |
| A3 | Median relative error, M3 and M4 (each separately) | ≤ 5% |
| A4 | Median relative error, M5 | ≤ 5% |
| A5 | Median relative error, M6 | ≤ 8% |
| A6 | M1: the tape value lies inside the app's shown range | in ≥ 60% of ranged results |
| A7 | No method gives an error above 25% without warning (Unreliable, rough, or a refusal) | 0 cases |

How each result is reported:

- **A6:** the shown range covers tap and corner error only, not lens
  distortion or paper curl. 60% is the level at which the range is a useful
  guide; it is not a statistical coverage claim.
- **Small samples:** a method with fewer than 5 recorded results is reported as
  incomplete, not as passed.
- **Failures:** they are reported as they came out, and the thresholds are not
  changed afterwards.
- **Descriptive:** errors by distance, and the refusal and "Unreliable" counts.

## Addendum (added 2026-11-21, still before any field measurement)

The 3D scan viewer was added after this plan was written, so it gets a method of
its own:

| Method | What to measure |
|---|---|
| M7 3D scan, point to point in the viewer | Distances between clear corners or marks on objects 2–6 ft across, scanned from 3–8 ft |

| # | Criterion | Threshold |
|---|---|---|
| A8 | Median relative error, M7 | ≤ 5% |

Pick dots that sit on the corner or mark you measured with the tape. If no dot
sits close to it, record "no usable dot" as an outcome.
