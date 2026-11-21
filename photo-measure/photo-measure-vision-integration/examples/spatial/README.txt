Synthetic moving-camera fixture

Eight perspective-rendered RGB views contain a 0.2 m reference and three textured planar surfaces at z=0.18, 0.35 and 0.48 m in the reference world frame. The camera translates 0.36 m. Calibration matches the exact 960 by 640 raster. The MP4 is a deterministic test input, not footage from a phone.

Masks are synthetic ground truth labels 1, 2 and 3 for surfaces A, B and C. They test the Vision Engine mask interface; no detector weights are included. Reference poses must be recovered from RGB by the default reference workflow. Ground-truth native poses are supplied only for explicit native-pose tests.

The separate printable marker.svg has a 100 mm intended black-square edge, matching the app default. Verify its actual printed size and enter that dimension. The synthetic scene and config.json use a 200 mm reference.
