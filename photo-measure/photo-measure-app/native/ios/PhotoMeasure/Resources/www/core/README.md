# Shared measurement geometry

`measurement.js` has no external dependencies. Load it as a script to obtain the browser global `MeasurementCore`, or use `require('./measurement.js')` from Node. `planar.js` exposes the previous `PhotoGeometry` browser global and a CommonJS export. Neither module loads a model or makes network requests.

All physical inputs and outputs use meters, square meters, or cubic meters. Inputs must be finite numeric values, not numeric strings. Functions throw readable `Error` messages for invalid inputs. They do not mutate their inputs. The geometric models do not establish real-camera accuracy.

## Reference based photo measurement

```js
const calibration = PhotoGeometry.calibrateRectangle(corners, widthM, heightM);
const {length, extrapolated, uncertainty, low, high} = PhotoGeometry.measure(calibration, a, b, {sigmaPx: 1.5});
const {area, extrapolated: outside, uncertainty: areaUncertainty} = PhotoGeometry.measureArea(calibration, imageOutline);
const world = PhotoGeometry.mapPoint(calibration, imagePoint);
const areaM2 = PhotoGeometry.polygonArea(worldPolygon);
```

Four corners must correspond in order to `(0,0)`, `(widthM,0)`, `(widthM,heightM)`, and `(0,heightM)`. The reference and measured features share one flat plane. The reference may appear tilted. The mapping corrects planar perspective but does not remove lens distortion. `extrapolated` is true if any measured point lies outside the reference quadrilateral.

`uncertainty` propagates tap error: each reference corner and each measured point is shifted by `-sigmaPx` and `+sigmaPx` image pixels along x and along y, one coordinate at a time (the reference is recalibrated for corner shifts); the larger change per coordinate is combined in quadrature. `low`/`high` are `max(0, value - uncertainty)` and `value + uncertainty`. `sigmaPx` defaults to `PhotoGeometry.DEFAULT_TAP_SIGMA_PX` (1.5). All three are `null` when a shifted input can no longer be calibrated or mapped (for example, a shift crosses the perspective horizon): the result is then unbounded. This is a first-order bound on tap placement only; it does not include lens distortion, a wrong reference size or a non-planar surface. The app shows results whose uncertainty exceeds 10% of the value as unreliable.

`polygonArea` requires 3 to 1000 distinct corners ordered around one simple outline. Repeated corners, backtracking, self-intersections, self-touching edges and zero-area outlines are rejected with the same tests as `roomFromPoints`. `measureArea` maps an image outline to the reference plane, applies those checks, and reports the area with the same `extrapolated` flag and tap-error interval as `measure`.

## Range from a known front facing segment

```js
const result = MeasurementCore.knownTargetRange({
  a: {x: 400, y: 480},
  b: {x: 900, y: 480},
  knownLengthM: 1,
  intrinsics: {fx: 1000, fy: 1000, cx: 640, cy: 480, width: 1280, height: 960},
  imageWidth: 1280,
  imageHeight: 960
});
// result: {depthM, slantRangeM, midpointCameraM: {x,y,z},
//          midpointCoordinateSystem, assumptions}
```

The target segment must be parallel to the image sensor, so both endpoints have the same optical-axis depth. Rotation within the photo is allowed; tilting the segment toward or away from the camera is not. The algorithm normalizes horizontal and vertical endpoint differences independently by `fx` and `fy`, then divides physical segment length by normalized image length.

`depthM` is optical-axis depth. `slantRangeM` is straight-line camera-to-segment-midpoint distance. `midpointCameraM` uses camera coordinates **X right, Y down, Z forward**; the returned `midpointCoordinateSystem` explicitly names this as `camera-x-right-y-down-z-forward`. It is not in the native AR world's Y-up coordinate frame.

The intrinsic calibration must match image dimensions exactly. Correct dimensions alone cannot prove correct lens, crop, focus, zoom, orientation, or distortion correction; callers must preserve this provenance. Points are continuous image coordinates inside `[0,width]` and `[0,height]`. Reference segments shorter than 8 original image pixels are rejected as an operational quality gate, not a universal physical limit.

## Approximate focal scale helper

```js
const intrinsics = MeasurementCore.calibrateFocalFromFrontoparallel({
  knownLengthM: 0.5, depthM: 2,
  a: {x: 400, y: 400}, b: {x: 650, y: 400},
  imageWidth: 1280, imageHeight: 960
});
```

Returns `{fx,fy,cx,cy,width,height,method,isApproximate,assumptions}`. The example returns `fx=fy=1000`. It assumes square pixels, zero skew, and an image-center principal point. The supplied `depthM` must be optical-axis depth, not a slanted tape distance to an off-axis target. This is a one-reference focal estimate, **not a full camera or distortion calibration**. Do not silently label it a factory-calibrated camera profile.

## Ground distance from camera height and viewing angle

```js
const result = MeasurementCore.groundRange({
  cameraHeightM: 1.5, depressionDeg: 15,
  heightUncertaintyM: 0.05, angleUncertaintyDeg: 1
});
// {horizontalM, slantM,
//  interval: {horizontalLowM,horizontalHighM,slantLowM,slantHighM},
//  intervalKind: 'deterministic-input-bounds', assumptions}
```

Depression is positive downward from horizontal and refers to the target viewing ray. Camera height is measured to the optical center above the target's horizontal ground plane. `horizontalM` is distance over that plane; `slantM` is distance along the viewing ray. These are distinct quantities.

Optional height and angle uncertainties default to zero and are treated as bounded input errors. The interval evaluates worst-case combinations within those bounds. It is **not** a statistical confidence interval and does not automatically include ground slope, sensor alignment errors, target selection, or lens distortion.

The angle and its lower bound must be at least 1 degree. Bounds crossing the horizon, reaching nonpositive camera height, or exceeding 90 degrees are rejected. The 1-degree cutoff is an explicit conditioning guard; it is not a claim that longer ranges are physically impossible.

## 3D point distance and rectangular boxes

```js
const lengthM = MeasurementCore.distance3D(a, b);
const box = MeasurementCore.boxFromEdges(origin, xEnd, yEnd, zEnd, {
  orthogonalityToleranceDeg: 5
});
// {widthM, heightM, depthM, volumeM3, edgeAnglesDeg,
//  orthogonalityMaxErrorDeg, assumptions}
```

For boxes, select one corner and the three adjacent corners. The `xEnd` edge is width, `yEnd` is height, and `zEnd` is depth. These are local box axes; a box may be rotated relative to the world. Edges must be mutually perpendicular within the supplied angular tolerance (default 5 degrees; allowed 0 to 20). Volume models a rectangular box using the product of its edge lengths. It is not a general curved-object volume estimator.

## Room floor area and volume

```js
const room = MeasurementCore.roomFromPoints(points, {
  heightM: 2.5,
  levelToleranceM: 0.02
});
// {floorAreaM2, perimeterM, wallLengthsM, heightM, volumeM3,
//  floorElevationM, assumptions}
```

Points must be ordered around one simple floor boundary, in a **right-handed Y-up** metric world frame. X/Z define the floor. Concave rooms are allowed. Duplicate vertices, repeated first/last vertex, self-intersections, self-touching edges, backtracking, nonlevel points, and zero-area polygons are rejected. Default maximum Y spread is 2 cm. Accepted small Y variation is projected onto a horizontal plane rather than inflating wall lengths.

`heightM` may be omitted or null; volume then is null. When provided, height is assumed constant over the room. The function does not infer a ceiling from floor points or handle holes/multiple floor regions. Captures are limited to 1000 points to bound quadratic polygon-validation work.

## Capture envelope

```js
const validated = MeasurementCore.validateCapture({
  schemaVersion: '1.0',
  sessionId: 'capture-001',
  coordinateSystem: 'right-handed-y-up',
  units: 'm',
  tracking: 'normal',
  timestamp: '2026-01-01T12:00:00.000Z',
  source: 'arkit',
  cameraPosition: {x: 0, y: 1.5, z: 0},
  points: [{x: 1, y: 0, z: -2}]
});
```

Returns a sanitized deep clone of the supported fields, not a Boolean. Sources are `arkit`, `arcore`, `manual`, and `synthetic`. Timestamp must be ISO 8601 with a timezone. Session IDs must be 1–128 ASCII letters, digits, periods, colons, underscores, or hyphens, starting with a letter or digit.

The app and native box capture order is **origin, width endpoint, depth endpoint, height endpoint**. The `examples/core-box-capture.json` fixture follows this order. The UI must call `boxFromEdges(points[0], points[1], points[3], points[2])` because the math API uses local X, Y, Z order (width, height, depth). This ordering distinction is intentional and must be preserved when building another adapter.

Optional unit surface normals may appear as `normal: {x,y,z}` on the capture or individual points. Optional point timestamps, session IDs, and normal-tracking fields are preserved. Explicit per-point `sessionId`, `tracking`, `coordinateSystem`, `units`, and `source` must agree with the envelope. Unknown metadata is not copied. The caller must not silently merge points across session resets; absent per-point provenance cannot be reconstructed by validation.

`tracking: 'normal'` is a capture-admission state, not a precision guarantee. Manual and synthetic sources remain explicitly labeled and must never be represented as measured camera data. Input field validation does not authenticate a capture or attest its physical accuracy.

## Tests

From the package root, run `node tests/core.test.cjs`. Tests use independently specified synthetic geometry, including known camera projections, nonuniform focal lengths, off-axis range, uncertainty extrema, rotated boxes, concave rooms, invalid inputs, mixed capture sessions, and browser-global loading.
