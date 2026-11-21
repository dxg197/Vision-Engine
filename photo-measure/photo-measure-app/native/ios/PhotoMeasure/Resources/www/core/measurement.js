/* Photo Measure: dependency-free metric geometry. See README.md for conventions. */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.MeasurementCore = api;
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const DEG = Math.PI / 180;
  const MIN_DEPRESSION_DEG = 1;
  const MIN_REFERENCE_SPAN_PX = 8;
  const MAX_CAPTURE_POINTS = 1000;
  const SOURCES = Object.freeze(['arkit', 'arcore', 'manual', 'synthetic']);

  function finite(value, name) {
    if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`${name} must be a finite number.`);
    return value;
  }
  function positive(value, name) {
    finite(value, name);
    if (value <= 0) throw new Error(`${name} must be greater than zero.`);
    return value;
  }
  function nonnegative(value, name) {
    finite(value, name);
    if (value < 0) throw new Error(`${name} must not be negative.`);
    return value;
  }
  function object(value, name) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${name} must be an object.`);
    return value;
  }
  function point3(value, name = 'Point') {
    object(value, name);
    return {x: finite(value.x, `${name} x`), y: finite(value.y, `${name} y`), z: finite(value.z, `${name} z`)};
  }
  function imageSize(width, height) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
      throw new Error('Image width and height must be positive integer pixel dimensions.');
    }
    return {width, height};
  }
  function imagePoint(value, width, height, name) {
    object(value, name);
    const x = finite(value.x, `${name} x`), y = finite(value.y, `${name} y`);
    // Coordinates describe the continuous image rectangle, including its outer edge.
    if (x < 0 || x > width || y < 0 || y > height) throw new Error(`${name} must be inside the image.`);
    return {x, y};
  }
  function checkedOutput(values) {
    if (!values.every(Number.isFinite)) throw new Error('The supplied numbers produce an unbounded measurement. Check the inputs.');
  }
  function endpointPair(a, b, width, height) {
    const first = imagePoint(a, width, height, 'First endpoint');
    const second = imagePoint(b, width, height, 'Second endpoint');
    const pixelSpan = Math.hypot(second.x - first.x, second.y - first.y);
    if (pixelSpan < MIN_REFERENCE_SPAN_PX) {
      throw new Error(`The known segment must span at least ${MIN_REFERENCE_SPAN_PX} image pixels. Use a closer or clearer view.`);
    }
    return {first, second, pixelSpan};
  }

  /** Metric range to the midpoint of a segment parallel to the camera sensor. */
  function knownTargetRange(options) {
    object(options, 'Range inputs');
    const {a, b, knownLengthM, intrinsics, imageWidth, imageHeight} = options;
    imageSize(imageWidth, imageHeight);
    positive(knownLengthM, 'Known length in meters');
    object(intrinsics, 'Camera intrinsics');
    imageSize(intrinsics.width, intrinsics.height);
    if (intrinsics.width !== imageWidth || intrinsics.height !== imageHeight) {
      throw new Error('Camera intrinsics must match this exact image width and height, orientation, and crop.');
    }
    const fx = positive(intrinsics.fx, 'Horizontal focal length in pixels');
    const fy = positive(intrinsics.fy, 'Vertical focal length in pixels');
    const cx = finite(intrinsics.cx, 'Principal point x');
    const cy = finite(intrinsics.cy, 'Principal point y');
    const {first, second} = endpointPair(a, b, imageWidth, imageHeight);
    const dx = (second.x - first.x) / fx, dy = (second.y - first.y) / fy;
    const normalizedSpan = Math.hypot(dx, dy);
    if (!(normalizedSpan > 0) || !Number.isFinite(normalizedSpan)) throw new Error('The camera calibration or selected segment is invalid.');
    const depthM = knownLengthM / normalizedSpan;
    const mx = ((first.x + second.x) / 2 - cx) / fx;
    const my = ((first.y + second.y) / 2 - cy) / fy;
    const midpointCameraM = {x: depthM * mx, y: depthM * my, z: depthM};
    const slantRangeM = Math.hypot(midpointCameraM.x, midpointCameraM.y, midpointCameraM.z);
    checkedOutput([depthM, slantRangeM, midpointCameraM.x, midpointCameraM.y]);
    return {
      depthM,
      slantRangeM,
      midpointCameraM,
      midpointCoordinateSystem: 'camera-x-right-y-down-z-forward',
      assumptions: [
        'The known segment is parallel to the camera image plane; both endpoints have the same optical-axis depth.',
        'The entered physical length is the true length of that segment.',
        'Intrinsics correspond to the same lens, focal setting, orientation, crop, and pixel dimensions as the photo.',
        'Image points are undistorted, or residual lens distortion is negligible.',
        'Depth is measured along the optical axis; slant range is the straight-line distance to the segment midpoint.'
      ]
    };
  }

  /** Approximate isotropic focal length from one known frontoparallel segment. */
  function calibrateFocalFromFrontoparallel(options) {
    object(options, 'Calibration inputs');
    const {knownLengthM, depthM, a, b, imageWidth, imageHeight} = options;
    imageSize(imageWidth, imageHeight);
    positive(knownLengthM, 'Known length in meters');
    positive(depthM, 'Optical-axis depth in meters');
    const {pixelSpan} = endpointPair(a, b, imageWidth, imageHeight);
    const f = pixelSpan * depthM / knownLengthM;
    checkedOutput([f]);
    return {
      fx: f, fy: f, cx: imageWidth / 2, cy: imageHeight / 2,
      width: imageWidth, height: imageHeight,
      method: 'single-reference-square-pixel-estimate',
      isApproximate: true,
      assumptions: [
        'The known segment is parallel to the camera image plane.',
        'The supplied distance is optical-axis depth, not an off-axis tape distance to the segment midpoint.',
        'Pixels are square, skew is zero, and the principal point is assumed to be the image center.',
        'This single-reference estimate does not calibrate lens distortion or establish physical accuracy.',
        'Do not reuse after changing lens, zoom, focus-dependent calibration, crop, orientation, or image size.'
      ]
    };
  }

  /** Height/angle geometry on level ground, with deterministic input bounds. */
  function groundRange(options) {
    object(options, 'Ground-distance inputs');
    const cameraHeightM = positive(options.cameraHeightM, 'Camera height in meters');
    const depressionDeg = finite(options.depressionDeg, 'Downward angle in degrees');
    const heightUncertaintyM = nonnegative(options.heightUncertaintyM === undefined ? 0 : options.heightUncertaintyM, 'Height bound in meters');
    const angleUncertaintyDeg = nonnegative(options.angleUncertaintyDeg === undefined ? 0 : options.angleUncertaintyDeg, 'Angle bound in degrees');
    const lowHeight = cameraHeightM - heightUncertaintyM, highHeight = cameraHeightM + heightUncertaintyM;
    const lowAngle = depressionDeg - angleUncertaintyDeg, highAngle = depressionDeg + angleUncertaintyDeg;
    if (lowHeight <= 0) throw new Error('The height uncertainty must leave a positive camera height.');
    if (lowAngle <= 0) throw new Error('The angle bounds cross the horizon. This distance is not bounded.');
    if (lowAngle < MIN_DEPRESSION_DEG) throw new Error(`The downward angle, including its bounds, must be at least ${MIN_DEPRESSION_DEG} degree; closer to the horizon is too sensitive.`);
    if (highAngle > 90) throw new Error('The downward angle and its bounds must not exceed 90 degrees.');
    const horizontal = (height, angle) => angle === 90 ? 0 : height / Math.tan(angle * DEG);
    const slant = (height, angle) => height / Math.sin(angle * DEG);
    const horizontalM = horizontal(cameraHeightM, depressionDeg);
    const slantM = slant(cameraHeightM, depressionDeg);
    const interval = {
      horizontalLowM: horizontal(lowHeight, highAngle), horizontalHighM: horizontal(highHeight, lowAngle),
      slantLowM: slant(lowHeight, highAngle), slantHighM: slant(highHeight, lowAngle)
    };
    checkedOutput([horizontalM, slantM, ...Object.values(interval)]);
    return {
      horizontalM, slantM, interval,
      intervalKind: 'deterministic-input-bounds',
      assumptions: [
        'The target lies on the same horizontal ground plane from which camera height is measured.',
        'Height is measured to the camera optical center, not the top of the phone.',
        'Depression is the viewing ray angle downward from horizontal, not an uncorrected device tilt.',
        'The interval propagates the supplied height and angle bounds; it is not a statistical confidence interval.',
        'Ground slope, lens alignment error, and incorrect target placement are not automatically included.'
      ]
    };
  }

  function subtract(a, b) { return {x: a.x - b.x, y: a.y - b.y, z: a.z - b.z}; }
  function norm(a) { return Math.hypot(a.x, a.y, a.z); }
  function dot(a, b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
  function distance3D(a, b) {
    const result = norm(subtract(point3(a, 'First point'), point3(b, 'Second point')));
    checkedOutput([result]);
    return result;
  }

  /** A rectangular box from one corner and the three adjacent corners. */
  function boxFromEdges(origin, x, y, z, options = {}) {
    object(options, 'Box options');
    const o = point3(origin, 'Box origin');
    const edges = [point3(x, 'Width endpoint'), point3(y, 'Height endpoint'), point3(z, 'Depth endpoint')].map(p => subtract(p, o));
    const lengths = edges.map(norm);
    checkedOutput(lengths);
    if (lengths.some(length => length <= 1e-9)) throw new Error('All three box edges must have distinct endpoints and positive length.');
    const tolerance = options.orthogonalityToleranceDeg === undefined ? 5 : finite(options.orthogonalityToleranceDeg, 'Orthogonality tolerance');
    if (tolerance < 0 || tolerance > 20) throw new Error('Orthogonality tolerance must be between 0 and 20 degrees.');
    const angles = [[0, 1], [0, 2], [1, 2]].map(([i, j]) => {
      // Dot normalized vectors avoids overflow when coordinates are large.
      const u = {x: edges[i].x / lengths[i], y: edges[i].y / lengths[i], z: edges[i].z / lengths[i]};
      const v = {x: edges[j].x / lengths[j], y: edges[j].y / lengths[j], z: edges[j].z / lengths[j]};
      return Math.acos(Math.max(-1, Math.min(1, dot(u, v)))) / DEG;
    });
    const maxDeviation = Math.max(...angles.map(angle => Math.abs(angle - 90)));
    if (maxDeviation > tolerance + 1e-9) {
      throw new Error(`The selected box edges are not perpendicular within ${tolerance} degrees. Select one corner and its three adjacent corners.`);
    }
    const volumeM3 = lengths[0] * lengths[1] * lengths[2];
    checkedOutput([volumeM3]);
    return {
      widthM: lengths[0], heightM: lengths[1], depthM: lengths[2], volumeM3,
      edgeAnglesDeg: {widthHeight: angles[0], widthDepth: angles[1], heightDepth: angles[2]},
      orthogonalityMaxErrorDeg: maxDeviation,
      assumptions: ['The selected edges define a rectangular box. Volume is the product of its three edge lengths.', 'All points share one metric coordinate frame and one capture session.']
    };
  }

  function cross2(a, b, c) { return (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x); }
  function sameFloorPoint(a, b, epsilon) { return Math.hypot(a.x - b.x, a.z - b.z) <= epsilon; }
  function segmentsIntersect(a, b, c, d, epsilonDistance, epsilonArea) {
    const orient = value => Math.abs(value) <= epsilonArea ? 0 : Math.sign(value);
    const p = orient(cross2(a, b, c)), q = orient(cross2(a, b, d));
    const r = orient(cross2(c, d, a)), s = orient(cross2(c, d, b));
    if (p * q < 0 && r * s < 0) return true;
    const onSegment = (u, v, t) => t.x >= Math.min(u.x, v.x) - epsilonDistance && t.x <= Math.max(u.x, v.x) + epsilonDistance
      && t.z >= Math.min(u.z, v.z) - epsilonDistance && t.z <= Math.max(u.z, v.z) + epsilonDistance;
    return (!p && onSegment(a, b, c)) || (!q && onSegment(a, b, d)) || (!r && onSegment(c, d, a)) || (!s && onSegment(c, d, b));
  }

  /** Floor polygon on a horizontal X/Z plane in a right-handed Y-up frame. */
  function roomFromPoints(points, options = {}) {
    object(options, 'Room options');
    if (!Array.isArray(points) || points.length < 3 || points.length > MAX_CAPTURE_POINTS) throw new Error(`Select between 3 and ${MAX_CAPTURE_POINTS} floor corners, in order around the room.`);
    const pts = points.map((p, i) => point3(p, `Floor point ${i + 1}`));
    const tolerance = options.levelToleranceM === undefined ? .02 : nonnegative(options.levelToleranceM, 'Floor level tolerance');
    const ys = pts.map(p => p.y);
    if (Math.max(...ys) - Math.min(...ys) > tolerance + 1e-12) throw new Error('Floor points are not on one horizontal level. Select floor corners only.');
    const origin = pts[0];
    const local = pts.map(p => ({x: p.x - origin.x, y: p.y - origin.y, z: p.z - origin.z}));
    const span = Math.max(...local.map(p => Math.hypot(p.x, p.z)));
    if (!Number.isFinite(span) || span === 0) throw new Error('The floor polygon has no measurable size.');
    const epsilonDistance = 1e-10 * Math.max(1, span), epsilonArea = epsilonDistance * span;
    for (let i = 0; i < local.length; i++) {
      for (let j = i + 1; j < local.length; j++) {
        if (sameFloorPoint(local[i], local[j], epsilonDistance)) throw new Error('Floor corners must be distinct. Do not repeat the first corner at the end.');
      }
      const previous = local[(i + local.length - 1) % local.length], current = local[i], next = local[(i + 1) % local.length];
      const turn = cross2(previous, current, next);
      const forwardDot = (current.x - previous.x) * (next.x - current.x) + (current.z - previous.z) * (next.z - current.z);
      if (Math.abs(turn) <= epsilonArea && forwardDot < 0) throw new Error('The floor boundary doubles back on itself. Select corners in boundary order.');
    }
    for (let i = 0; i < local.length; i++) {
      for (let j = i + 1; j < local.length; j++) {
        if (j === i + 1 || (i === 0 && j === local.length - 1)) continue;
        if (segmentsIntersect(local[i], local[(i + 1) % local.length], local[j], local[(j + 1) % local.length], epsilonDistance, epsilonArea)) {
          throw new Error('The floor polygon crosses or touches itself. Select corners in order around the boundary.');
        }
      }
    }
    let twiceArea = 0;
    const wallLengthsM = [];
    for (let i = 0; i < local.length; i++) {
      const a = local[i], b = local[(i + 1) % local.length];
      twiceArea += a.x * b.z - a.z * b.x;
      wallLengthsM.push(Math.hypot(b.x - a.x, b.z - a.z));
    }
    const floorAreaM2 = Math.abs(twiceArea) / 2;
    if (!(floorAreaM2 > epsilonArea)) throw new Error('The floor polygon has zero or numerically unstable area.');
    const perimeterM = wallLengthsM.reduce((sum, length) => sum + length, 0);
    const heightM = options.heightM === undefined || options.heightM === null ? null : positive(options.heightM, 'Room height in meters');
    const volumeM3 = heightM === null ? null : floorAreaM2 * heightM;
    checkedOutput([floorAreaM2, perimeterM, ...wallLengthsM, ...(volumeM3 === null ? [] : [volumeM3])]);
    return {
      floorAreaM2, perimeterM, wallLengthsM, heightM, volumeM3,
      floorElevationM: ys.reduce((sum, value) => sum + value / ys.length, 0),
      assumptions: [
        'The selected corners form one simple horizontal floor boundary in a shared metric coordinate frame.',
        'Lengths and area use the horizontal X/Z projection; small accepted Y variation is ignored.',
        ...(heightM === null ? [] : ['Volume assumes the supplied room height is constant over the entire floor area.'])
      ]
    };
  }

  function sessionId(value, name) {
    if (typeof value !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(value)) throw new Error(`${name} must be a nonempty session identifier of at most 128 simple characters.`);
    return value;
  }
  function timestamp(value, name) {
    const match = typeof value === 'string' && /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$/.exec(value);
    if (!match || !Number.isFinite(Date.parse(value))) {
      throw new Error(`${name} must be an ISO 8601 timestamp with a timezone.`);
    }
    const [year, month, day, hour, minute, second] = match.slice(1, 7).map(Number);
    const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
    const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if (month < 1 || month > 12 || day < 1 || day > days[month - 1] || hour > 23 || minute > 59 || second > 59) {
      throw new Error(`${name} contains an invalid calendar date or time.`);
    }
    return value;
  }
  function optionalNormal(value, name) {
    if (value === undefined) return undefined;
    const result = point3(value, name), length = norm(result);
    if (!Number.isFinite(length) || Math.abs(length - 1) > .05) throw new Error(`${name} must be a unit surface-normal vector.`);
    return result;
  }

  /** Validate and clone a metric capture envelope. This does not validate physical accuracy. */
  function validateCapture(capture) {
    object(capture, 'Capture');
    if (capture.schemaVersion !== '1.0') throw new Error('Unsupported capture schema version; expected 1.0.');
    const id = sessionId(capture.sessionId, 'Capture session ID');
    if (capture.coordinateSystem !== 'right-handed-y-up') throw new Error('Capture coordinates must use the right-handed Y-up convention.');
    if (capture.units !== 'm') throw new Error('Capture coordinates must be in meters.');
    if (capture.tracking !== 'normal') throw new Error('Capture tracking is not normal. Rescan before measuring.');
    if (!SOURCES.includes(capture.source)) throw new Error('Capture source must be arkit, arcore, manual, or synthetic.');
    const time = timestamp(capture.timestamp, 'Capture timestamp');
    if (!Array.isArray(capture.points) || !capture.points.length || capture.points.length > MAX_CAPTURE_POINTS) throw new Error(`A capture needs between 1 and ${MAX_CAPTURE_POINTS} points.`);
    const points = capture.points.map((p, i) => {
      const name = `Capture point ${i + 1}`, result = point3(p, name);
      for (const [field, expected] of [['sessionId', id], ['units', 'm'], ['coordinateSystem', 'right-handed-y-up'], ['source', capture.source]]) {
        if (p[field] !== undefined && p[field] !== expected) throw new Error(`${name} mixes ${field} values. Use points from one session and coordinate frame.`);
      }
      if (p.tracking !== undefined && p.tracking !== 'normal') throw new Error(`${name} was acquired without normal tracking. Rescan that point.`);
      const normal = optionalNormal(p.normal, `${name} normal`);
      if (normal) result.normal = normal;
      if (p.timestamp !== undefined) result.timestamp = timestamp(p.timestamp, `${name} timestamp`);
      if (p.sessionId !== undefined) result.sessionId = id;
      if (p.tracking !== undefined) result.tracking = 'normal';
      return result;
    });
    const result = {
      schemaVersion: '1.0', sessionId: id, coordinateSystem: 'right-handed-y-up', units: 'm', tracking: 'normal',
      timestamp: time, points, cameraPosition: point3(capture.cameraPosition, 'Camera position'), source: capture.source
    };
    const normal = optionalNormal(capture.normal, 'Capture surface normal');
    if (normal) result.normal = normal;
    return result;
  }

  return Object.freeze({
    knownTargetRange, calibrateFocalFromFrontoparallel, groundRange, distance3D, boxFromEdges, roomFromPoints, validateCapture,
    constants: Object.freeze({MIN_DEPRESSION_DEG, MIN_REFERENCE_SPAN_PX, MAX_CAPTURE_POINTS})
  });
}));
