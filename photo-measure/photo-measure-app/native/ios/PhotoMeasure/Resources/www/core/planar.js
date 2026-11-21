/* Photo Measure: dependency-free planar measurement geometry. */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.PhotoGeometry = api;
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const MIN_EDGE_PIXELS = 8;
  const MIN_AREA_PIXELS = 100;
  const MIN_CORNER_SINE = 0.01;
  const HORIZON_TOLERANCE = 1e-5;
  const MAX_POLYGON_POINTS = 1000;
  // Default tap (placement) uncertainty, in image pixels, for each selected point.
  const DEFAULT_TAP_SIGMA_PX = 1.5;

  function point(p) {
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) {
      throw new Error('Choose a valid point inside the photo.');
    }
    return { x: p.x, y: p.y };
  }

  function signedArea(points) {
    if (points.length < 3) return 0;
    // Translate before multiplying to avoid cancellation for large offsets.
    const origin = points[0];
    let twiceArea = 0;
    for (let i = 1; i + 1 < points.length; i++) {
      const a = points[i];
      const b = points[i + 1];
      twiceArea += (a.x - origin.x) * (b.y - origin.y)
        - (a.y - origin.y) * (b.x - origin.x);
    }
    return twiceArea / 2;
  }

  // Shoelace area without shape checks (the reference quad is validated separately).
  function shoelaceArea(pts) {
    const result = Math.abs(signedArea(pts));
    if (!Number.isFinite(result)) throw new Error('The polygon coordinates are too large.');
    return result;
  }

  function cross2(a, b, c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }

  // Same tests as MeasurementCore.roomFromPoints, on the x/y plane.
  function segmentsIntersect(a, b, c, d, epsilonDistance, epsilonArea) {
    const orient = value => Math.abs(value) <= epsilonArea ? 0 : Math.sign(value);
    const p = orient(cross2(a, b, c)), q = orient(cross2(a, b, d));
    const r = orient(cross2(c, d, a)), s = orient(cross2(c, d, b));
    if (p * q < 0 && r * s < 0) return true;
    const onSegment = (u, v, t) => t.x >= Math.min(u.x, v.x) - epsilonDistance && t.x <= Math.max(u.x, v.x) + epsilonDistance
      && t.y >= Math.min(u.y, v.y) - epsilonDistance && t.y <= Math.max(u.y, v.y) + epsilonDistance;
    return (!p && onSegment(a, b, c)) || (!q && onSegment(a, b, d)) || (!r && onSegment(c, d, a)) || (!s && onSegment(c, d, b));
  }

  /** Area of a simple polygon given in boundary order. Repeated, folded and
   *  self-crossing outlines are rejected rather than given a misleading area. */
  function polygonArea(points) {
    if (!Array.isArray(points)) throw new Error('Provide the polygon points in order.');
    const pts = points.map(point);
    if (pts.length < 3 || pts.length > MAX_POLYGON_POINTS) {
      throw new Error(`Select between 3 and ${MAX_POLYGON_POINTS} outline corners, in order around the shape.`);
    }
    const origin = pts[0];
    const local = pts.map(p => ({ x: p.x - origin.x, y: p.y - origin.y }));
    const span = Math.max(...local.map(p => Math.hypot(p.x, p.y)));
    if (!Number.isFinite(span)) throw new Error('The polygon coordinates are too large.');
    if (span === 0) throw new Error('The outline has no measurable size.');
    const epsilonDistance = 1e-10 * Math.max(1, span), epsilonArea = epsilonDistance * span;
    const n = local.length;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (Math.hypot(local[i].x - local[j].x, local[i].y - local[j].y) <= epsilonDistance) {
          throw new Error('Outline corners must be distinct. Do not repeat the first corner at the end.');
        }
      }
      const previous = local[(i + n - 1) % n], current = local[i], next = local[(i + 1) % n];
      const turn = cross2(previous, current, next);
      const forwardDot = (current.x - previous.x) * (next.x - current.x) + (current.y - previous.y) * (next.y - current.y);
      if (Math.abs(turn) <= epsilonArea && forwardDot < 0) {
        throw new Error('The outline doubles back on itself. Select corners in boundary order.');
      }
    }
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (j === i + 1 || (i === 0 && j === n - 1)) continue;
        if (segmentsIntersect(local[i], local[(i + 1) % n], local[j], local[(j + 1) % n], epsilonDistance, epsilonArea)) {
          throw new Error('The outline crosses or touches itself. Select corners in order around the boundary.');
        }
      }
    }
    const result = shoelaceArea(pts);
    if (!(result > epsilonArea)) throw new Error('The outline has zero or numerically unstable area.');
    return result;
  }

  function validateQuad(corners) {
    if (!Array.isArray(corners) || corners.length !== 4) {
      throw new Error('Select all four corners of the reference, in order around its edge.');
    }
    const pts = corners.map(point);
    let turnSign = 0;
    for (let i = 0; i < 4; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % 4];
      const c = pts[(i + 2) % 4];
      const ux = b.x - a.x;
      const uy = b.y - a.y;
      const vx = c.x - b.x;
      const vy = c.y - b.y;
      const lengthU = Math.hypot(ux, uy);
      const lengthV = Math.hypot(vx, vy);
      if (lengthU < MIN_EDGE_PIXELS || lengthV < MIN_EDGE_PIXELS) {
        throw new Error('The reference is too small in the photo. Use a larger reference or move closer.');
      }
      const cross = ux * vy - uy * vx;
      if (!Number.isFinite(cross) || Math.abs(cross) / (lengthU * lengthV) < MIN_CORNER_SINE) {
        throw new Error('The reference corners are nearly in a line. Use a less angled photo.');
      }
      const sign = Math.sign(cross);
      if (turnSign && sign !== turnSign) {
        throw new Error('The reference corners cross or fold inward. Select them in order around the rectangle.');
      }
      turnSign = sign;
    }
    if (shoelaceArea(pts) < MIN_AREA_PIXELS) {
      throw new Error('The reference covers too little of the photo. Use a larger reference or move closer.');
    }
    return pts;
  }

  function multiply3(a, b) {
    const result = new Array(9).fill(0);
    for (let row = 0; row < 3; row++) {
      for (let col = 0; col < 3; col++) {
        for (let k = 0; k < 3; k++) result[row * 3 + col] += a[row * 3 + k] * b[k * 3 + col];
      }
    }
    return result;
  }

  function solveLinear(rows, rhs) {
    const n = rhs.length;
    const a = rows.map((row, i) => row.concat(rhs[i]));
    const scales = rows.map(row => Math.max(...row.map(Math.abs)));
    for (let col = 0; col < n; col++) {
      let pivot = col;
      let best = 0;
      for (let row = col; row < n; row++) {
        const score = scales[row] ? Math.abs(a[row][col]) / scales[row] : 0;
        if (score > best) { best = score; pivot = row; }
      }
      if (best < 1e-12) {
        throw new Error('This reference is too distorted to calibrate. Choose a clearer, less angled rectangle.');
      }
      [a[col], a[pivot]] = [a[pivot], a[col]];
      [scales[col], scales[pivot]] = [scales[pivot], scales[col]];
      const divisor = a[col][col];
      for (let j = col; j <= n; j++) a[col][j] /= divisor;
      for (let row = col + 1; row < n; row++) {
        const factor = a[row][col];
        a[row][col] = 0;
        for (let j = col + 1; j <= n; j++) a[row][j] -= factor * a[col][j];
      }
    }
    const result = new Array(n);
    for (let row = n - 1; row >= 0; row--) {
      let value = a[row][n];
      for (let col = row + 1; col < n; col++) value -= a[row][col] * result[col];
      result[row] = value;
    }
    return result;
  }

  function calibrateRectangle(corners, width, height) {
    if (!Number.isFinite(width) || width <= 0 || !Number.isFinite(height) || height <= 0) {
      throw new Error('Enter a positive reference width and height.');
    }
    const pts = validateQuad(corners);
    const cx = pts.reduce((sum, p) => sum + p.x / 4, 0);
    const cy = pts.reduce((sum, p) => sum + p.y / 4, 0);
    const rms = Math.sqrt(pts.reduce((sum, p) => sum + ((p.x - cx) ** 2 + (p.y - cy) ** 2) / 4, 0));
    const scale = Math.SQRT2 / rms;
    const normalized = pts.map(p => ({ x: (p.x - cx) * scale, y: (p.y - cy) * scale }));
    // Solve in a normalized image frame and a unit square. Physical dimensions
    // enter only after solving, avoiding poor conditioning from the units.
    const targets = [{ x: -1, y: -1 }, { x: 1, y: -1 }, { x: 1, y: 1 }, { x: -1, y: 1 }];
    const rows = [];
    const rhs = [];
    for (let i = 0; i < 4; i++) {
      const { x, y } = normalized[i];
      const { x: u, y: v } = targets[i];
      rows.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
      rhs.push(u);
      rows.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
      rhs.push(v);
    }
    const normalizedMatrix = solveLinear(rows, rhs).concat(1);
    const sourceNormalization = [scale, 0, -scale * cx, 0, scale, -scale * cy, 0, 0, 1];
    const targetDenormalization = [width / 2, 0, width / 2, 0, height / 2, height / 2, 0, 0, 1];
    let matrix = multiply3(targetDenormalization, multiply3(normalizedMatrix, sourceNormalization));
    const centerDenominator = matrix[6] * cx + matrix[7] * cy + matrix[8];
    matrix = matrix.map(value => value / centerDenominator);
    if (!matrix.every(Number.isFinite)) {
      throw new Error('This reference cannot be calibrated. Try a larger, clearer rectangle.');
    }
    const calibration = { matrix, corners: pts, width, height };
    const expected = [{ x: 0, y: 0 }, { x: width, y: 0 }, { x: width, y: height }, { x: 0, y: height }];
    for (let i = 0; i < 4; i++) {
      const mapped = mapPoint(calibration, pts[i]);
      if (Math.abs(mapped.x - expected[i].x) / width > 1e-6
          || Math.abs(mapped.y - expected[i].y) / height > 1e-6) {
        throw new Error('The reference calibration is unstable. Use a larger, less angled rectangle.');
      }
    }
    return calibration;
  }

  function mapPoint(calibration, input) {
    const p = point(input);
    if (!calibration || !Array.isArray(calibration.matrix) || calibration.matrix.length !== 9
        || !calibration.matrix.every(Number.isFinite)) {
      throw new Error('Choose a valid reference rectangle first.');
    }
    const m = calibration.matrix;
    const w = m[6] * p.x + m[7] * p.y + m[8];
    const denominatorScale = Math.max(1, Math.abs(m[6] * p.x), Math.abs(m[7] * p.y), Math.abs(m[8]));
    // The calibration normalizes the center denominator to +1. A nonpositive
    // denominator is on/beyond the horizon, on the unphysical opposite branch.
    if (w <= HORIZON_TOLERANCE * denominatorScale) {
      throw new Error('This point is too close to or beyond the perspective horizon. Choose points nearer the reference.');
    }
    const x = (m[0] * p.x + m[1] * p.y + m[2]) / w;
    const y = (m[3] * p.x + m[4] * p.y + m[5]) / w;
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw new Error('This point cannot be measured reliably. Choose a point nearer the reference.');
    }
    return { x, y };
  }

  function insideConvexQuad(corners, p) {
    const sign = Math.sign(signedArea(corners));
    for (let i = 0; i < 4; i++) {
      const a = corners[i];
      const b = corners[(i + 1) % 4];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const tolerance = 1e-7 * Math.max(1, dx * dx + dy * dy);
      if (sign * (dx * (p.y - a.y) - dy * (p.x - a.x)) < -tolerance) return false;
    }
    return true;
  }

  function tapSigma(options) {
    const sigma = options === undefined || options === null || options.sigmaPx === undefined
      ? DEFAULT_TAP_SIGMA_PX : options.sigmaPx;
    if (!Number.isFinite(sigma) || sigma < 0) {
      throw new Error('Tap uncertainty must be a finite, nonnegative number of pixels.');
    }
    return sigma;
  }
  // Reference corners found by the detector are more precise than taps;
  // `options.cornerSigmaPx` (absent = the same as sigmaPx) sets their uncertainty.
  function cornerSigma(options, sigma) {
    if (options === undefined || options === null || options.cornerSigmaPx === undefined) return sigma;
    return tapSigma({ sigmaPx: options.cornerSigmaPx });
  }

  // First-order propagation of tap error. Each image coordinate (the four
  // reference corners, then each measured point) is shifted by -sigma and
  // +sigma on its own; the larger change of the result per coordinate is
  // combined in quadrature. Returns null when a shifted input can no longer be
  // calibrated or measured: the result is then not bounded at all.
  function propagate(calibration, points, mapped, sigma, value, nominal, cornerSigma = sigma) {
    const deviations = [];
    const shiftedValue = (pts) => {
      const v = value(pts);
      if (!Number.isFinite(v)) throw new Error('unbounded');
      return Math.abs(v - nominal);
    };
    try {
      for (let i = 0; i < 4; i++) {
        for (const axis of ['x', 'y']) {
          let worst = 0;
          for (const sign of [-1, 1]) {
            const corners = calibration.corners.map(c => ({ x: c.x, y: c.y }));
            corners[i][axis] += sign * cornerSigma;
            const shifted = calibrateRectangle(corners, calibration.width, calibration.height);
            worst = Math.max(worst, shiftedValue(points.map(p => mapPoint(shifted, p))));
          }
          deviations.push(worst);
        }
      }
      for (let i = 0; i < points.length; i++) {
        for (const axis of ['x', 'y']) {
          let worst = 0;
          for (const sign of [-1, 1]) {
            const p = { x: points[i].x, y: points[i].y };
            p[axis] += sign * sigma;
            const pts = mapped.slice();
            pts[i] = mapPoint(calibration, p);
            worst = Math.max(worst, shiftedValue(pts));
          }
          deviations.push(worst);
        }
      }
    } catch {
      return null;
    }
    const uncertainty = Math.hypot(...deviations);
    return Number.isFinite(uncertainty) ? uncertainty : null;
  }

  function withInterval(result, value, uncertainty) {
    result.uncertainty = uncertainty;
    result.low = uncertainty === null ? null : Math.max(0, value - uncertainty);
    result.high = uncertainty === null ? null : value + uncertainty;
    return result;
  }

  const segmentLength = pts => Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);

  /** Distance on the reference plane. `uncertainty` (with `low`/`high`) is the
   *  tap-error propagation for `options.sigmaPx` pixels, or null when a small
   *  shift of any point makes the measurement impossible. */
  function measure(calibration, a, b, options) {
    const first = mapPoint(calibration, a);
    const second = mapPoint(calibration, b);
    if (!Array.isArray(calibration.corners) || calibration.corners.length !== 4) {
      throw new Error('Choose a valid reference rectangle first.');
    }
    const length = Math.hypot(second.x - first.x, second.y - first.y);
    if (!Number.isFinite(length)) throw new Error('This distance cannot be measured reliably.');
    const extrapolated = !insideConvexQuad(calibration.corners, a) || !insideConvexQuad(calibration.corners, b);
    const sigma = tapSigma(options);
    const points = [point(a), point(b)];
    const uncertainty = propagate(calibration, points, [first, second], sigma, segmentLength, length, cornerSigma(options, sigma));
    return withInterval({ length, extrapolated }, length, uncertainty);
  }

  /** Area of an image outline on the reference plane, with the same
   *  extrapolation flag and tap-error interval as `measure`. */
  function measureArea(calibration, points, options) {
    if (!Array.isArray(points)) throw new Error('Provide the polygon points in order.');
    const pts = points.map(point);
    const mapped = pts.map(p => mapPoint(calibration, p));
    if (!calibration || !Array.isArray(calibration.corners) || calibration.corners.length !== 4) {
      throw new Error('Choose a valid reference rectangle first.');
    }
    const area = polygonArea(mapped);
    const sigma = tapSigma(options);
    const extrapolated = pts.some(p => !insideConvexQuad(calibration.corners, p));
    const uncertainty = propagate(calibration, pts, mapped, sigma, shoelaceArea, area, cornerSigma(options, sigma));
    return withInterval({ area, extrapolated }, area, uncertainty);
  }

  return Object.freeze({ calibrateRectangle, mapPoint, measure, measureArea, polygonArea, DEFAULT_TAP_SIGMA_PX });
}));
