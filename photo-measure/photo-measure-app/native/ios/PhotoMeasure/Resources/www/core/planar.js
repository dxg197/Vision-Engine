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

  function polygonArea(points) {
    if (!Array.isArray(points)) throw new Error('Provide the polygon points in order.');
    const result = Math.abs(signedArea(points.map(point)));
    if (!Number.isFinite(result)) throw new Error('The polygon coordinates are too large.');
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
    if (polygonArea(pts) < MIN_AREA_PIXELS) {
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

  function measure(calibration, a, b) {
    const first = mapPoint(calibration, a);
    const second = mapPoint(calibration, b);
    if (!Array.isArray(calibration.corners) || calibration.corners.length !== 4) {
      throw new Error('Choose a valid reference rectangle first.');
    }
    const length = Math.hypot(second.x - first.x, second.y - first.y);
    if (!Number.isFinite(length)) throw new Error('This distance cannot be measured reliably.');
    return {
      length,
      extrapolated: !insideConvexQuad(calibration.corners, a) || !insideConvexQuad(calibration.corners, b)
    };
  }

  return Object.freeze({ calibrateRectangle, mapPoint, measure, polygonArea });
}));
