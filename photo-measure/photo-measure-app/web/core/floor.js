/* Photo Measure: floor-calibrated photo geometry (dependency-free).
 *
 * A photo taken by the phone app carries the camera intrinsics, the direction of
 * gravity in camera axes and the camera's height above the floor. Together they fix
 * the floor plane in the camera frame, so any pixel on the floor maps to a metric
 * point. Points on a wall follow once the wall's base line on the floor is marked.
 *
 * Camera axes follow OpenCV: x right, y down, z forward (along the optical axis).
 */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.FloorGeometry = api;
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const DEFAULT_HEIGHT_SIGMA_M = 0.025;   // about 1 in for ARKit floor height
  const DEFAULT_ANGLE_SIGMA_DEG = 0.5;    // tilt and roll from the motion sensors
  const MIN_GRAZING_DEG = 1.5;            // rays flatter than this hit the floor too far away
  const MAX_RANGE_M = 60;

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => Math.sqrt(dot(a, a));
  const unit = a => { const n = norm(a); if (!(n > 0)) throw new Error('A direction has zero length.'); return scale(a, 1 / n); };

  function calibration(input) {
    const c = input || {};
    for (const k of ['fx', 'fy', 'cx', 'cy', 'width', 'height', 'cameraHeightM']) {
      if (!Number.isFinite(c[k])) throw new Error('The floor photo is missing its camera data. Take it again in the phone app.');
    }
    if (!(c.fx > 0 && c.fy > 0 && c.width > 0 && c.height > 0)) throw new Error('The camera data is invalid.');
    if (!(c.cameraHeightM > 0.1 && c.cameraHeightM < 10)) throw new Error('The phone height above the floor must be between 4 in and 33 ft.');
    if (!Array.isArray(c.gravity) || c.gravity.length !== 3 || !c.gravity.every(Number.isFinite)) throw new Error('The floor photo is missing the direction of gravity.');
    return {fx: c.fx, fy: c.fy, cx: c.cx, cy: c.cy, width: c.width, height: c.height, cameraHeightM: c.cameraHeightM, gravity: unit(c.gravity),
      heightSigmaM: Number.isFinite(c.heightSigmaM) ? c.heightSigmaM : DEFAULT_HEIGHT_SIGMA_M,
      angleSigmaDeg: Number.isFinite(c.angleSigmaDeg) ? c.angleSigmaDeg : DEFAULT_ANGLE_SIGMA_DEG};
  }

  function ray(cal, p) {
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) throw new Error('Choose a point inside the photo.');
    return [(p.x - cal.cx) / cal.fx, (p.y - cal.cy) / cal.fy, 1];
  }

  /** Floor point (camera frame) seen at pixel p. */
  function floorHit(cal, p, g, h) {
    const d = ray(cal, p), down = dot(d, g) / norm(d);
    if (down <= Math.sin(MIN_GRAZING_DEG * Math.PI / 180)) {
      throw new Error(down <= 0 ? 'That point is at or above the horizon, so it cannot be on the floor.' : 'That floor point is too far away to measure reliably.');
    }
    const X = scale(d, h / dot(d, g));
    if (norm(X) > MAX_RANGE_M) throw new Error('That floor point is too far away to measure reliably.');
    return X;
  }
  const horizontal = (v, g) => norm(sub(v, scale(g, dot(v, g))));

  function evaluate(cal, kind, points, g, h) {
    const need = {point: 1, 'floor-length': 2, height: 2, wall: 4}[kind];
    if (!need) throw new Error('Unknown floor measurement.');
    if (!Array.isArray(points) || points.length !== need) throw new Error(`This measurement needs ${need} point${need > 1 ? 's' : ''}.`);
    if (kind === 'point') {
      const X = floorHit(cal, points[0], g, h);
      return {horizontalM: horizontal(X, g), slantRangeM: norm(X)};
    }
    if (kind === 'floor-length') {
      const a = floorHit(cal, points[0], g, h), b = floorHit(cal, points[1], g, h);
      return {lengthM: norm(sub(b, a))};
    }
    if (kind === 'height') {
      // Closest approach between the vertical line through the base and the ray to the top.
      const B = floorHit(cal, points[0], g, h), up = scale(g, -1), r = unit(ray(cal, points[1]));
      const b = dot(up, r), d = dot(up, B), e = dot(r, B), den = 1 - b * b;
      if (den < 1e-6) throw new Error('The top point is straight above or below the camera; step back and retake.');
      const s = (b * e - d) / den, t = (e - b * d) / den;
      if (!(t > 0) || !(s > 0)) throw new Error('The top point must be above the base point.');
      return {heightM: s, horizontalM: horizontal(B, g)};
    }
    // wall: two points on the wall's base line on the floor, then two points on the wall.
    const F1 = floorHit(cal, points[0], g, h), F2 = floorHit(cal, points[1], g, h);
    if (norm(sub(F2, F1)) < 0.05) throw new Error('Mark two points farther apart along the bottom of the wall.');
    const n = unit(cross(sub(F2, F1), g)), k = dot(n, F1);
    const onWall = p => {
      const dir = ray(cal, p), den = dot(n, dir);
      if (Math.abs(den) < 1e-9 || k / den <= 0) throw new Error('That point is not on the marked wall.');
      return scale(dir, k / den);
    };
    const W1 = onWall(points[2]), W2 = onWall(points[3]), v = sub(W2, W1);
    const vertical = Math.abs(dot(v, g));
    return {lengthM: norm(v), horizontalM: Math.sqrt(Math.max(0, dot(v, v) - vertical * vertical)), verticalM: vertical};
  }

  function rotate(g, axis, deg) {
    const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
    if (axis === 'x') return [g[0], c * g[1] - s * g[2], s * g[1] + c * g[2]];
    return [c * g[0] - s * g[1], s * g[0] + c * g[1], g[2]];   // z (roll)
  }

  /**
   * Measure on a floor photo. kind: 'point' (distance to a floor point), 'floor-length'
   * (two floor points), 'height' (base on the floor, then the top), 'wall' (two points
   * on the wall's base line, then two points on the wall).
   * Returns the values plus a bounded interval for the first value from the stated
   * height and angle uncertainty (evaluated at the extremes, not a confidence interval).
   */
  function measure(input, kind, points) {
    const cal = calibration(input);
    const values = evaluate(cal, kind, points, cal.gravity, cal.cameraHeightM);
    const key = Object.keys(values)[0];
    let low = values[key], high = values[key], failed = false;
    const hs = [cal.cameraHeightM - cal.heightSigmaM, cal.cameraHeightM + cal.heightSigmaM];
    const as = [-cal.angleSigmaDeg, 0, cal.angleSigmaDeg];
    for (const h of hs) for (const pitch of as) for (const roll of as) {
      try {
        const v = evaluate(cal, kind, points, rotate(rotate(cal.gravity, 'x', pitch), 'z', roll), h)[key];
        low = Math.min(low, v); high = Math.max(high, v);
      } catch { failed = true; }
    }
    return {values, key, low, high, uncertainty: failed ? null : (high - low) / 2,
      assumptions: ['The floor is flat and level between the camera and the measured points.',
        'Height above the floor and the direction of gravity come from the phone\'s sensors at the moment of the photo.',
        kind === 'wall' ? 'The wall is vertical and its bottom edge was marked where it meets the floor.' : 'Marked floor points lie on the floor itself, not on objects resting on it.']};
  }

  return {measure, floorPoint: (input, p) => { const cal = calibration(input); const X = floorHit(cal, p, cal.gravity, cal.cameraHeightM); return {point: X, horizontalM: horizontal(X, cal.gravity), slantRangeM: norm(X)}; },
    DEFAULT_HEIGHT_SIGMA_M, DEFAULT_ANGLE_SIGMA_DEG};
}));
