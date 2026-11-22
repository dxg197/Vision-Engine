/* Photo Measure: a dependency-free 3D point viewer for on-phone scan results.
 * Drag to turn, pinch or scroll to zoom, tap two points to measure between them.
 * Points are [x, y, z, r, g, b, sigma] in metres in a gravity-aligned world (`up`).
 */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.ScanViewer = api;
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const MAX_POINTS = 20000;
  const TAP_RADIUS_PX = 28;

  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function norm(a) { return Math.sqrt(dot(a, a)); }

  /** Validate and pack a cloud payload. Throws on anything unusable. */
  function parseCloud(cloud) {
    if (!cloud || !Array.isArray(cloud.points)) throw new Error('This scan has no 3D points to show.');
    const up = Array.isArray(cloud.up) && cloud.up.length === 3 && cloud.up.every(Number.isFinite) && norm(cloud.up) > 0
      ? cloud.up.map(v => v / norm(cloud.up)) : [0, 1, 0];
    const rows = cloud.points.slice(0, MAX_POINTS).filter(p => Array.isArray(p) && p.length >= 3 && p.slice(0, 3).every(Number.isFinite));
    if (rows.length < 2) throw new Error('This scan has too few 3D points to measure.');
    const n = rows.length, P = new Float64Array(3 * n), C = new Uint8ClampedArray(3 * n), S = new Float64Array(n);
    rows.forEach((p, i) => {
      P[3 * i] = p[0]; P[3 * i + 1] = p[1]; P[3 * i + 2] = p[2];
      C[3 * i] = Number.isFinite(p[3]) ? p[3] : 160; C[3 * i + 1] = Number.isFinite(p[4]) ? p[4] : 160; C[3 * i + 2] = Number.isFinite(p[5]) ? p[5] : 160;
      S[i] = Number.isFinite(p[6]) && p[6] >= 0 ? p[6] : NaN;
    });
    return { n, P, C, S, up };
  }

  /** Build a cloud payload from a saved reconstruction report (reconstruction.json). */
  function cloudFromReport(report) {
    if (!report || report.schema_version !== 'diamond-spatial/1' || !Array.isArray(report.points)) throw new Error('This is not a Photo Measure scan report (reconstruction.json).');
    const points = [];
    for (const p of report.points.slice(0, MAX_POINTS)) {
      const xyz = p && p.point_world_m, rgb = (p && p.color_rgb) || [160, 160, 160], s = (p && p.support) || {};
      if (!Array.isArray(xyz) || xyz.length !== 3 || !xyz.every(Number.isFinite)) continue;
      const sigma = Number.isFinite(s.range_m) ? s.range_m * (Number.isFinite(s.relative_precision) ? s.relative_precision : 0.02) : NaN;
      points.push([xyz[0], xyz[1], xyz[2], rgb[0], rgb[1], rgb[2], sigma]);
    }
    return { up: [0, 1, 0], points, truncated: report.points.length > MAX_POINTS };
  }

  /** Distance between two points with its level and vertical parts and a bound from their sigmas. */
  function measure(cloud, a, b) {
    const A = [cloud.P[3 * a], cloud.P[3 * a + 1], cloud.P[3 * a + 2]], B = [cloud.P[3 * b], cloud.P[3 * b + 1], cloud.P[3 * b + 2]];
    const d = sub(B, A), length = norm(d), vertical = Math.abs(dot(d, cloud.up));
    const bound = Math.hypot(cloud.S[a], cloud.S[b]);
    return { a, b, lengthM: length, verticalM: vertical, levelM: Math.sqrt(Math.max(0, length * length - vertical * vertical)), boundM: Number.isFinite(bound) ? bound : null };
  }

  function create(container, payload, options = {}) {
    const cloud = parseCloud(payload);
    const canvas = document.createElement('canvas');
    canvas.className = 'scan-canvas';
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', `3D scan with ${cloud.n} points. Drag to turn, pinch to zoom, tap two points to measure.`);
    container.appendChild(canvas);
    const ctx = canvas.getContext('2d');

    // Centre on the median point; size the view to the 90th percentile distance.
    const median = k => { const v = []; for (let i = 0; i < cloud.n; i++) v.push(cloud.P[3 * i + k]); v.sort((x, y) => x - y); return v[v.length >> 1]; };
    const centre = [median(0), median(1), median(2)];
    const dists = []; for (let i = 0; i < cloud.n; i++) dists.push(norm(sub([cloud.P[3 * i], cloud.P[3 * i + 1], cloud.P[3 * i + 2]], centre)));
    dists.sort((x, y) => x - y);
    const radius = Math.max(0.05, dists[Math.floor(0.9 * (dists.length - 1))]);
    // Horizontal axes perpendicular to up, for turning about the vertical.
    const up = cloud.up, ref = Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
    const e1 = (() => { const c = [up[1] * ref[2] - up[2] * ref[1], up[2] * ref[0] - up[0] * ref[2], up[0] * ref[1] - up[1] * ref[0]]; const l = norm(c); return c.map(v => v / l); })();
    const e2 = [up[1] * e1[2] - up[2] * e1[1], up[2] * e1[0] - up[0] * e1[2], up[0] * e1[1] - up[1] * e1[0]];
    const view = { yaw: 0, pitch: -0.35, dist: radius * 2.2 };
    const home = { ...view };
    let picks = [], measurement = null, W = 1, H = 1, dpr = 1;
    const sx = new Float32Array(cloud.n), sy = new Float32Array(cloud.n), sz = new Float32Array(cloud.n);
    let order = new Uint32Array(cloud.n).map((_, i) => i);

    function project() {
      const cy = Math.cos(view.yaw), syw = Math.sin(view.yaw), cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
      const f = 0.9 * Math.min(W, H);
      for (let i = 0; i < cloud.n; i++) {
        const d = [cloud.P[3 * i] - centre[0], cloud.P[3 * i + 1] - centre[1], cloud.P[3 * i + 2] - centre[2]];
        // World -> (horizontal x, up, horizontal z), turn about up, then tilt.
        let x = dot(d, e1), y = dot(d, up), z = dot(d, e2);
        const x1 = cy * x + syw * z, z1 = -syw * x + cy * z;
        const y2 = cp * y - sp * z1, z2 = sp * y + cp * z1 + view.dist;
        sz[i] = z2;
        sx[i] = W / 2 + f * x1 / Math.max(z2, 1e-3);
        sy[i] = H / 2 - f * y2 / Math.max(z2, 1e-3);
      }
      order.sort((a, b) => sz[b] - sz[a]);
    }
    function draw() {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = '#10272a'; ctx.fillRect(0, 0, W, H);
      project();
      const size = Math.max(2, Math.min(6, 1.6 * Math.min(W, H) / 300));
      for (const i of order) {
        if (sz[i] <= 0.01) continue;
        ctx.fillStyle = `rgb(${cloud.C[3 * i]},${cloud.C[3 * i + 1]},${cloud.C[3 * i + 2]})`;
        ctx.fillRect(sx[i] - size / 2, sy[i] - size / 2, size, size);
      }
      const ring = (i, colour) => { ctx.beginPath(); ctx.arc(sx[i], sy[i], 9, 0, 2 * Math.PI); ctx.lineWidth = 3; ctx.strokeStyle = colour; ctx.stroke(); };
      if (measurement) {
        ctx.beginPath(); ctx.moveTo(sx[measurement.a], sy[measurement.a]); ctx.lineTo(sx[measurement.b], sy[measurement.b]);
        ctx.lineWidth = 3; ctx.strokeStyle = '#ffb347'; ctx.stroke();
        ring(measurement.a, '#ffb347'); ring(measurement.b, '#ffb347');
      }
      for (const i of picks) ring(i, '#7ff0c8');
    }
    function resize() {
      const rect = container.getBoundingClientRect();
      W = Math.max(200, rect.width); H = Math.round(Math.min(520, Math.max(280, W * 0.9)));
      dpr = window.devicePixelRatio || 1;
      canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
      draw();
    }
    function nearest(x, y) {
      let best = -1, bestScore = Infinity;
      for (let i = 0; i < cloud.n; i++) {
        if (sz[i] <= 0.01) continue;
        const d = Math.hypot(sx[i] - x, sy[i] - y);
        if (d > TAP_RADIUS_PX) continue;
        const score = d + 6 * (sz[i] / view.dist);   // prefer nearer points among close taps
        if (score < bestScore) { bestScore = score; best = i; }
      }
      return best;
    }
    function tap(x, y) {
      const i = nearest(x, y);
      if (i < 0) { options.onHint && options.onHint('No point there. Tap on one of the dots.'); return; }
      picks.push(i);
      if (picks.length === 2) {
        if (picks[0] === picks[1]) { picks = [picks[0]]; options.onHint && options.onHint('Pick a different second point.'); draw(); return; }
        measurement = measure(cloud, picks[0], picks[1]);
        picks = [];
        options.onMeasure && options.onMeasure(measurement);
      } else {
        measurement = null;
        options.onHint && options.onHint('Now tap the second point.');
      }
      draw();
    }

    // Gestures: one finger turns, two fingers zoom, a short tap picks.
    const pointers = new Map();
    let start = null, pinch = null;
    canvas.style.touchAction = 'none';
    canvas.addEventListener('pointerdown', e => {
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
      if (pointers.size === 1) start = { x: e.offsetX, y: e.offsetY, yaw: view.yaw, pitch: view.pitch, moved: false };
      if (pointers.size === 2) { const [p, q] = [...pointers.values()]; pinch = { d: Math.hypot(p.x - q.x, p.y - q.y), dist: view.dist }; if (start) start.moved = true; }
    });
    canvas.addEventListener('pointermove', e => {
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
      if (pointers.size === 2 && pinch) {
        const [p, q] = [...pointers.values()], d = Math.hypot(p.x - q.x, p.y - q.y);
        view.dist = Math.min(radius * 20, Math.max(radius * 0.3, pinch.dist * pinch.d / Math.max(d, 1)));
        draw(); return;
      }
      if (start) {
        const dx = e.offsetX - start.x, dy = e.offsetY - start.y;
        if (Math.hypot(dx, dy) > 6) start.moved = true;
        if (start.moved) {
          view.yaw = start.yaw + dx * 0.01;
          view.pitch = Math.max(-1.5, Math.min(1.5, start.pitch - dy * 0.01));
          draw();
        }
      }
    });
    const end = e => {
      if (!pointers.has(e.pointerId)) return;
      pointers.delete(e.pointerId);
      if (pointers.size < 2) pinch = null;
      if (pointers.size === 0 && start) { if (!start.moved) tap(e.offsetX, e.offsetY); start = null; }
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', e => { pointers.delete(e.pointerId); start = null; pinch = null; });
    canvas.addEventListener('wheel', e => { e.preventDefault(); view.dist = Math.min(radius * 20, Math.max(radius * 0.3, view.dist * Math.exp(e.deltaY * 0.001))); draw(); }, { passive: false });
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(resize) : null;
    if (observer) observer.observe(container);
    resize();

    return {
      count: cloud.n,
      reset() { Object.assign(view, home); picks = []; measurement = null; draw(); },
      clear() { picks = []; measurement = null; draw(); },
      destroy() { if (observer) observer.disconnect(); canvas.remove(); },
    };
  }

  return Object.freeze({ create, parseCloud, cloudFromReport, measure, MAX_POINTS });
}));
