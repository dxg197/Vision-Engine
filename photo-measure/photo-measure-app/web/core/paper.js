/* Photo Measure: dependency-free detector for a sheet of paper (US letter or A4).
 *
 * detectPaper({data, width, height}, options?) -> null | {corners, score, aspect}
 *
 * Coordinates are continuous image coordinates, the same convention as taps in
 * the planar page: pixel (i, j) covers [i, i+1] x [j, j+1], so its centre is at
 * (i + 0.5, j + 0.5). Corners run clockwise on screen; edge 1->2 is a short side
 * of the sheet (so it takes the 8.5 in / 210 mm width), and of the two short
 * sides the one whose first corner is nearest the image's top-left (smallest
 * x + y) is chosen. An upright portrait sheet gives TL, TR, BR, BL; an upright
 * landscape sheet gives BL, TL, TR, BR.
 *
 * Method: a downscaled whiteness image (luminance minus chroma) is thresholded
 * at several global levels and with a local-mean (adaptive) rule; connected
 * components that are well inside the frame and of plausible size are filled,
 * hulled and fitted with their largest inscribed quadrilateral. Candidates must
 * fill that quadrilateral, have a sheet-like aspect and a brighter-inside edge
 * on all four sides. The best candidates are then refined at full resolution by
 * locating the strongest outside-to-inside brightness step along each edge
 * normal with sub-pixel precision, fitting robust lines and intersecting them.
 * Anything not convincing returns null: a missed sheet costs the user four taps,
 * a wrong one costs a wrong measurement.
 */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.PaperDetector = api;
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const DEFAULTS = {
    maxSide: 640,          // long side of the working image for candidate search
    minAreaFraction: 0.003,
    maxAreaFraction: 0.7,
    minAspect: 1.05,       // long/short average image-edge ratio
    maxAspect: 2.2,
    minEdgeContrast: 8,    // luminance levels, inside minus outside, per edge
    minScore: 0.35,
    refine: true,
    rejectFramed: true,    // skip bright panels inside a darker frame (pictures, signs)
  };
  const FRAME_STEP = 25;   // luminance levels: wall beyond the band minus the band

  // ---------- small geometry helpers ----------
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  function signedArea(p) {
    let s = 0;
    for (let i = 0; i < p.length; i++) { const a = p[i], b = p[(i + 1) % p.length]; s += a.x * b.y - b.x * a.y; }
    return s / 2;
  }
  function convexHull(points) {
    const pts = points.slice().sort((a, b) => a.x - b.x || a.y - b.y);
    if (pts.length < 3) return pts;
    const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    const lower = [], upper = [];
    for (const p of pts) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop(); lower.push(p); }
    for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop(); upper.push(p); }
    upper.pop(); lower.pop();
    return lower.concat(upper); // counter-clockwise in y-up, i.e. clockwise on screen? (sign checked by callers)
  }
  // Visvalingam reduction: drop the vertex spanning the smallest triangle.
  function reducePolygon(poly, maxVertices) {
    const p = poly.slice();
    const tri = (a, b, c) => Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
    while (p.length > maxVertices) {
      let best = 0, bestArea = Infinity;
      for (let i = 0; i < p.length; i++) {
        const area = tri(p[(i + p.length - 1) % p.length], p[i], p[(i + 1) % p.length]);
        if (area < bestArea) { bestArea = area; best = i; }
      }
      p.splice(best, 1);
    }
    return p;
  }
  function maxAreaQuad(poly) {
    const n = poly.length;
    if (n < 4) return null;
    let best = null, bestArea = -1;
    for (let a = 0; a < n - 3; a++) for (let b = a + 1; b < n - 2; b++) for (let c = b + 1; c < n - 1; c++) for (let d = c + 1; d < n; d++) {
      const q = [poly[a], poly[b], poly[c], poly[d]];
      const area = Math.abs(signedArea(q));
      if (area > bestArea) { bestArea = area; best = q; }
    }
    return best;
  }
  function clockwise(q) { return signedArea(q) < 0 ? [q[0], q[3], q[2], q[1]] : q.slice(); } // y-down: positive = clockwise on screen
  function edgeAverages(q) {
    const e = [0, 1, 2, 3].map(i => dist(q[i], q[(i + 1) % 4]));
    return { e, a: (e[0] + e[2]) / 2, b: (e[1] + e[3]) / 2 };
  }
  function aspectOf(q) { const { a, b } = edgeAverages(q); return Math.max(a, b) / Math.max(1e-9, Math.min(a, b)); }
  function cornerAnglesOk(q, minDeg) {
    const minCos = Math.cos(minDeg * Math.PI / 180);
    for (let i = 0; i < 4; i++) {
      const p = q[i], a = q[(i + 3) % 4], b = q[(i + 1) % 4];
      const ux = a.x - p.x, uy = a.y - p.y, vx = b.x - p.x, vy = b.y - p.y;
      const c = (ux * vx + uy * vy) / (Math.hypot(ux, uy) * Math.hypot(vx, vy));
      if (!(Math.abs(c) <= minCos)) return false; // angle between minDeg and 180-minDeg
    }
    // convex: all cross products same sign
    let sign = 0;
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4], c = q[(i + 2) % 4];
      const z = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
      if (z === 0) return false;
      if (sign === 0) sign = Math.sign(z); else if (Math.sign(z) !== sign) return false;
    }
    return true;
  }
  /** Clockwise order with edge 1->2 a short side, first corner nearest the image top-left. */
  function orderCorners(quad) {
    let q = clockwise(quad);
    const { a, b } = edgeAverages(q);
    if (a > b) q = [q[1], q[2], q[3], q[0]]; // make edges 0 and 2 the short ones
    const alt = [q[2], q[3], q[0], q[1]];
    return (alt[0].x + alt[0].y < q[0].x + q[0].y) ? alt : q;
  }

  // ---------- working image ----------
  function downscale(data, W, H, k) {
    const sw = Math.floor(W / k), sh = Math.floor(H / k);
    const L = new Float32Array(sw * sh), C = new Float32Array(sw * sh);
    const accL = new Float64Array(sw), accC = new Float64Array(sw);
    const inv = 1 / (k * k);
    for (let sy = 0; sy < sh; sy++) {
      accL.fill(0); accC.fill(0);
      for (let yy = sy * k, yEnd = sy * k + k; yy < yEnd; yy++) {
        let i = yy * W * 4;
        for (let sx = 0; sx < sw; sx++) {
          let sl = 0, sc = 0;
          for (let xx = 0; xx < k; xx++, i += 4) {
            const r = data[i], g = data[i + 1], b = data[i + 2];
            sl += 0.299 * r + 0.587 * g + 0.114 * b;
            const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
            const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
            sc += mx - mn;
          }
          accL[sx] += sl; accC[sx] += sc;
        }
      }
      const o = sy * sw;
      for (let sx = 0; sx < sw; sx++) { L[o + sx] = accL[sx] * inv; C[o + sx] = accC[sx] * inv; }
    }
    return { L, C, sw, sh };
  }
  function percentile(values, q) {
    const hist = new Uint32Array(512);
    for (let i = 0; i < values.length; i++) { let v = Math.round(values[i]) + 256; hist[v < 0 ? 0 : v > 511 ? 511 : v]++; }
    const target = q * values.length;
    let acc = 0;
    for (let v = 0; v < 512; v++) { acc += hist[v]; if (acc >= target) return v - 256; }
    return 255;
  }
  function bilinear(img, w, h, x, y) { // x, y in pixel-edge coordinates of img
    let fx = x - 0.5, fy = y - 0.5;
    if (fx < 0) fx = 0; else if (fx > w - 1.001) fx = w - 1.001;
    if (fy < 0) fy = 0; else if (fy > h - 1.001) fy = h - 1.001;
    const x0 = fx | 0, y0 = fy | 0, ax = fx - x0, ay = fy - y0, i = y0 * w + x0;
    return (img[i] * (1 - ax) + img[i + 1] * ax) * (1 - ay) + (img[i + w] * (1 - ax) + img[i + w + 1] * ax) * ay;
  }

  // ---------- candidate search ----------
  function components(mask, sw, sh, minArea, maxArea, labels, stack, onComponent) {
    labels.fill(0);
    let next = 0;
    for (let start = 0; start < mask.length; start++) {
      if (!mask[start] || labels[start]) continue;
      next++;
      let top = 0, area = 0, border = false, x0 = sw, x1 = -1, y0 = sh, y1 = -1;
      stack[top++] = start; labels[start] = next;
      while (top) {
        const p = stack[--top], y = (p / sw) | 0, x = p - y * sw;
        area++;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        if (x === 0 || y === 0 || x === sw - 1 || y === sh - 1) border = true;
        if (x > 0 && mask[p - 1] && !labels[p - 1]) { labels[p - 1] = next; stack[top++] = p - 1; }
        if (x < sw - 1 && mask[p + 1] && !labels[p + 1]) { labels[p + 1] = next; stack[top++] = p + 1; }
        if (y > 0 && mask[p - sw] && !labels[p - sw]) { labels[p - sw] = next; stack[top++] = p - sw; }
        if (y < sh - 1 && mask[p + sw] && !labels[p + sw]) { labels[p + sw] = next; stack[top++] = p + sw; }
      }
      if (!border && area >= minArea && area <= maxArea) onComponent({ label: next, area, x0, x1, y0, y1 });
    }
  }

  function analyseComponent(comp, labels, sw, sh, L, opts, imageArea, polarity = 1) {
    const { label, x0, x1, y0, y1 } = comp;
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    // Fill holes (printed text, glare spots): flood the bbox from its border through non-component pixels.
    const seen = new Uint8Array((bw + 2) * (bh + 2));
    const stack = new Int32Array((bw + 2) * (bh + 2));
    const W2 = bw + 2;
    const inComp = (lx, ly) => lx >= 1 && ly >= 1 && lx <= bw && ly <= bh && labels[(y0 + ly - 1) * sw + x0 + lx - 1] === label;
    let top = 0, reached = 0;
    stack[top++] = 0; seen[0] = 1;
    while (top) {
      const p = stack[--top], ly = (p / W2) | 0, lx = p - ly * W2;
      reached++;
      const nb = [[lx - 1, ly], [lx + 1, ly], [lx, ly - 1], [lx, ly + 1]];
      for (let k = 0; k < 4; k++) {
        const nx = nb[k][0], ny = nb[k][1];
        if (nx < 0 || ny < 0 || nx >= W2 || ny >= bh + 2) continue;
        const q = ny * W2 + nx;
        if (seen[q] || inComp(nx, ny)) continue;
        seen[q] = 1; stack[top++] = q;
      }
    }
    const filled = W2 * (bh + 2) - reached;
    if (filled > opts.maxAreaFraction * imageArea) return null;
    // Hull from per-row extents, using pixel-edge coordinates.
    const pts = [];
    for (let y = y0; y <= y1; y++) {
      let mn = -1, mx = -1;
      const row = y * sw;
      for (let x = x0; x <= x1; x++) if (labels[row + x] === label) { if (mn < 0) mn = x; mx = x; }
      if (mn < 0) continue;
      pts.push({ x: mn, y }, { x: mn, y: y + 1 }, { x: mx + 1, y }, { x: mx + 1, y: y + 1 });
    }
    const hull = convexHull(pts);
    if (hull.length < 4) return null;
    const hullArea = Math.abs(signedArea(hull));
    const quad = maxAreaQuad(reducePolygon(hull, 20));
    if (!quad) return null;
    const q = clockwise(quad);
    const quadArea = Math.abs(signedArea(q));
    const fill = filled / quadArea, hullRatio = quadArea / hullArea;
    if (fill < 0.88 || fill > 1.1 || hullRatio < 0.9) return null;
    if (!cornerAnglesOk(q, 35)) return null;
    const aspect = aspectOf(q);
    if (aspect < opts.minAspect || aspect > opts.maxAspect) return null;
    const { e } = edgeAverages(q);
    if (Math.min(...e) < 6) return null;
    // Edge contrast: inside must be brighter than outside on every edge.
    const contrasts = [];
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4], len = e[i];
      const dx = (b.x - a.x) / len, dy = (b.y - a.y) / len, nx = -dy, ny = dx; // inward normal (clockwise, y-down)
      const diffs = [];
      for (let s = 1; s < 20; s++) {
        const t = 0.1 + 0.8 * s / 20, px = a.x + (b.x - a.x) * t, py = a.y + (b.y - a.y) * t;
        diffs.push(polarity * (bilinear(L, sw, sh, px + 2.5 * nx, py + 2.5 * ny) - bilinear(L, sw, sh, px - 2.5 * nx, py - 2.5 * ny)));
      }
      diffs.sort((u, v) => u - v);
      contrasts.push(diffs[diffs.length >> 1]);
    }
    const minContrast = Math.min(...contrasts);
    if (minContrast < opts.minEdgeContrast) return null;
    if (opts.rejectFramed && framed(q, e, L, sw, sh, polarity)) return null;
    const fillScore = Math.max(0, 1 - Math.abs(1 - fill) / 0.12) * Math.min(1, (hullRatio - 0.9) / 0.08);
    const contrastScore = Math.min(1, minContrast / 30);
    const aspectScore = aspect >= 1.15 && aspect <= 1.6 ? 1 : aspect < 1.15 ? 0.6 + 0.4 * (aspect - opts.minAspect) / (1.15 - opts.minAspect) : 0.6 + 0.4 * (opts.maxAspect - aspect) / (opts.maxAspect - 1.6);
    const sizeScore = 0.8 + 0.2 * Math.min(1, quadArea / (0.05 * imageArea));
    const score = fillScore * (0.5 + 0.5 * contrastScore) * aspectScore * sizeScore;
    return { quad: q, score, fill, hullRatio, minContrast, aspect, area: quadArea };
  }

  // A picture in a frame: just outside the bright panel there is a dark band (the
  // frame) and beyond it the brighter wall again. A sheet taped to a wall has wall
  // right outside it. Reject when, on at least three edges, the brightest of a few
  // samples farther out is much brighter than the band just outside.
  function framed(q, e, L, sw, sh, polarity) {
    const short = Math.min(...e);
    let edges = 0;
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4], len = e[i];
      const dx = (b.x - a.x) / len, dy = (b.y - a.y) / len, nx = -dy, ny = dx;
      const near = [], far = [];
      for (let s = 1; s < 12; s++) {
        const t = 0.15 + 0.7 * s / 12, px = a.x + (b.x - a.x) * t, py = a.y + (b.y - a.y) * t;
        near.push(polarity * bilinear(L, sw, sh, px - 2.5 * nx, py - 2.5 * ny));
        let best = -Infinity;
        for (const f of [0.08, 0.15, 0.25]) {
          const o = Math.max(6, f * short);
          best = Math.max(best, polarity * bilinear(L, sw, sh, px - o * nx, py - o * ny));
        }
        far.push(best);
      }
      if (percentile(far, 0.5) - percentile(near, 0.5) > FRAME_STEP) edges++;
    }
    return edges >= 3;
  }

  function findCandidates(L, C, sw, sh, opts) {
    const n = sw * sh, imageArea = n;
    const minArea = Math.max(30, opts.minAreaFraction * imageArea), maxArea = opts.maxAreaFraction * imageArea;
    const Wt = new Float32Array(n);
    for (let i = 0; i < n; i++) Wt[i] = L[i] - C[i];
    const masks = [];
    const levels = (img, count, qlo, qhi) => {
      const lo = percentile(img, qlo), hi = percentile(img, qhi);
      if (hi - lo < 4) return;
      for (let j = 1; j <= count; j++) masks.push({ img, t: lo + (hi - lo) * j / (count + 1) });
    };
    levels(Wt, 12, 0.05, 0.995);
    levels(L, 6, 0.05, 0.995);
    // Adaptive: brighter than the local mean (handles vignetting and gradients).
    const R = Math.max(4, Math.round(Math.max(sw, sh) / 8));
    const integral = new Float64Array((sw + 1) * (sh + 1));
    for (let y = 0; y < sh; y++) {
      let rowSum = 0;
      for (let x = 0; x < sw; x++) { rowSum += Wt[y * sw + x]; integral[(y + 1) * (sw + 1) + x + 1] = integral[y * (sw + 1) + x + 1] + rowSum; }
    }
    const localMean = new Float32Array(n);
    for (let y = 0; y < sh; y++) {
      const ya = Math.max(0, y - R), yb = Math.min(sh, y + R + 1);
      for (let x = 0; x < sw; x++) {
        const xa = Math.max(0, x - R), xb = Math.min(sw, x + R + 1);
        const s = integral[yb * (sw + 1) + xb] - integral[ya * (sw + 1) + xb] - integral[yb * (sw + 1) + xa] + integral[ya * (sw + 1) + xa];
        localMean[y * sw + x] = s / ((yb - ya) * (xb - xa));
      }
    }
    for (const d of [8, 16, 28]) masks.push({ adaptive: d });

    const mask = new Uint8Array(n), labels = new Int32Array(n), stack = new Int32Array(n);
    const candidates = [];
    for (const m of masks) {
      if (m.adaptive) { for (let i = 0; i < n; i++) mask[i] = Wt[i] > localMean[i] + m.adaptive ? 1 : 0; }
      else { const img = m.img, t = m.t; for (let i = 0; i < n; i++) mask[i] = img[i] > t ? 1 : 0; }
      components(mask, sw, sh, minArea, maxArea, labels, stack, comp => {
        const c = analyseComponent(comp, labels, sw, sh, L, opts, imageArea);
        if (c) candidates.push(c);
      });
    }
    candidates.sort((a, b) => b.score - a.score);
    // Keep distinct regions only (same sheet appears at many thresholds).
    const distinct = [];
    for (const c of candidates) {
      const cx = c.quad.reduce((s, p) => s + p.x / 4, 0), cy = c.quad.reduce((s, p) => s + p.y / 4, 0);
      if (distinct.some(d => Math.hypot(d.cx - cx, d.cy - cy) < 0.25 * Math.sqrt(d.c.area))) continue;
      distinct.push({ c, cx, cy });
      if (distinct.length >= 4) break;
    }
    return distinct.map(d => d.c);
  }

  // ---------- full-resolution refinement ----------
  function makeSampler(data, W, H) {
    const lum = i => 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    return (x, y) => {
      let fx = x - 0.5, fy = y - 0.5;
      if (fx < 0) fx = 0; else if (fx > W - 1.001) fx = W - 1.001;
      if (fy < 0) fy = 0; else if (fy > H - 1.001) fy = H - 1.001;
      const x0 = fx | 0, y0 = fy | 0, ax = fx - x0, ay = fy - y0, i = (y0 * W + x0) * 4, j = i + W * 4;
      return (lum(i) * (1 - ax) + lum(i + 4) * ax) * (1 - ay) + (lum(j) * (1 - ax) + lum(j + 4) * ax) * ay;
    };
  }
  function fitLine(points) { // weighted total least squares; points {x, y, w}
    let sw = 0, mx = 0, my = 0;
    for (const p of points) { sw += p.w; mx += p.w * p.x; my += p.w * p.y; }
    mx /= sw; my /= sw;
    let sxx = 0, sxy = 0, syy = 0;
    for (const p of points) { const dx = p.x - mx, dy = p.y - my; sxx += p.w * dx * dx; sxy += p.w * dx * dy; syy += p.w * dy * dy; }
    const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy); // direction of largest spread
    const nx = -Math.sin(theta), ny = Math.cos(theta);
    return { nx, ny, c: nx * mx + ny * my };
  }
  function intersect(l1, l2) {
    const det = l1.nx * l2.ny - l1.ny * l2.nx;
    if (Math.abs(det) < 1e-9) return null;
    return { x: (l1.c * l2.ny - l1.ny * l2.c) / det, y: (l1.nx * l2.c - l1.c * l2.nx) / det };
  }
  function refineEdge(sample, a, b, radius, W, H, polarity = 1) {
    const len = dist(a, b);
    const dx = (b.x - a.x) / len, dy = (b.y - a.y) / len, nx = -dy, ny = dx;
    const count = Math.max(12, Math.min(160, Math.round(len / 4)));
    const step = 0.5, ns = Math.round(radius / step);
    const profile = new Float64Array(2 * ns + 1);
    const found = [];
    const margin = Math.max(0.06 * len, radius + 2);
    for (let s = 0; s < count; s++) {
      const t = margin + (len - 2 * margin) * (s + 0.5) / count;
      const px = a.x + dx * t, py = a.y + dy * t;
      for (let k = -ns; k <= ns; k++) {
        const o = k * step;
        let v = 0;
        for (const tt of [-1, 0, 1]) v += sample(px + nx * o + dx * tt, py + ny * o + dy * tt);
        profile[k + ns] = polarity * v / 3;
      }
      let bestK = -1, best = -Infinity;
      for (let k = 2; k <= 2 * ns - 2; k++) {
        const d = profile[k + 2] - profile[k - 2];
        if (d > best) { best = d; bestK = k; }
      }
      if (bestK < 3 || bestK > 2 * ns - 3 || best <= 0) continue;
      const dm = profile[bestK + 1] - profile[bestK - 3], d0 = best, dp = profile[bestK + 3] - profile[bestK - 1];
      const den = dm - 2 * d0 + dp;
      const off = den < 0 ? Math.max(-1, Math.min(1, 0.5 * (dm - dp) / den)) : 0;
      const o = ((bestK - ns) + off) * step;
      const x = px + nx * o, y = py + ny * o;
      if (x < 0 || y < 0 || x > W || y > H) continue;
      found.push({ x, y, w: best, strength: best / 2 }); // strength ~ luminance step per px*2
    }
    if (found.length < 8) return null;
    let pts = found, line = fitLine(pts);
    for (let iter = 0; iter < 4; iter++) {
      const res = found.map(p => Math.abs(line.nx * p.x + line.ny * p.y - line.c));
      const sorted = res.slice().sort((u, v) => u - v);
      const mad = sorted[sorted.length >> 1] * 1.4826;
      const thr = Math.max(0.6, 2.5 * mad);
      pts = found.filter((p, i) => res[i] <= thr);
      if (pts.length < 8) return null;
      line = fitLine(pts);
    }
    let ss = 0;
    for (const p of pts) { const r = line.nx * p.x + line.ny * p.y - line.c; ss += r * r; }
    const strengths = pts.map(p => p.strength).sort((u, v) => u - v);
    return { line, inlierFraction: pts.length / count, rms: Math.sqrt(ss / pts.length), strength: strengths[strengths.length >> 1] };
  }
  function refineQuad(sample, quad, radius, W, H, polarity = 1) {
    const edges = [];
    for (let i = 0; i < 4; i++) {
      const e = refineEdge(sample, quad[i], quad[(i + 1) % 4], radius, W, H, polarity);
      if (!e) return null;
      edges.push(e);
    }
    const corners = [];
    for (let i = 0; i < 4; i++) {
      const p = intersect(edges[(i + 3) % 4].line, edges[i].line);
      if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return null;
      corners.push(p);
    }
    return { corners, edges };
  }

  function detectPaper(image, options) {
    const opts = Object.assign({}, DEFAULTS, options || {});
    if (!image || !image.data || !Number.isInteger(image.width) || !Number.isInteger(image.height)) throw new Error('detectPaper needs {data, width, height}.');
    const W = image.width, H = image.height, data = image.data;
    if (W < 16 || H < 16 || data.length < W * H * 4) throw new Error('Image data does not match its dimensions.');
    const k = Math.max(1, Math.ceil(Math.max(W, H) / opts.maxSide));
    const { L, C, sw, sh } = downscale(data, W, H, k);
    const candidates = findCandidates(L, C, sw, sh, opts);
    const sample = makeSampler(data, W, H);
    for (const cand of candidates) {
      if (cand.score < opts.minScore) break;
      const found = refineCandidate(cand, k, sample, W, H, opts, 1);
      if (found) return found;
    }
    return null;
  }
  function refineCandidate(cand, k, sample, W, H, opts, polarity) {
      let quad = cand.quad.map(p => ({ x: p.x * k, y: p.y * k }));
      if (!opts.refine) return finish(quad, cand.score, cand.aspect);
      const coarse = quad;
      const r1 = refineQuad(sample, quad, Math.max(4, 2 * k + 3), W, H, polarity);
      if (!r1) return null;
      const r2 = refineQuad(sample, r1.corners, 3, W, H, polarity);
      if (!r2) return null;
      quad = r2.corners;
      // Validate: straight, consistent edges, close to the coarse shape.
      const shift = Math.max(...quad.map((p, i) => dist(p, coarse[i])));
      const ok = r2.edges.every(e => e.inlierFraction >= 0.5 && e.rms <= 1.5)
        && shift <= Math.max(6, 3 * k) && cornerAnglesOk(quad, 35)
        && quad.every(p => p.x >= 0 && p.y >= 0 && p.x <= W && p.y <= H);
      if (!ok) return null;
      const aspect = aspectOf(quad);
      if (aspect < opts.minAspect || aspect > opts.maxAspect) return null;
      const inlier = Math.min(...r2.edges.map(e => e.inlierFraction));
      const straight = Math.max(...r2.edges.map(e => e.rms));
      const score = cand.score * Math.min(1, inlier / 0.8) * (straight <= 0.6 ? 1 : 1 - 0.4 * (straight - 0.6) / 0.9);
      if (score < opts.minScore) return null;
      return finish(quad, score, aspect);
  }

  /**
   * Find the rectangle the user tapped. Grows a region of similar colour outward from
   * the tap at increasing tolerances (stopping when it leaks to the photo border), keeps
   * the most rectangle-like region, and refines its edges at full resolution. Works for
   * a bright sheet on a light wall and for a dark screen (either contrast polarity).
   * Returns null rather than a rectangle that does not contain the tap.
   */
  function detectPaperAt(image, point, options) {
    if (!image || !image.data || !Number.isInteger(image.width) || !Number.isInteger(image.height)) throw new Error('detectPaperAt needs {data, width, height}.');
    const W = image.width, H = image.height;
    if (W < 16 || H < 16 || image.data.length < W * H * 4) throw new Error('Image data does not match its dimensions.');
    if (!point || !(point.x >= 0 && point.x <= W && point.y >= 0 && point.y <= H)) throw new Error('The tap must be inside the photo.');
    // Try a few working sizes and colour weightings; keep the cleanest outline.
    let best = null;
    for (const maxSide of [800, 560, 1120]) {
      for (const chromaWeight of [2, 4, 1]) {
        const opts = Object.assign({}, DEFAULTS, { maxSide, minEdgeContrast: 3, minScore: 0.08, chromaWeight, rejectFramed: false }, options || {});
        const found = detectAtOnce(image, point, opts);
        if (found && (!best || found.score > best.score)) best = found;
      }
      if (best && best.score >= 0.3) break;   // clean enough; skip the slower sizes
    }
    return best;
  }
  function detectAtOnce(image, point, opts) {
    const W = image.width, H = image.height, data = image.data;
    const k = Math.max(1, Math.ceil(Math.max(W, H) / opts.maxSide));
    const { L, C, sw, sh } = downscale(data, W, H, k);
    const n = sw * sh, sx = Math.min(sw - 1, Math.floor(point.x / k)), sy = Math.min(sh - 1, Math.floor(point.y / k));
    const around = [], aroundC = [];
    for (let y = Math.max(0, sy - 2); y <= Math.min(sh - 1, sy + 2); y++) for (let x = Math.max(0, sx - 2); x <= Math.min(sw - 1, sx + 2); x++) { around.push(L[y * sw + x]); aroundC.push(C[y * sw + x]); }
    const Ls = percentile(around, 0.5), Cs = percentile(aroundC, 0.5);
    // Similarity to the tapped colour: a white sheet on a cream wall differs mostly in
    // colour (chroma), not brightness, so chroma counts double.
    const sim = (l, c) => Math.max(0, 255 - Math.abs(l - Ls) - opts.chromaWeight * Math.abs(c - Cs));
    const S = new Float32Array(n);
    for (let i = 0; i < n; i++) S[i] = sim(L[i], C[i]);
    const labels = new Int32Array(n), stack = new Int32Array(n), maxArea = opts.maxAreaFraction * n;
    const results = [];
    let label = 0;
    for (const tol of [6, 9, 13, 18, 24, 32, 42, 55]) {
      label++;
      let top = 0, count = 0, leaked = false, x0 = sx, x1 = sx, y0 = sy, y1 = sy;
      stack[top++] = sy * sw + sx; labels[sy * sw + sx] = label;
      while (top) {
        const p = stack[--top], y = (p / sw) | 0, x = p - y * sw;
        count++;
        if (x === 0 || y === 0 || x === sw - 1 || y === sh - 1 || count > maxArea) { leaked = true; break; }
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (const q of [p - 1, p + 1, p - sw, p + sw]) {
          if (labels[q] !== label && S[q] >= 255 - tol) { labels[q] = label; stack[top++] = q; }
        }
      }
      if (leaked) break;   // larger tolerances only leak further
      if (count < Math.max(30, opts.minAreaFraction * n)) continue;
      const a = analyseComponent({ label, x0, x1, y0, y1 }, labels, sw, sh, S, opts, n, 1);
      if (a) results.push({ ...a, tol });
    }
    if (!results.length) return null;
    const lum = i => 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    const chroma = i => { const r = data[i], g = data[i + 1], b = data[i + 2]; return Math.max(r, g, b) - Math.min(r, g, b); };
    const at = i => sim(lum(i), chroma(i));
    const sample = (x, y) => {
      let fx = x - 0.5, fy = y - 0.5;
      if (fx < 0) fx = 0; else if (fx > W - 1.001) fx = W - 1.001;
      if (fy < 0) fy = 0; else if (fy > H - 1.001) fy = H - 1.001;
      const x0 = fx | 0, y0 = fy | 0, ax = fx - x0, ay = fy - y0, i = (y0 * W + x0) * 4, j = i + W * 4;
      return (at(i) * (1 - ax) + at(i + 4) * ax) * (1 - ay) + (at(j) * (1 - ax) + at(j + 4) * ax) * ay;
    };
    // Refine every region and keep the cleanest result (the score includes edge
    // straightness and inlier share), so one edge caught on wall texture loses.
    let bestFound = null;
    for (const cand of results) {
      const found = refineCandidate(cand, k, sample, W, H, opts, 1);
      if (found && insideQuad(found.corners, point) && (!bestFound || found.score > bestFound.score)) bestFound = found;
    }
    return bestFound && { ...bestFound, method: 'tap' };
  }
  function insideQuad(q, p) {
    let sign = 0;
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4], c = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
      if (c !== 0) { if (sign && Math.sign(c) !== sign) return false; sign = Math.sign(c); }
    }
    return true;
  }
  function finish(quad, score, aspect) {
    return { corners: orderCorners(quad).map(p => ({ x: p.x, y: p.y })), score: Math.round(score * 1000) / 1000, aspect: Math.round(aspect * 10000) / 10000 };
  }

  return { detectPaper, detectPaperAt, orderCorners, DEFAULTS };
}));
