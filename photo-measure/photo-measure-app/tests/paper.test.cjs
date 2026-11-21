'use strict';
// Paper-sheet detector on synthetic photos with known projective ground truth.
const assert = require('node:assert/strict');
const { detectPaper, orderCorners } = require('../web/core/paper.js');
let checks = 0;
function test(name, fn) { fn(); checks++; process.stdout.write(`PASS ${name}\n`); }

// ---------- deterministic synthetic image generator ----------
function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}
function homographyFromRect(w, h, q) { // maps (0,0),(w,0),(w,h),(0,h) -> q[0..3]
  const src = [[0, 0], [w, 0], [w, h], [0, h]], A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], u = q[i].x, v = q[i].y;
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  for (let c = 0; c < 8; c++) { // Gaussian elimination with partial pivoting
    let p = c; for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    for (let r = 0; r < 8; r++) if (r !== c) { const f = A[r][c] / A[c][c]; for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; }
  }
  return b.map((v, i) => v / A[i][i]).concat(1);
}
function invert3(m) {
  const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C;
  return [A, -(b * i - c * h), b * f - c * e, B, a * i - c * g, -(a * f - c * d), C, -(a * h - b * g), a * e - b * d].map(v => v / det);
}
// Corners of a sheet: centre, size of the short side in px, in-plane rotation, aspect, perspective (keystone) amounts.
function sheetCorners({ cx, cy, short, aspect = 279.4 / 215.9, rotDeg = 0, keyX = 0, keyY = 0, landscape = false }) {
  const w = short, h = short * aspect;
  let pts = [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]];
  // keystone: top edge shrinks by keyX, left edge shrinks by keyY (a projective-looking trapezoid)
  pts = pts.map(([x, y]) => [x * (1 - keyX * (0.5 - y / h)), y * (1 - keyY * (0.5 - x / w))]);
  if (landscape) pts = pts.map(([x, y]) => [-y, x]); // quarter turn clockwise on screen; order and orientation kept
  const r = rotDeg * Math.PI / 180, c = Math.cos(r), s = Math.sin(r);
  return pts.map(([x, y]) => ({ x: cx + x * c - y * s, y: cy + x * s + y * c }));
}
const PAPER_W = 215.9, PAPER_H = 279.4;
// Render: background(x, y, rnd) -> [r,g,b]; paper drawn by inverse homography with 4x4 supersampled edges.
function render({ width, height, background, corners, paperColor = [246, 245, 241], shade = () => 1, text = true, blur = 0, noise = 3, seed = 1, extra = null }) {
  const data = new Uint8ClampedArray(width * height * 4), rnd = rng(seed);
  const Hm = corners ? invert3(homographyFromRect(PAPER_W, PAPER_H, corners)) : null;
  const toPaper = (x, y) => { const z = Hm[6] * x + Hm[7] * y + Hm[8]; return [(Hm[0] * x + Hm[1] * y + Hm[2]) / z, (Hm[3] * x + Hm[4] * y + Hm[5]) / z]; };
  const inside = (x, y) => { const [u, v] = toPaper(x, y); return u >= 0 && u <= PAPER_W && v >= 0 && v <= PAPER_H; };
  const isText = (u, v) => { // lines of "words" inside 25 mm margins
    if (u < 25 || u > PAPER_W - 25 || v < 30 || v > PAPER_H - 30) return false;
    const line = Math.floor((v - 30) / 7), inLine = (v - 30) - line * 7;
    if (inLine > 3.2 || line % 9 === 8) return false;
    const word = Math.floor((u - 25) / 9 + (line * 0.37) % 1);
    return ((word * 7 + line * 3) % 5) !== 0 && ((u - 25) / 9 + (line * 0.37) % 1) % 1 < 0.8;
  };
  // corner-grid inside flags for edge supersampling
  let flags = null;
  if (corners) {
    flags = new Uint8Array((width + 1) * (height + 1));
    const xs = corners.map(p => p.x), ys = corners.map(p => p.y);
    const bx0 = Math.max(0, Math.floor(Math.min(...xs)) - 2), bx1 = Math.min(width, Math.ceil(Math.max(...xs)) + 2);
    const by0 = Math.max(0, Math.floor(Math.min(...ys)) - 2), by1 = Math.min(height, Math.ceil(Math.max(...ys)) + 2);
    for (let y = by0; y <= by1; y++) for (let x = bx0; x <= bx1; x++) flags[y * (width + 1) + x] = inside(x, y) ? 1 : 0;
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const bg = background(x + 0.5, y + 0.5, rnd);
    let col = bg;
    if (flags) {
      const f = flags[y * (width + 1) + x] + flags[y * (width + 1) + x + 1] + flags[(y + 1) * (width + 1) + x] + flags[(y + 1) * (width + 1) + x + 1];
      if (f) {
        const sh = shade(x + 0.5, y + 0.5);
        const [u, v] = toPaper(x + 0.5, y + 0.5);
        const pc = text && isText(u, v) ? [40, 40, 45] : paperColor;
        const pcol = [pc[0] * sh, pc[1] * sh, pc[2] * sh];
        let cover = 1;
        if (f < 4) { let n = 0; for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) if (inside(x + (i + 0.5) / 4, y + (j + 0.5) / 4)) n++; cover = n / 16; }
        col = [0, 1, 2].map(c => pcol[c] * cover + bg[c] * (1 - cover));
      }
    }
    if (extra) col = extra(x + 0.5, y + 0.5, col);
    const o = (y * width + x) * 4;
    data[o] = col[0]; data[o + 1] = col[1]; data[o + 2] = col[2]; data[o + 3] = 255;
  }
  if (blur) boxBlur(data, width, height, blur);
  if (noise) for (let i = 0; i < data.length; i += 4) { const n = (rnd() + rnd() + rnd() - 1.5) * 2 * noise; data[i] += n; data[i + 1] += n + (rnd() - 0.5) * noise; data[i + 2] += n + (rnd() - 0.5) * noise; }
  return { data, width, height };
}
function boxBlur(data, w, h, r) { // separable box blur of radius r on RGB
  const tmp = new Float32Array(w * h * 3), n = 2 * r + 1;
  for (let y = 0; y < h; y++) for (let c = 0; c < 3; c++) {
    let s = 0; for (let k = -r; k <= r; k++) s += data[(y * w + Math.min(w - 1, Math.max(0, k))) * 4 + c];
    for (let x = 0; x < w; x++) { tmp[(y * w + x) * 3 + c] = s / n; s += data[(y * w + Math.min(w - 1, x + r + 1)) * 4 + c] - data[(y * w + Math.max(0, x - r)) * 4 + c]; }
  }
  for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
    let s = 0; for (let k = -r; k <= r; k++) s += tmp[(Math.min(h - 1, Math.max(0, k)) * w + x) * 3 + c];
    for (let y = 0; y < h; y++) { data[(y * w + x) * 4 + c] = s / n; s += tmp[(Math.min(h - 1, y + r + 1) * w + x) * 3 + c] - tmp[(Math.max(0, y - r) * w + x) * 3 + c]; }
  }
}
// Backgrounds
const vignette = (w, h, amount) => (x, y) => 1 - amount * (((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2) / 2;
function beigeWall(w, h) { const v = vignette(w, h, 0.25); return (x, y, rnd) => { const g = v(x, y) * (1 + 0.04 * Math.sin(x / 37) * Math.sin(y / 53)) * (0.97 + 0.06 * rnd()); return [196 * g, 178 * g, 150 * g]; }; }
function offWhiteWall(w, h) { const v = vignette(w, h, 0.3); return (x, y, rnd) => { const g = v(x, y) * (0.92 + 0.08 * x / w) * (0.985 + 0.03 * rnd()); return [222 * g, 218 * g, 208 * g]; }; }
function blueGreyTexture(w, h) { const v = vignette(w, h, 0.2); return (x, y, rnd) => { const g = v(x, y) * (1 + 0.08 * Math.sin(x / 9 + 3 * Math.sin(y / 41)) + 0.05 * Math.sin((x + y) / 140)) * (0.95 + 0.1 * rnd()); return [120 * g, 135 * g, 150 * g]; }; }
function woodStripes(w, h) { return (x, y, rnd) => { const s = Math.sin(y / 6 + 2 * Math.sin(x / 300)) * 0.5 + 0.5, g = 0.8 + 0.25 * s + 0.05 * rnd(); return [150 * g, 100 * g, 60 * g]; }; }

function expectCorners(name, img, truth, opts = {}) {
  const t0 = process.hrtime.bigint();
  const r = detectPaper(img);
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  assert.ok(r, `${name}: no sheet detected`);
  // Truth is paper (0,0),(W,0),(W,H),(0,H): edge 0->1 is a short side, so a valid
  // answer is that cycle or its half-turn; the detector picks the one whose
  // first corner has the smaller x + y.
  const a = truth, b = [truth[2], truth[3], truth[0], truth[1]];
  const expected = (b[0].x + b[0].y < a[0].x + a[0].y) ? b : a;
  const errs = r.corners.map((p, i) => Math.hypot(p.x - expected[i].x, p.y - expected[i].y));
  const max = Math.max(...errs), rms = Math.sqrt(errs.reduce((s, e) => s + e * e, 0) / 4);
  process.stdout.write(`     ${name}: ${img.width}x${img.height} max ${max.toFixed(3)} px, rms ${rms.toFixed(3)} px, score ${r.score}, aspect ${r.aspect}, ${ms.toFixed(0)} ms\n`);
  assert.ok(max <= (opts.tol || 1.5), `${name}: corner error ${max.toFixed(2)} px (corners ${JSON.stringify(r.corners)})`);
  if (opts.first) assert.deepEqual(r.corners.map(p => [Math.round(p.x), Math.round(p.y)]), opts.first.map(p => [Math.round(p.x), Math.round(p.y)]));
  return { r, ms, max, rms };
}
function expectNone(name, img) {
  const t0 = process.hrtime.bigint();
  const r = detectPaper(img);
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  process.stdout.write(`     ${name}: ${r ? 'FALSE DETECTION ' + JSON.stringify(r) : 'null'} (${ms.toFixed(0)} ms)\n`);
  assert.equal(r, null, `${name}: expected no detection`);
}

// ---------- cases ----------
test('ordering helper: upright portrait gives TL, TR, BR, BL; landscape gives BL, TL, TR, BR', () => {
  const P = [{ x: 0, y: 0 }, { x: 85, y: 0 }, { x: 85, y: 110 }, { x: 0, y: 110 }];
  assert.deepEqual(orderCorners([P[2], P[1], P[0], P[3]]), P);
  const Lq = [{ x: 0, y: 0 }, { x: 110, y: 0 }, { x: 110, y: 85 }, { x: 0, y: 85 }];
  assert.deepEqual(orderCorners(Lq), [Lq[3], Lq[0], Lq[1], Lq[2]]);
});

const timings = [];
{
  const W = 3000, H = 2250;
  const truth = sheetCorners({ cx: 1450, cy: 1150, short: 700, keyX: 0.04 });
  test('portrait sheet on beige wall, mild perspective, 3000x2250, TL-first order', () => {
    const img = render({ width: W, height: H, background: beigeWall(W, H), corners: truth, seed: 11 });
    timings.push(expectCorners('portrait', img, truth, { first: truth }).ms);
  });
}
{
  const W = 3000, H = 2250;
  const truth = sheetCorners({ cx: 1600, cy: 1000, short: 650, landscape: true, keyY: 0.05 });
  test('landscape sheet on textured blue-grey wall', () => {
    const img = render({ width: W, height: H, background: blueGreyTexture(W, H), corners: truth, seed: 12 });
    timings.push(expectCorners('landscape', img, truth).ms);
  });
}
{
  const W = 2250, H = 3000;
  const truth = sheetCorners({ cx: 1100, cy: 1500, short: 800, rotDeg: 30 });
  test('sheet rotated 30 degrees in a portrait photo', () => {
    const img = render({ width: W, height: H, background: beigeWall(W, H), corners: truth, seed: 13 });
    timings.push(expectCorners('rotated 30', img, truth).ms);
  });
}
{
  const W = 3000, H = 2250;
  const truth = sheetCorners({ cx: 1500, cy: 1100, short: 900, keyX: 0.35, keyY: 0.15, rotDeg: -8 });
  test('strong perspective (35% keystone) on wood', () => {
    const img = render({ width: W, height: H, background: woodStripes(W, H), corners: truth, seed: 14 });
    timings.push(expectCorners('strong perspective', img, truth).ms);
  });
}
{
  const W = 3000, H = 2250;
  const truth = sheetCorners({ cx: 2100, cy: 700, short: 300, rotDeg: 12, keyX: 0.05 });
  test('small sheet (~2% of the image)', () => {
    const img = render({ width: W, height: H, background: beigeWall(W, H), corners: truth, seed: 15 });
    timings.push(expectCorners('small sheet', img, truth).ms);
  });
}
{
  const W = 3000, H = 2250;
  const truth = sheetCorners({ cx: 1300, cy: 1200, short: 750, rotDeg: -5, keyX: 0.08 });
  test('off-white wall darker than the paper, vignetting, soft shadow across the sheet', () => {
    // a soft cast shadow darkens wall and sheet alike towards the right
    const shadow = (x, y, col) => { const g = 1 - 0.25 * Math.max(0, Math.min(1, (x - 1100) / 700)); return col.map(c => c * g); };
    const img = render({ width: W, height: H, background: offWhiteWall(W, H), corners: truth, extra: shadow, seed: 16, noise: 4 });
    timings.push(expectCorners('off-white wall + shadow', img, truth).ms);
  });
}
{
  const W = 2400, H = 1800;
  const truth = sheetCorners({ cx: 1200, cy: 900, short: 600, rotDeg: 95, keyY: 0.1 });
  test('2 px box blur, printed text, 2400x1800', () => {
    const img = render({ width: W, height: H, background: beigeWall(W, H), corners: truth, blur: 2, seed: 17 });
    timings.push(expectCorners('blur 2px + text', img, truth).ms);
  });
}
{
  const W = 3000, H = 2250;
  const truth = sheetCorners({ cx: 1500, cy: 1100, short: 680, aspect: 297 / 210, rotDeg: 3, keyX: 0.06 });
  test('A4 aspect sheet, 1 px blur, off-white wall', () => {
    const img = render({ width: W, height: H, background: offWhiteWall(W, H), corners: truth, blur: 1, seed: 18 });
    timings.push(expectCorners('A4 + blur 1px', img, truth).ms);
  });
}

// ---------- negatives ----------
{
  const W = 3000, H = 2250;
  test('plain wall: no detection', () => expectNone('plain wall', render({ width: W, height: H, background: offWhiteWall(W, H), corners: null, seed: 21 })));
  test('white non-rectangular blob: no detection', () => {
    const bg = beigeWall(W, H);
    const blob = (x, y, col) => {
      const dx = x - 1500, dy = y - 1100, a = Math.atan2(dy, dx), r = 500 * (1 + 0.18 * Math.sin(3 * a) + 0.08 * Math.cos(5 * a));
      return Math.hypot(dx, dy) < r ? [245, 244, 240] : col;
    };
    expectNone('white blob', render({ width: W, height: H, background: bg, corners: null, extra: blob, seed: 22 }));
  });
  test('white ellipse: no detection', () => {
    const bg = blueGreyTexture(W, H);
    const ell = (x, y, col) => (((x - 1400) / 600) ** 2 + ((y - 1100) / 420) ** 2 < 1 ? [248, 248, 246] : col);
    expectNone('white ellipse', render({ width: W, height: H, background: bg, corners: null, extra: ell, seed: 23 }));
  });
  test('bright window touching the border: no detection', () => {
    const bg = beigeWall(W, H);
    const win = (x, y, col) => (x > 1900 && x < 2700 && y < 1100 ? [252, 252, 255] : col);
    expectNone('bright window', render({ width: W, height: H, background: bg, corners: null, extra: win, seed: 24 }));
  });
}

{
  const sorted = timings.slice().sort((a, b) => a - b);
  process.stdout.write(`     timing: median ${sorted[sorted.length >> 1].toFixed(0)} ms, max ${sorted[sorted.length - 1].toFixed(0)} ms over ${sorted.length} positive images (2400-3000 px)\n`);
}
console.log(`PASS ${checks} paper-detector checks`);
