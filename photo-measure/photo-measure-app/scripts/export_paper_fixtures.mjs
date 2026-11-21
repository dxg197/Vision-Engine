#!/usr/bin/env node
// Export parity fixtures for the Rust port of web/core/paper.js
// (../core/src/reference.rs). Images come from the deterministic synthetic
// generator in tests/paper.test.cjs (loaded from that file, not copied), are
// written as RGB8 PNGs, and the JS detector's result on the same RGBA pixels
// is recorded next to them in manifest.json. Tap cases (a `tap` member)
// record detectPaperAt at that point instead; their scenes (a cream wall with
// a white sheet of the same brightness and a framed white sign, after
// tests/paper-tap.test.cjs, and a dark screen in a bezel) are drawn below.
//
//   /opt/homebrew/bin/node scripts/export_paper_fixtures.mjs [outputDir]
//
// Deterministic: the generator is seeded, and the PNG encoder below is a
// fixed function of the pixels.
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

const require = createRequire(import.meta.url);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const {detectPaper, detectPaperAt} = require(path.join(root, 'web/core/paper.js'));
const outDir = path.resolve(process.argv[2] || path.join(root, '../core/tests/fixtures/paper'));

// ------------------------------------------------- generator from the test
const testSource = fs.readFileSync(path.join(root, 'tests/paper.test.cjs'), 'utf8');
const start = testSource.indexOf('// ---------- deterministic synthetic image generator');
const end = testSource.indexOf('function expectCorners');
if (start < 0 || end < 0) throw new Error('generator section not found in tests/paper.test.cjs');
const G = vm.runInNewContext(
  testSource.slice(start, end) +
  '\n({rng, homographyFromRect, invert3, sheetCorners, render, boxBlur, vignette, beigeWall, offWhiteWall, blueGreyTexture, woodStripes, PAPER_W, PAPER_H});',
  {Math, Uint8ClampedArray, Uint8Array, Float32Array, Array, Number});
const {sheetCorners, render} = G;
// Fixture size: per-pixel noise does not compress (a 1024 x 768 test-suite image
// is ~1.3 MB of PNG), so most fixtures use the test-suite backgrounds with
// their per-pixel random texture frozen (rnd -> 0.5) and render noise 0; the
// smooth structure (vignetting, gradients, stripes, text, blur, shadows,
// anti-aliased edges) is kept. Cases marked `realistic` use the generator
// exactly as the test suite does, noise included.
function smooth(factory) {
  const f = (W, H) => { const bg = factory(W, H); return (x, y) => bg(x, y, () => 0.5); };
  Object.defineProperty(f, 'name', {value: `smooth_${factory.name}`});
  return f;
}
const beigeWall = smooth(G.beigeWall), offWhiteWall = smooth(G.offWhiteWall);
const blueGreyTexture = smooth(G.blueGreyTexture), woodStripes = smooth(G.woodStripes);
const REAL = {beigeWall: G.beigeWall};

// ------------------------------------------------------------ PNG writer
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(buf) { let c = 0xffffffff; for (const b of buf) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
}
// RGB8 PNG; per row the filter (0..4) with the smallest sum of |signed bytes| is used.
function encodePng(rgba, w, h) {
  const stride = w * 3, raw = Buffer.alloc((stride + 1) * h);
  const rgb = Buffer.alloc(stride * h);
  for (let i = 0, j = 0; i < w * h * 4; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
  const cand = [0, 1, 2, 3, 4].map(() => Buffer.alloc(stride));
  for (let y = 0; y < h; y++) {
    const cur = rgb.subarray(y * stride, (y + 1) * stride), prev = y ? rgb.subarray((y - 1) * stride, y * stride) : Buffer.alloc(stride);
    for (let x = 0; x < stride; x++) {
      const a = x >= 3 ? cur[x - 3] : 0, b = prev[x], c = x >= 3 ? prev[x - 3] : 0;
      const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
      const paeth = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      cand[0][x] = cur[x]; cand[1][x] = cur[x] - a; cand[2][x] = cur[x] - b;
      cand[3][x] = cur[x] - ((a + b) >> 1); cand[4][x] = cur[x] - paeth;
    }
    let best = 0, bestCost = Infinity;
    for (let f = 0; f < 5; f++) { let s = 0; for (const v of cand[f]) s += v < 128 ? v : 256 - v; if (s < bestCost) { bestCost = s; best = f; } }
    raw[y * (stride + 1)] = best; cand[best].copy(raw, y * (stride + 1) + 1);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw, {level: 9, memLevel: 9})), chunk('IEND', Buffer.alloc(0))]);
}

// --------------------------------------------- camera-projected sheets
// A flat w x h mm sheet seen by a pinhole camera K = [f 0 cx; 0 f cy; 0 0 1]
// after rotations about x (tilt), y (pan) and z (roll), at distance d mm.
// Corners are returned in sheet order (0,0),(w,0),(w,h),(0,h) as render() wants.
function cameraSheet({W, H, f, wmm, hmm, tiltDeg, panDeg, rollDeg, d, ox = 0, oy = 0}) {
  const r = v => v * Math.PI / 180;
  const [a, b, c] = [r(tiltDeg), r(panDeg), r(rollDeg)];
  const Rx = [[1, 0, 0], [0, Math.cos(a), -Math.sin(a)], [0, Math.sin(a), Math.cos(a)]];
  const Ry = [[Math.cos(b), 0, Math.sin(b)], [0, 1, 0], [-Math.sin(b), 0, Math.cos(b)]];
  const Rz = [[Math.cos(c), -Math.sin(c), 0], [Math.sin(c), Math.cos(c), 0], [0, 0, 1]];
  const mul = (A, B) => A.map(row => B[0].map((_, j) => row.reduce((s, v, k) => s + v * B[k][j], 0)));
  const R = mul(mul(Rx, Ry), Rz);
  const cx = W / 2, cy = H / 2;
  const corners = [[0, 0], [wmm, 0], [wmm, hmm], [0, hmm]].map(([u, v]) => {
    const P = [u - wmm / 2, v - hmm / 2, 0];
    const X = R.map(row => row[0] * P[0] + row[1] * P[1] + row[2] * P[2]);
    const Z = X[2] + d;
    return {x: f * (X[0] + ox) / Z + cx, y: f * (X[1] + oy) / Z + cy};
  });
  return {corners, intrinsics: {fx: f, fy: f, cx, cy, width: W, height: H}};
}

// ------------------------------------------------------------- cases
const LETTER = [215.9, 279.4], A4 = [210, 297], LEGAL = [215.9, 355.6];
const cases = [];
function sheet(name, {W, H, bg, truth, opts = {}, renderOpts = {}, reference = null, intrinsics = null, realistic = false}) {
  cases.push({name, W, H, bg, truth, opts, renderOpts: realistic ? renderOpts : {noise: 0, ...renderOpts}, reference, intrinsics, realistic});
}
function none(name, {W, H, bg, extra, seed, realistic = false}) {
  cases.push({name, W, H, bg, truth: null, opts: {}, renderOpts: realistic ? {extra, seed} : {extra, seed, noise: 0}, realistic});
}

// Scaled copies of the test-suite geometry at Diamond's 1024 px limit.
{
  const W = 1024, H = 768, s = W / 3000;
  sheet('portrait_beige_1024', {W, H, bg: beigeWall, truth: sheetCorners({cx: 1450 * s, cy: 1150 * s, short: 700 * s, keyX: 0.04}), renderOpts: {seed: 11}, reference: 'us_letter'});
  sheet('landscape_bluegrey_1024', {W, H, bg: blueGreyTexture, truth: sheetCorners({cx: 1600 * s, cy: 1000 * s, short: 650 * s, landscape: true, keyY: 0.05}), renderOpts: {seed: 12}, reference: 'us_letter'});
  sheet('strong_perspective_wood_1024', {W, H, bg: woodStripes, truth: sheetCorners({cx: 1500 * s, cy: 1100 * s, short: 900 * s, keyX: 0.35, keyY: 0.15, rotDeg: -8}), renderOpts: {seed: 14}});
  sheet('small_sheet_1024', {W, H, bg: beigeWall, truth: sheetCorners({cx: 2100 * s, cy: 700 * s, short: 300 * s, rotDeg: 12, keyX: 0.05}), renderOpts: {seed: 15}});
  const shadow = (x, y, col) => { const g = 1 - 0.25 * Math.max(0, Math.min(1, (x - 1100 * s) / (700 * s))); return col.map(c => c * g); };
  sheet('offwhite_shadow_1024', {W, H, bg: offWhiteWall, truth: sheetCorners({cx: 1300 * s, cy: 1200 * s, short: 750 * s, rotDeg: -5, keyX: 0.08}), renderOpts: {extra: shadow, seed: 16}, reference: 'us_letter'});
  sheet('a4_blur1_1024', {W, H, bg: offWhiteWall, truth: sheetCorners({cx: 1500 * s, cy: 1100 * s, short: 680 * s, aspect: 297 / 210, rotDeg: 3, keyX: 0.06}), renderOpts: {blur: 1, seed: 18}, reference: 'a4'});
  // The generator exactly as the test suite runs it (per-pixel texture and noise).
  sheet('portrait_beige_1024_realistic', {W, H, bg: REAL.beigeWall, truth: sheetCorners({cx: 1450 * s, cy: 1150 * s, short: 700 * s, keyX: 0.04}), renderOpts: {seed: 11}, reference: 'us_letter', realistic: true});
  // Same image, non-default options (refine off; smaller working image).
  sheet('portrait_beige_1024_norefine', {W, H, bg: beigeWall, truth: sheetCorners({cx: 1450 * s, cy: 1150 * s, short: 700 * s, keyX: 0.04}), renderOpts: {seed: 11}, opts: {refine: false}});
  sheet('portrait_beige_1024_maxside400', {W, H, bg: beigeWall, truth: sheetCorners({cx: 1450 * s, cy: 1150 * s, short: 700 * s, keyX: 0.04}), renderOpts: {seed: 11}, opts: {maxSide: 400}});
}
{
  const W = 768, H = 1024, s = W / 2250;
  sheet('rotated30_portrait_768x1024', {W, H, bg: beigeWall, truth: sheetCorners({cx: 1100 * s, cy: 1500 * s, short: 800 * s, rotDeg: 30}), renderOpts: {seed: 13}});
}
{
  const W = 1024, H = 768, s = W / 2400;
  sheet('blur2_text_rot95_1024', {W, H, bg: beigeWall, truth: sheetCorners({cx: 1200 * s, cy: 900 * s, short: 600 * s, rotDeg: 95, keyY: 0.1}), renderOpts: {blur: 2, seed: 17}});
}
// Real pinhole projections with known intrinsics (reference matching end to end).
{
  const W = 1024, H = 768, f = 880;
  const cam = (wh, p) => cameraSheet({W, H, f, wmm: wh[0], hmm: wh[1], ...p});
  let c = cam(LETTER, {tiltDeg: 28, panDeg: -12, rollDeg: 7, d: 760, ox: 20, oy: -10});
  sheet('camera_letter_1024', {W, H, bg: beigeWall, truth: c.corners, renderOpts: {seed: 31}, reference: 'us_letter', intrinsics: c.intrinsics});
  c = cam(A4, {tiltDeg: -24, panDeg: 18, rollDeg: -20, d: 800, ox: -30, oy: 15});
  sheet('camera_a4_1024', {W, H, bg: blueGreyTexture, truth: c.corners, renderOpts: {seed: 32}, reference: 'a4', intrinsics: c.intrinsics});
  c = cam(LEGAL, {tiltDeg: 22, panDeg: 20, rollDeg: 95, d: 900, ox: 0, oy: 20});
  sheet('camera_legal_1024', {W, H, bg: woodStripes, truth: c.corners, renderOpts: {seed: 33}, reference: 'us_legal', intrinsics: c.intrinsics});
  // A square card stock sheet under strong tilt: image aspect is sheet-like, metric aspect is 1.
  c = cam([200, 200], {tiltDeg: 40, panDeg: 5, rollDeg: 3, d: 650});
  sheet('camera_square_1024', {W, H, bg: beigeWall, truth: c.corners, renderOpts: {seed: 34, text: false}, reference: null, intrinsics: c.intrinsics});
}
// Negatives at 1024 px.
{
  const W = 1024, H = 768, s = W / 3000;
  none('neg_plain_wall_1024', {W, H, bg: offWhiteWall, seed: 21});
  none('neg_white_blob_1024', {W, H, bg: beigeWall, seed: 22, extra: (x, y, col) => {
    const dx = x - 1500 * s, dy = y - 1100 * s, a = Math.atan2(dy, dx), r = 500 * s * (1 + 0.18 * Math.sin(3 * a) + 0.08 * Math.cos(5 * a));
    return Math.hypot(dx, dy) < r ? [245, 244, 240] : col;
  }});
  none('neg_white_ellipse_1024', {W, H, bg: blueGreyTexture, seed: 23, extra: (x, y, col) => (((x - 1400 * s) / (600 * s)) ** 2 + ((y - 1100 * s) / (420 * s)) ** 2 < 1 ? [248, 248, 246] : col)});
  none('neg_bright_window_1024', {W, H, bg: beigeWall, seed: 24, extra: (x, y, col) => (x > 1900 * s && x < 2700 * s && y < 1100 * s ? [252, 252, 255] : col)});
}
// About 2000 px (above Diamond's limit, inside the 4096 px FFI limit).
{
  const W = 2000, H = 1500, s = W / 3000;
  sheet('portrait_beige_2000', {W, H, bg: beigeWall, truth: sheetCorners({cx: 1450 * s, cy: 1150 * s, short: 700 * s, keyX: 0.04}), renderOpts: {seed: 41}, reference: 'us_letter'});
  sheet('strong_perspective_wood_2000', {W, H, bg: woodStripes, truth: sheetCorners({cx: 1500 * s, cy: 1100 * s, short: 900 * s, keyX: 0.35, keyY: 0.15, rotDeg: -8}), renderOpts: {seed: 44}});
  none('neg_bright_window_2000', {W, H, bg: beigeWall, seed: 45, extra: (x, y, col) => (x > 1900 * s && x < 2700 * s && y < 1100 * s ? [252, 252, 255] : col)});
}

// ------------------------------------------------------ tap-selection scenes
// The scene of tests/paper-tap.test.cjs (a 1500 x 2000 photo): a stipple-textured
// cream wall (brightness ~196), a neutral white sheet of the same brightness with
// slight keystone, and a white sign (238) in a dark frame. Drawn here at any size
// by evaluating the original scene at ((x + 0.5) / s, (y + 0.5) / s), s = W / 1500.
// With noise = 1 and W = 1500 this is the test's image pixel for pixel (same rng
// call order); noise = 0 freezes the per-pixel random texture (r -> 0.5) so the
// PNG stays small, keeping the sinusoidal stipple.
function rngXor(seed) { let s = seed >>> 0 || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
function insideQuad(q, x, y) {
  let sign = 0;
  for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4], c = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x); if (c) { if (sign && Math.sign(c) !== sign) return false; sign = Math.sign(c); } }
  return true;
}
const TAP_PAPER = [{x: 1000, y: 900}, {x: 1270, y: 890}, {x: 1285, y: 1240}, {x: 1012, y: 1250}];
const TAP_SIGN = [{x: 150, y: 700}, {x: 420, y: 700}, {x: 420, y: 900}, {x: 150, y: 900}];
const TAP_SIGN_INNER = [{x: 165, y: 715}, {x: 405, y: 715}, {x: 405, y: 885}, {x: 165, y: 885}];
function tapScene(W, H, seed, noise) {
  const s = W / 1500, data = new Uint8ClampedArray(W * H * 4), r0 = rngXor(seed);
  const r = noise ? r0 : () => 0.5;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const X = s === 1 ? x + 0.5 : (x + 0.5) / s, Y = s === 1 ? y + 0.5 : (y + 0.5) / s;
    const xi = X - 0.5, yi = Y - 0.5;
    const t = (r() - 0.5) * 24 + 8 * Math.sin(xi * 0.21) * Math.sin(yi * 0.17);
    let c = [200 + t, 196 + t, 185 + t];
    if (insideQuad(TAP_SIGN, X, Y)) c = insideQuad(TAP_SIGN_INNER, X, Y) ? [238, 238, 236] : [70, 60, 55];
    if (insideQuad(TAP_PAPER, X, Y)) { const n = (r() - 0.5) * 6; c = [198 + n, 199 + n, 201 + n]; }
    const i = (y * W + x) * 4; data[i] = c[0]; data[i + 1] = c[1]; data[i + 2] = c[2]; data[i + 3] = 255;
  }
  return {data, width: W, height: H};
}
const scalePts = (q, s) => q.map(p => ({x: p.x * s, y: p.y * s}));
// A dark screen (16:9, slight keystone) inside a slightly larger dark bezel on a light wall.
const SCREEN_BEZEL = [{x: 292, y: 208}, {x: 768, y: 196}, {x: 776, y: 478}, {x: 286, y: 486}];
const SCREEN = [{x: 306, y: 222}, {x: 754, y: 211}, {x: 761, y: 464}, {x: 300, y: 471}];
function darkScreenScene(W, H) {
  const data = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const X = x + 0.5, Y = y + 0.5;
    const g = 6 * Math.sin(x * 0.013) + 4 * Math.cos(y * 0.019) - 10 * (x / W);
    let c = [214 + g, 210 + g, 201 + g];
    if (insideQuad(SCREEN_BEZEL, X, Y)) c = [40, 40, 43];
    if (insideQuad(SCREEN, X, Y)) { const v = 14 + 8 * (Y - 211) / 260; c = [v, v + 2, v + 7]; }
    const i = (y * W + x) * 4; data[i] = c[0]; data[i + 1] = c[1]; data[i + 2] = c[2]; data[i + 3] = 255;
  }
  return {data, width: W, height: H};
}
function custom(name, {W, H, key, make, truth = null, tap = null, opts = {}, realistic = false}) {
  cases.push({name, W, H, image: {key, make}, truth, tap, opts, realistic, renderOpts: {}, reference: null, intrinsics: null});
}
// The tap scene at Diamond's limit (768 x 1024) with the test's per-pixel noise, and frozen at 1500 x 2000.
{
  const W = 768, H = 1024, s = W / 1500, key = 'tap_scene_768x1024';
  const make = () => tapScene(W, H, 9664, 1), paper = scalePts(TAP_PAPER, s);
  // Automatic detection: the frame check rejects the sign (default) ...
  custom('framed_sign_auto_768x1024', {W, H, key, make, truth: null, realistic: true});
  // ... and without it the sign's white panel is taken.
  custom('framed_sign_auto_noframecheck_768x1024', {W, H, key, make, truth: scalePts(TAP_SIGN_INNER, s), opts: {rejectFramed: false}, realistic: true});
  custom('tap_sheet_768x1024', {W, H, key, make, truth: paper, tap: {x: 1140 * s, y: 1070 * s}, realistic: true});
  custom('tap_sheet_second_point_768x1024', {W, H, key, make, truth: paper, tap: {x: 1060 * s, y: 960 * s}, realistic: true});
  custom('tap_bare_wall_768x1024', {W, H, key, make, tap: {x: 700 * s, y: 1500 * s}, realistic: true});
  custom('tap_sign_768x1024', {W, H, key, make, truth: scalePts(TAP_SIGN_INNER, s), tap: {x: 285 * s, y: 800 * s}, realistic: true});
  custom('tap_image_corner_768x1024', {W, H, key, make, tap: {x: W, y: H}, realistic: true});
}
{
  const W = 1500, H = 2000, key = 'tap_scene_1500x2000_smooth', make = () => tapScene(W, H, 9664, 0);
  custom('framed_sign_auto_1500x2000', {W, H, key, make});
  custom('tap_sheet_1500x2000', {W, H, key, make, truth: TAP_PAPER, tap: {x: 1140, y: 1070}});
}
{
  const W = 1024, H = 768, key = 'tap_dark_screen_1024', make = () => darkScreenScene(W, H);
  // The JS outlines the bezel's outer edge, not the screen: at tolerance 24 the
  // tapped region takes in the bezel (40 vs ~18), and that region scores higher.
  custom('tap_dark_screen_1024', {W, H, key, make, truth: SCREEN_BEZEL, tap: {x: 530, y: 340}});
  custom('dark_screen_auto_1024', {W, H, key, make});
}

// ------------------------------------------------------------- export
fs.mkdirSync(outDir, {recursive: true});
const manifest = {generator: 'photo-measure-app/tests/paper.test.cjs', detector: 'photo-measure-app/web/core/paper.js', cases: []};
const images = new Map();
let total = 0;
for (const c of cases) {
  const key = c.image ? c.image.key : JSON.stringify([c.W, c.H, c.bg.name, c.truth, c.renderOpts.seed, c.realistic]);
  let img = images.get(key);
  const file = img ? img.file : `${c.image ? c.image.key : c.name}.png`;
  if (!img) {
    img = c.image ? c.image.make() : render({width: c.W, height: c.H, background: c.bg(c.W, c.H), corners: c.truth, ...c.renderOpts});
    img.file = file;
    images.set(key, img);
    const png = encodePng(img.data, c.W, c.H);
    fs.writeFileSync(path.join(outDir, file), png);
    total += png.length;
  }
  const t0 = process.hrtime.bigint();
  const r = c.tap ? detectPaperAt(img, c.tap, c.opts) : detectPaper(img, c.opts);
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  manifest.cases.push({
    name: c.name, file, width: c.W, height: c.H, options: c.opts,
    ...(c.tap ? {tap: [c.tap.x, c.tap.y]} : {}),
    expected: r ? {corners: r.corners.map(p => [p.x, p.y]), score: r.score, aspect: r.aspect, ...(r.method ? {method: r.method} : {})} : null,
    truth: c.truth ? c.truth.map(p => [p.x, p.y]) : null,
    realistic: c.realistic, reference: c.reference || null, intrinsics: c.intrinsics || null, js_ms: Math.round(ms),
  });
  const err = r && c.truth ? Math.max(...r.corners.map(p => Math.min(...c.truth.map(t => Math.hypot(t.x - p.x, t.y - p.y))))) : null;
  process.stdout.write(`${c.name}: ${r ? `score ${r.score} aspect ${r.aspect}${err === null ? '' : ` truth error ${err.toFixed(2)} px`}` : 'null'} (${ms.toFixed(0)} ms)\n`);
}
// Drop PNGs from earlier exports that no case uses any more.
const written = new Set([...images.values()].map(i => i.file));
for (const f of fs.readdirSync(outDir)) if (f.endsWith('.png') && !written.has(f)) fs.unlinkSync(path.join(outDir, f));
fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 1) + '\n');
process.stdout.write(`${manifest.cases.length} cases, ${images.size} images, ${(total / 1e6).toFixed(2)} MB of PNG in ${outDir}\n`);
