'use strict';
// Tap-to-select: a white sheet on a cream wall of the same brightness (as in real
// photos), next to a white framed sign. Automatic detection may miss or pick the
// sign; a tap on the sheet must outline the sheet.
const assert = require('node:assert/strict');
const { detectPaper, detectPaperAt } = require('../web/core/paper.js');
let checks = 0;
function test(name, fn) { fn(); checks++; process.stdout.write(`PASS ${name}\n`); }

function rng(seed) { let s = seed >>> 0 || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
function inside(q, x, y) {
  let sign = 0;
  for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4], c = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x); if (c) { if (sign && Math.sign(c) !== sign) return false; sign = Math.sign(c); } }
  return true;
}
function scene(seed) {
  const W = 1500, H = 2000, data = new Uint8ClampedArray(W * H * 4), r = rng(seed);
  const paper = [{ x: 1000, y: 900 }, { x: 1270, y: 890 }, { x: 1285, y: 1240 }, { x: 1012, y: 1250 }];   // about 8.5 x 11 in, slight keystone
  const sign = [{ x: 150, y: 700 }, { x: 420, y: 700 }, { x: 420, y: 900 }, { x: 150, y: 900 }];
  const signInner = [{ x: 165, y: 715 }, { x: 405, y: 715 }, { x: 405, y: 885 }, { x: 165, y: 885 }];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    // Stipple-textured cream wall: brightness about 196, warm colour.
    const t = (r() - 0.5) * 24 + 8 * Math.sin(x * 0.21) * Math.sin(y * 0.17);
    let c = [200 + t, 196 + t, 185 + t];
    if (inside(sign, x + 0.5, y + 0.5)) c = inside(signInner, x + 0.5, y + 0.5) ? [238, 238, 236] : [70, 60, 55];
    if (inside(paper, x + 0.5, y + 0.5)) { const n = (r() - 0.5) * 6; c = [198 + n, 199 + n, 201 + n]; }   // neutral white, same brightness as the wall
    const i = (y * W + x) * 4; data[i] = c[0]; data[i + 1] = c[1]; data[i + 2] = c[2]; data[i + 3] = 255;
  }
  return { image: { data, width: W, height: H }, paper };
}
const { image, paper } = scene(9664);

test('a tap on a sheet the same brightness as a cream wall outlines the sheet', () => {
  const found = detectPaperAt(image, { x: 1140, y: 1070 });
  assert.ok(found, 'no outline');
  const err = Math.max(...found.corners.map(c => Math.min(...paper.map(p => Math.hypot(p.x - c.x, p.y - c.y)))));
  assert.ok(err < 3, `corner error ${err.toFixed(2)} px`);
  assert.equal(found.method, 'tap');
});
test('a tap elsewhere on the sheet gives the same outline', () => {
  const a = detectPaperAt(image, { x: 1140, y: 1070 }), b = detectPaperAt(image, { x: 1060, y: 960 });
  assert.ok(a && b);
  const d = Math.max(...a.corners.map(c => Math.min(...b.corners.map(p => Math.hypot(p.x - c.x, p.y - c.y)))));
  assert.ok(d < 2, `outlines differ by ${d.toFixed(2)} px`);
});
test('a tap on bare wall outlines nothing', () => {
  assert.equal(detectPaperAt(image, { x: 700, y: 1500 }), null);
});
test('the result always contains the tap', () => {
  const found = detectPaperAt(image, { x: 1140, y: 1070 });
  assert.ok(inside(found.corners, 1140, 1070));
});
test('a tap corrects an automatic pick of the framed sign', () => {
  // Known limitation: the automatic detector takes the sign's white panel here.
  const auto = detectPaper(image);
  const fixed = detectPaperAt(image, { x: 1140, y: 1070 });
  assert.ok(fixed && inside(fixed.corners, 1140, 1070) && !inside(fixed.corners, 285, 800));
  if (auto) process.stdout.write(`  (automatic pick ${inside(auto.corners, 285, 800) ? 'was the sign' : 'was not the sign'})\n`);
});
test('a tap outside the photo is rejected', () => {
  assert.throws(() => detectPaperAt(image, { x: -5, y: 10 }), /inside the photo/);
});
console.log(`${checks} tap-selection checks passed.`);
