'use strict';
// Floor-calibrated photo geometry against a synthetic camera with known pose.
const assert = require('node:assert/strict');
const F = require('../web/core/floor.js');
let checks = 0;
function test(name, fn) { fn(); checks++; process.stdout.write(`PASS ${name}\n`); }

// World: x right, y down (gravity), z forward; camera at the origin, floor at y = h.
function camera(pitchDeg, rollDeg, h) {
  const p = pitchDeg * Math.PI / 180, r = rollDeg * Math.PI / 180;
  // Camera looks down by `pitch` (rotation about x), then rolls about its optical axis.
  const Rx = [[1, 0, 0], [0, Math.cos(p), -Math.sin(p)], [0, Math.sin(p), Math.cos(p)]];
  const Rz = [[Math.cos(r), -Math.sin(r), 0], [Math.sin(r), Math.cos(r), 0], [0, 0, 1]];
  const mul = (A, B) => A.map(row => B[0].map((_, j) => row.reduce((s, v, k) => s + v * B[k][j], 0)));
  const R = mul(Rz, Rx);                              // world -> camera
  const apply = v => R.map(row => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
  const K = {fx: 2900, fy: 2900, cx: 1512, cy: 2016, width: 3024, height: 4032};
  const project = w => { const c = apply(w); return {x: K.fx * c[0] / c[2] + K.cx, y: K.fy * c[1] / c[2] + K.cy}; };
  return {cal: {...K, gravity: apply([0, 1, 0]), cameraHeightM: h}, project};
}
const close = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

const h = 1.45;
for (const [pitch, roll] of [[25, 0], [18, 4], [35, -7]]) {
  const {cal, project} = camera(pitch, roll, h);
  test(`floor point distance (pitch ${pitch}°, roll ${roll}°)`, () => {
    const r = F.measure(cal, 'point', [project([0.6, h, 4.0])]);
    close(r.values.horizontalM, Math.hypot(0.6, 4.0), 1e-9, 'ground');
    close(r.values.slantRangeM, Math.hypot(0.6, h, 4.0), 1e-9, 'slant');
    assert.ok(r.low < r.values.horizontalM && r.high > r.values.horizontalM && r.uncertainty > 0);
  });
  test(`floor length (pitch ${pitch}°)`, () => {
    const r = F.measure(cal, 'floor-length', [project([-0.8, h, 3.0]), project([0.9, h, 4.2])]);
    close(r.values.lengthM, Math.hypot(1.7, 1.2), 1e-9, 'length');
  });
  test(`object height from base and top (pitch ${pitch}°)`, () => {
    const r = F.measure(cal, 'height', [project([0.3, h, 3.5]), project([0.3, h - 2.03, 3.5])]);
    close(r.values.heightM, 2.03, 1e-9, 'height');
  });
  test(`wall window from wall base line (pitch ${pitch}°)`, () => {
    // Wall at z = 5 m (base line on the floor), window 0.9 m wide and 1.2 m tall.
    const pts = [[-1, h, 5], [1, h, 5], [-0.2, h - 1.0, 5], [0.7, h - 2.2, 5]].map(project);
    const r = F.measure(cal, 'wall', pts);
    close(r.values.lengthM, Math.hypot(0.9, 1.2), 1e-9, 'diagonal');
    close(r.values.horizontalM, 0.9, 1e-9, 'width');
    close(r.values.verticalM, 1.2, 1e-9, 'height');
  });
}
test('height error scales distances proportionally', () => {
  const {cal, project} = camera(25, 0, h);
  const p = project([0, h, 4]);
  const r = F.measure({...cal, cameraHeightM: h * 1.02}, 'point', [p]);
  close(r.values.horizontalM, 4 * 1.02, 1e-9, 'scaled');
});
test('points above the horizon are rejected', () => {
  const {cal, project} = camera(10, 0, h);
  assert.throws(() => F.measure(cal, 'point', [project([0, h - 3, 10])]), /horizon/);
});
test('missing camera data is rejected', () => {
  assert.throws(() => F.measure({fx: 1, fy: 1, cx: 0, cy: 0, width: 1, height: 1, gravity: [0, 1, 0]}, 'point', [{x: 0, y: 0}]), /camera data/);
});
test('far points get wide intervals', () => {
  const {cal, project} = camera(8, 0, h);
  const near = F.measure(cal, 'point', [project([0, h, 3])]), far = F.measure(cal, 'point', [project([0, h, 25])]);
  assert.ok(far.uncertainty / far.values.horizontalM > 3 * near.uncertainty / near.values.horizontalM);
});
console.log(`${checks} floor checks passed.`);
