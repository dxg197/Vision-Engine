'use strict';
// 3D scan viewer maths: point-to-point distance, its level and vertical parts, the
// bound from the two points' sigmas, and reading a saved reconstruction report.
const assert = require('node:assert/strict');
const V = require('../web/scan-viewer.js');
let checks = 0;
function test(name, fn) { fn(); checks++; process.stdout.write(`PASS ${name}\n`); }
const close = (a, b, what) => assert.ok(Math.abs(a - b) < 1e-12, `${what}: ${a} vs ${b}`);

test('distance splits into level and vertical parts using up', () => {
  const c = V.parseCloud({ up: [0, 1, 0], points: [[0, 0, 0, 1, 2, 3, 0.003], [3, 4, 0, 1, 2, 3, 0.004]] });
  const m = V.measure(c, 0, 1);
  close(m.lengthM, 5, 'length'); close(m.verticalM, 4, 'vertical'); close(m.levelM, 3, 'level'); close(m.boundM, 0.005, 'bound');
});
test('a tilted up vector is normalised', () => {
  const c = V.parseCloud({ up: [0, 2, 0], points: [[0, 0, 0], [0, 0, 2]] });
  const m = V.measure(c, 0, 1);
  close(m.verticalM, 0, 'vertical'); close(m.levelM, 2, 'level'); assert.equal(m.boundM, null);
});
test('unusable clouds are refused', () => {
  assert.throws(() => V.parseCloud(null), /no 3D points/);
  assert.throws(() => V.parseCloud({ points: [[0, 0, 0]] }), /too few/);
  assert.throws(() => V.parseCloud({ points: [[0, 0, NaN], [1, 1]] }), /too few/);
});
test('a saved reconstruction report becomes a cloud', () => {
  const report = { schema_version: 'diamond-spatial/1', points: [
    { point_world_m: [0, 0, 0], color_rgb: [10, 20, 30], support: { range_m: 1.5, relative_precision: 0.02 } },
    { point_world_m: [0.1, 0.2, 0.3], color_rgb: [1, 2, 3], support: { range_m: 2 } },
    { point_world_m: [1, NaN, 0] }] };
  const cloud = V.cloudFromReport(report);
  assert.equal(cloud.points.length, 2);
  assert.deepEqual(cloud.points[0], [0, 0, 0, 10, 20, 30, 0.03]);
  close(cloud.points[1][6], 0.04, 'default precision');
  assert.throws(() => V.cloudFromReport({ schema_version: 'other', points: [] }), /not a Photo Measure scan/);
});
test('clouds are capped', () => {
  const pts = Array.from({ length: V.MAX_POINTS + 5 }, (_, i) => [i, 0, 0]);
  assert.equal(V.parseCloud({ points: pts }).n, V.MAX_POINTS);
});
console.log(`${checks} scan-viewer checks passed.`);
