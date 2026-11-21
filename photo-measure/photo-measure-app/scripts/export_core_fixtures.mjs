#!/usr/bin/env node
// Export numerical parity fixtures for the Rust port of web/core (planar.js,
// measurement.js) in ../core/src/quick. Each case records the JS arguments and
// either the JS result or the thrown message. Values JSON cannot carry are
// tagged: {"$js":"undefined"|"NaN"|"Infinity"|"-Infinity"|"-0"}, and
// non-integer numbers are written as {"$f":"<shortest decimal>"} so they
// round-trip bit for bit.
//
//   node scripts/export_core_fixtures.mjs [outputDir]
//
// Deterministic: a fixed-seed PRNG drives the randomized cases.
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

const require = createRequire(import.meta.url);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const M = require(path.join(root, 'web/core/measurement.js'));
const P = require(path.join(root, 'web/core/planar.js'));
const outDir = path.resolve(process.argv[2] || path.join(root, '../core/tests/fixtures/quick'));

// ------------------------------------------------------------------ helpers
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(0x5eed2026);
const uni = (a, b) => a + (b - a) * rand();
const int = (a, b) => Math.floor(uni(a, b + 1));
const pick = list => list[Math.floor(rand() * list.length)];
const logUni = (a, b) => Math.exp(uni(Math.log(a), Math.log(b)));
const clone = v => (v === undefined ? undefined : structuredClone(v));

function enc(v) {
  if (v === undefined) return {$js: 'undefined'};
  if (typeof v === 'number') {
    if (Number.isNaN(v)) return {$js: 'NaN'};
    if (v === Infinity) return {$js: 'Infinity'};
    if (v === -Infinity) return {$js: '-Infinity'};
    if (Object.is(v, -0)) return {$js: '-0'};
    // Non-integers travel as shortest round-trip decimal strings so the Rust
    // side can parse them with correctly rounded str::parse (serde_json's
    // default float parser is not always correctly rounded).
    return Number.isSafeInteger(v) ? v : {$f: String(v)};
  }
  if (Array.isArray(v)) return v.map(enc);
  if (v && typeof v === 'object') {
    const out = {};
    for (const [k, x] of Object.entries(v)) out[k] = enc(x);
    return out;
  }
  return v;
}

const suites = {};
function record(fnName, fn, name, args) {
  const list = suites[fnName] || (suites[fnName] = []);
  const entry = {name, args: args.map(enc)};
  try {
    const result = fn(...args.map(clone));
    entry.ok = true;
    entry.result = enc(result);
  } catch (error) {
    entry.ok = false;
    entry.errorType = error.constructor.name;
    entry.error = error.message;
  }
  list.push(entry);
}
const run = {
  calibrateRectangle: (name, ...a) => record('calibrateRectangle', P.calibrateRectangle, name, a),
  mapPoint: (name, ...a) => record('mapPoint', P.mapPoint, name, a),
  measure: (name, ...a) => record('measure', P.measure, name, a),
  measureArea: (name, ...a) => record('measureArea', P.measureArea, name, a),
  polygonArea: (name, ...a) => record('polygonArea', P.polygonArea, name, a),
  knownTargetRange: (name, ...a) => record('knownTargetRange', M.knownTargetRange, name, a),
  calibrateFocalFromFrontoparallel: (name, ...a) => record('calibrateFocalFromFrontoparallel', M.calibrateFocalFromFrontoparallel, name, a),
  groundRange: (name, ...a) => record('groundRange', M.groundRange, name, a),
  distance3D: (name, ...a) => record('distance3D', M.distance3D, name, a),
  boxFromEdges: (name, ...a) => record('boxFromEdges', M.boxFromEdges, name, a),
  roomFromPoints: (name, ...a) => record('roomFromPoints', M.roomFromPoints, name, a),
  validateCapture: (name, ...a) => record('validateCapture', M.validateCapture, name, a)
};

const BAD_NUMBERS = [NaN, Infinity, -Infinity, '5', null, undefined, true, {}, []];
const BAD_OBJECTS = [null, undefined, 5, 'point', [], [1, 2]];
const readJson = rel => JSON.parse(fs.readFileSync(path.join(root, rel), 'utf8'));

// ------------------------------------------------------------- planar.js
const planarRequest = readJson('examples/vision-planar-request.json').parameters;
const homography = (h, x, y) => {
  const w = h[6] * x + h[7] * y + 1;
  return {x: (h[0] * x + h[1] * y + h[2]) / w, y: (h[3] * x + h[4] * y + h[5]) / w};
};
function randomHomography(scale) {
  // Plane (reference units, ~unit square) to image pixels.
  const s = scale * uni(0.5, 2), angle = uni(-Math.PI, Math.PI), shear = uni(-0.3, 0.3);
  const persp = rand() < 0.2 ? 0 : uni(0, 0.9);
  const c = Math.cos(angle), sn = Math.sin(angle);
  return [s * c, s * (-sn + shear), uni(0, 4000), s * sn, s * (c + shear * 0.5), uni(0, 3000),
    persp * uni(-1, 1), persp * uni(-1, 1)];
}
const validCalibrations = [];
function calibrateCase(name, corners, w, h) {
  run.calibrateRectangle(name, corners, w, h);
  try { validCalibrations.push({name, cal: P.calibrateRectangle(clone(corners), w, h)}); } catch {}
}

calibrateCase('example vision-planar-request', planarRequest.referenceCorners, planarRequest.referenceWidthM, planarRequest.referenceHeightM);
{
  const image = (x, y) => ({x: (700 * x + 90 * y + 300) / (1 + .2 * x + .1 * y), y: (-80 * x + 500 * y + 250) / (1 + .2 * x + .1 * y)});
  calibrateCase('core.test oblique', [image(0, 0), image(.2, 0), image(.2, .15), image(0, .15)], .2, .15);
}
for (let i = 0; i < 400; i++) {
  const w = logUni(0.01, 20), hgt = logUni(0.01, 20);
  const H = randomHomography(pick([20, 200, 1000, 3000]));
  let corners = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([x, y]) => homography(H, x, y));
  const kind = rand();
  let label = 'random';
  if (kind < 0.08) { corners = [corners[0], corners[2], corners[1], corners[3]]; label = 'crossed'; }
  else if (kind < 0.14) { corners = corners.slice().reverse(); label = 'reversed winding'; }
  else if (kind < 0.18) { corners[2] = {x: (corners[1].x + corners[3].x) / 2 + uni(-1, 1), y: (corners[1].y + corners[3].y) / 2 + uni(-1, 1)}; label = 'near-collinear'; }
  else if (kind < 0.22) { const f = uni(0.001, 0.05); corners = corners.map(p => ({x: corners[0].x + (p.x - corners[0].x) * f, y: corners[0].y + (p.y - corners[0].y) * f})); label = 'tiny'; }
  else if (kind < 0.25) { const off = pick([1e6, 1e9, 1e12, -1e15]); corners = corners.map(p => ({x: p.x + off, y: p.y - off})); label = 'offset'; }
  else if (kind < 0.27) { const f = pick([1e100, 1e150, 1e160, 1e200, 1e300]); corners = corners.map(p => ({x: p.x * f, y: p.y * f})); label = 'huge'; }
  else if (kind < 0.30) { corners = corners.map(p => ({x: Math.round(p.x), y: Math.round(p.y)})); label = 'integer pixels'; }
  else if (kind < 0.33) { corners[int(0, 3)] = {x: uni(0, 4000), y: uni(0, 3000)}; label = 'random corner'; }
  calibrateCase(`${label} ${i}`, corners, w, hgt);
}
{
  const good = planarRequest.referenceCorners;
  for (const bad of [...BAD_NUMBERS, 0, -1]) run.calibrateRectangle(`bad width ${String(bad)}`, good, bad, 0.05);
  for (const bad of [...BAD_NUMBERS, 0, -1]) run.calibrateRectangle(`bad height ${String(bad)}`, good, 0.1, bad);
  for (const bad of [null, undefined, 'corners', {}, good.slice(0, 3), [...good, good[0]], []]) run.calibrateRectangle(`bad corners ${JSON.stringify(bad)}`, bad, 0.1, 0.05);
  for (let k = 0; k < 4; k++) for (const bad of [...BAD_OBJECTS, {x: 1}, {x: NaN, y: 1}, {x: '100', y: 100}, {x: 1, y: Infinity}]) {
    const c = clone(good); c[k] = bad; run.calibrateRectangle(`bad corner ${k} ${String(JSON.stringify(bad))}`, c, 0.1, 0.05);
  }
  // Edge-length threshold around 8 px and area threshold around 100 px^2.
  for (const s of [7.9, 8, 8.1, 9.9, 10, 10.1, 12]) run.calibrateRectangle(`square side ${s}`, [{x: 50, y: 50}, {x: 50 + s, y: 50}, {x: 50 + s, y: 50 + s}, {x: 50, y: 50 + s}], 1, 1);
  run.calibrateRectangle('8x12.4 rectangle (area 99.2)', [{x: 0, y: 0}, {x: 8, y: 0}, {x: 8, y: 12.4}, {x: 0, y: 12.4}], 1, 1);
}

// mapPoint / measure over valid calibrations.
for (const {name, cal} of validCalibrations.slice(0, 160)) {
  const [c0, c1, , c3] = cal.corners;
  const at = (u, v) => ({x: c0.x + (c1.x - c0.x) * u + (c3.x - c0.x) * v, y: c0.y + (c1.y - c0.y) * u + (c3.y - c0.y) * v});
  for (let k = 0; k < 3; k++) {
    const range = pick([1, 1.5, 4, 20, 200]);
    const p = at(uni(-range, range), uni(-range, range));
    run.mapPoint(`${name} point ${k}`, cal, p);
    run.measure(`${name} segment ${k}`, cal, at(uni(0, 1), uni(0, 1)), p);
  }
  run.mapPoint(`${name} corner 2`, cal, cal.corners[2]);
  run.measure(`${name} inside`, cal, at(uni(0.05, 0.95), uni(0.05, 0.95)), at(uni(0.05, 0.95), uni(0.05, 0.95)));
  run.measure(`${name} edges`, cal, cal.corners[0], cal.corners[2]);
}
{
  const cal = P.calibrateRectangle(planarRequest.referenceCorners, planarRequest.referenceWidthM, planarRequest.referenceHeightM);
  run.measure('example 50 mm', cal, planarRequest.a, planarRequest.b);
  run.mapPoint('core.test short matrix', {matrix: [1, 2, 3]}, {x: 10, y: 10});
  for (const bad of [null, undefined, 5, 'cal', [], {}, {matrix: null}, {matrix: [1, 2, 3, 4, 5, 6, 7, 8]}, {matrix: [...cal.matrix, 1]},
    {matrix: cal.matrix.map((v, i) => (i === 4 ? '1' : v))}, {matrix: cal.matrix.map((v, i) => (i === 8 ? null : v))}]) {
    run.mapPoint(`bad calibration ${String(JSON.stringify(bad))}`, bad, {x: 200, y: 200});
    run.measure(`bad calibration ${String(JSON.stringify(bad))}`, bad, {x: 200, y: 200}, {x: 300, y: 200});
  }
  for (const bad of [...BAD_OBJECTS, {x: 1}, {x: NaN, y: 1}, {x: Infinity, y: 0}, {x: '1', y: 2}]) {
    run.mapPoint(`bad point ${String(JSON.stringify(bad))}`, cal, bad);
    run.measure(`bad first ${String(JSON.stringify(bad))}`, cal, bad, {x: 1, y: 2});
    run.measure(`bad second ${String(JSON.stringify(bad))}`, cal, {x: 1, y: 2}, bad);
  }
  for (const corners of [undefined, null, [], cal.corners.slice(0, 3), [...cal.corners, cal.corners[0]], 'abcd',
    [cal.corners[0], cal.corners[1], cal.corners[2], {x: 'a', y: 1}], [cal.corners[0], {}, cal.corners[2], cal.corners[3]],
    [cal.corners[0], 7, cal.corners[2], cal.corners[3]], [cal.corners[0], cal.corners[1], null, cal.corners[3]]]) {
    run.measure(`tampered corners ${String(JSON.stringify(corners))}`, {...cal, corners}, {x: 200, y: 200}, {x: 700, y: 200});
  }
  // Horizon: a strongly perspective calibration and points marching away.
  const H = [300, 20, 500, -10, 280, 400, 0.8, 0.6];
  const pc = P.calibrateRectangle([[0, 0], [1, 0], [1, 1], [0, 1]].map(([x, y]) => homography(H, x, y)), 1, 1);
  for (let t = -6; t <= 6; t += 0.25) {
    const p = homography(H, t, t * 0.7);
    run.mapPoint(`horizon march ${t}`, pc, p);
    run.measure(`horizon march ${t}`, pc, pc.corners[0], p);
  }
  for (let k = 0; k < 60; k++) {
    const p = {x: uni(-5000, 5000), y: uni(-5000, 5000)};
    run.mapPoint(`perspective random ${k}`, pc, p);
    run.measure(`perspective random ${k}`, pc, {x: uni(-5000, 5000), y: uni(-5000, 5000)}, p);
  }
}

// polygonArea
run.polygonArea('example outline', planarRequest.referenceCorners);
for (let i = 0; i < 300; i++) {
  const n = int(0, 24);
  const scale = pick([1, 100, 1e4, 1e9, 1e160, 1e200]);
  const off = pick([0, 0, 1e6, -1e12]);
  const pts = Array.from({length: n}, () => ({x: off + scale * uni(-1, 1), y: off + scale * uni(-1, 1)}));
  run.polygonArea(`random ${n} points ${i}`, pts);
}
for (const bad of [null, undefined, 'abc', {}, 5]) run.polygonArea(`not an array ${String(bad)}`, bad);
for (const bad of BAD_OBJECTS.concat([{x: 1}, {x: NaN, y: 0}, {x: 1, y: '2'}])) {
  run.polygonArea(`bad element ${String(JSON.stringify(bad))}`, [{x: 0, y: 0}, bad, {x: 1, y: 1}]);
}
run.polygonArea('overflow', [{x: -1.7e308, y: -1.7e308}, {x: 1.7e308, y: -1.7e308}, {x: 1.7e308, y: 1.7e308}]);

// --------------------------------------------------------- measurement.js
// knownTargetRange
const K = {fx: 1000, fy: 800, cx: 640, cy: 480, width: 1280, height: 960};
const project = ({x, y, z}, k = K) => ({x: k.fx * x / z + k.cx, y: k.fy * y / z + k.cy});
const target = {a: project({x: .4, y: -.2, z: 5}), b: project({x: 1.4, y: .3, z: 5}), knownLengthM: Math.hypot(1, .5), intrinsics: K, imageWidth: 1280, imageHeight: 960};
run.knownTargetRange('example core-known-target', readJson('examples/core-known-target.json'));
run.knownTargetRange('core.test off-axis', target);
run.knownTargetRange('core.test flipped', {...target, a: target.b, b: target.a});
run.knownTargetRange('core.test resized', {...target, a: {x: target.a.x / 2, y: target.a.y / 2}, b: {x: target.b.x / 2, y: target.b.y / 2}, intrinsics: {fx: 500, fy: 400, cx: 320, cy: 240, width: 640, height: 480}, imageWidth: 640, imageHeight: 480});
run.knownTargetRange('core.test stale dims', {...target, imageWidth: 960, imageHeight: 1280});
run.knownTargetRange('core.test fx 0', {...target, intrinsics: {...K, fx: 0}});
run.knownTargetRange('core.test cy inf', {...target, intrinsics: {...K, cy: Infinity}});
run.knownTargetRange('core.test a outside', {...target, a: {x: -1, y: 50}});
run.knownTargetRange('core.test b outside', {...target, b: {x: 1281, y: 50}});
run.knownTargetRange('core.test string x', {...target, a: {x: '50', y: 50}});
run.knownTargetRange('core.test zero span', {...target, b: target.a});
run.knownTargetRange('core.test negative length', {...target, knownLengthM: -1});
run.knownTargetRange('core.test null intrinsics', {...target, intrinsics: null});
run.knownTargetRange('integration example', {a: {x: 450, y: 400}, b: {x: 550, y: 400}, knownLengthM: 0.2, intrinsics: {fx: 1000, fy: 1000, cx: 500, cy: 400, width: 1000, height: 800}, imageWidth: 1000, imageHeight: 800});
for (const bad of BAD_OBJECTS) run.knownTargetRange(`options ${String(JSON.stringify(bad))}`, bad);
for (let i = 0; i < 400; i++) {
  const width = int(64, 8000), height = int(64, 8000);
  const fx = logUni(50, 20000), fy = fx * uni(0.8, 1.25);
  const k = {fx, fy, cx: width / 2 + uni(-0.1, 0.1) * width, cy: height / 2 + uni(-0.1, 0.1) * height, width, height};
  // Back-project two image points at one optical-axis depth (frontoparallel).
  const z = logUni(0.05, 500);
  const a = {x: uni(0, width), y: uni(0, height)};
  const b = rand() < 0.1 ? {x: Math.min(width, a.x + uni(0, 10)), y: a.y} : {x: uni(0, width), y: uni(0, height)};
  const len = Math.hypot((b.x - a.x) / fx, (b.y - a.y) / fy) * z;
  const ang = Math.atan2(b.y - a.y, b.x - a.x);
  const options = {a, b, knownLengthM: len, intrinsics: k, imageWidth: width, imageHeight: height};
  run.knownTargetRange(`random ${i}`, options);
  // Mutate one field in a fraction of cases.
  if (i % 2 === 0) {
    const m = structuredClone(options);
    const field = pick(['knownLengthM', 'imageWidth', 'imageHeight', 'fx', 'fy', 'cx', 'cy', 'width', 'height', 'a', 'b', 'ax', 'by', 'aOutside', 'span']);
    const bad = pick(BAD_NUMBERS.concat([0, -1, 1.5, 1e-320, 1e308]));
    if (['fx', 'fy', 'cx', 'cy', 'width', 'height'].includes(field)) m.intrinsics[field] = bad;
    else if (field === 'a' || field === 'b') m[field] = pick(BAD_OBJECTS);
    else if (field === 'ax') m.a.x = bad;
    else if (field === 'by') m.b.y = bad;
    else if (field === 'aOutside') m.a = {x: pick([-0.001, width + 0.001, 0, width]), y: pick([-1e-9, height + 1, 0, height])};
    else if (field === 'span') { const d = pick([7.999999, 8, 8.000001, 0]); m.b = {x: m.a.x + d * Math.cos(ang), y: m.a.y + d * Math.sin(ang)}; }
    else m[field] = bad;
    run.knownTargetRange(`mutated ${field} ${i}`, m);
  }
}
run.knownTargetRange('edge points', {a: {x: 0, y: 0}, b: {x: 1280, y: 960}, knownLengthM: 1, intrinsics: K, imageWidth: 1280, imageHeight: 960});
run.knownTargetRange('span exactly 8', {a: {x: 0, y: 0}, b: {x: 8, y: 0}, knownLengthM: 1, intrinsics: K, imageWidth: 1280, imageHeight: 960});
run.knownTargetRange('tiny fx overflow', {a: {x: 0, y: 0}, b: {x: 100, y: 0}, knownLengthM: 1, intrinsics: {...K, fx: 1e-320}, imageWidth: 1280, imageHeight: 960});
run.knownTargetRange('huge length', {a: {x: 0, y: 0}, b: {x: 100, y: 0}, knownLengthM: 1e308, intrinsics: {...K, fx: 1e10}, imageWidth: 1280, imageHeight: 960});
run.knownTargetRange('huge cx', {a: {x: 0, y: 0}, b: {x: 100, y: 0}, knownLengthM: 1e300, intrinsics: {...K, cx: -1e300}, imageWidth: 1280, imageHeight: 960});
run.knownTargetRange('integer-valued huge image', {a: {x: 0, y: 0}, b: {x: 100, y: 0}, knownLengthM: 1, intrinsics: {...K, width: 1e20, height: 1e20}, imageWidth: 1e20, imageHeight: 1e20});

// calibrateFocalFromFrontoparallel
run.calibrateFocalFromFrontoparallel('README example', {knownLengthM: .5, depthM: 2, a: {x: 400, y: 400}, b: {x: 650, y: 400}, imageWidth: 1280, imageHeight: 960});
run.calibrateFocalFromFrontoparallel('core.test rotated', {knownLengthM: .5, depthM: 2, a: {x: 400, y: 300}, b: {x: 550, y: 500}, imageWidth: 1280, imageHeight: 960});
run.calibrateFocalFromFrontoparallel('core.test depth 0', {knownLengthM: 1, depthM: 0, a: {x: 0, y: 0}, b: {x: 20, y: 20}, imageWidth: 100, imageHeight: 100});
run.calibrateFocalFromFrontoparallel('core.test width 100.5', {knownLengthM: 1, depthM: 1, a: {x: 0, y: 0}, b: {x: 20, y: 20}, imageWidth: 100.5, imageHeight: 100});
for (const bad of BAD_OBJECTS) run.calibrateFocalFromFrontoparallel(`options ${String(JSON.stringify(bad))}`, bad);
for (let i = 0; i < 300; i++) {
  const width = int(16, 8000), height = int(16, 8000);
  const options = {knownLengthM: logUni(1e-3, 100), depthM: logUni(1e-2, 1e3), a: {x: uni(0, width), y: uni(0, height)}, b: {x: uni(0, width), y: uni(0, height)}, imageWidth: width, imageHeight: height};
  run.calibrateFocalFromFrontoparallel(`random ${i}`, options);
  if (i % 2 === 0) {
    const m = structuredClone(options);
    const field = pick(['knownLengthM', 'depthM', 'imageWidth', 'imageHeight', 'a', 'b', 'ax', 'by', 'span']);
    if (field === 'a' || field === 'b') m[field] = pick(BAD_OBJECTS);
    else if (field === 'ax') m.a.x = pick(BAD_NUMBERS.concat([-1, width + 1]));
    else if (field === 'by') m.b.y = pick(BAD_NUMBERS.concat([-1, height + 1]));
    else if (field === 'span') m.b = {x: Math.min(width, m.a.x + pick([7.99, 8, 0])), y: m.a.y};
    else m[field] = pick(BAD_NUMBERS.concat([0, -2, 2.5, 1e308, 1e-320]));
    run.calibrateFocalFromFrontoparallel(`mutated ${field} ${i}`, m);
  }
}
run.calibrateFocalFromFrontoparallel('overflow', {knownLengthM: 1e-300, depthM: 1e300, a: {x: 0, y: 0}, b: {x: 100, y: 0}, imageWidth: 1000, imageHeight: 1000});

// groundRange
for (const o of [
  {cameraHeightM: 1.5, depressionDeg: 15, heightUncertaintyM: 0.05, angleUncertaintyDeg: 1},
  {cameraHeightM: 1.5, depressionDeg: 30}, {cameraHeightM: 1.5, depressionDeg: 90},
  {cameraHeightM: 1.5, depressionDeg: 15, heightUncertaintyM: .1, angleUncertaintyDeg: 2},
  {cameraHeightM: 1.5, depressionDeg: .8}, {cameraHeightM: 1.5, depressionDeg: 2, angleUncertaintyDeg: 3},
  {cameraHeightM: 1.5, depressionDeg: 1.5, angleUncertaintyDeg: 1}, {cameraHeightM: 1.5, depressionDeg: 89, angleUncertaintyDeg: 2},
  {cameraHeightM: 1.5, depressionDeg: 30, heightUncertaintyM: 1.5}, {cameraHeightM: 1.5, depressionDeg: 30, angleUncertaintyDeg: -1},
  {cameraHeightM: 1.5, depressionDeg: NaN}, {cameraHeightM: 2, depressionDeg: 45},
  {cameraHeightM: 1.5, depressionDeg: 45, heightUncertaintyM: 0.05, angleUncertaintyDeg: 2},
  {cameraHeightM: 1.5, depressionDeg: 1}, {cameraHeightM: 1.5, depressionDeg: 89, angleUncertaintyDeg: 1},
  {cameraHeightM: 1.5, depressionDeg: 2, angleUncertaintyDeg: 1}, {cameraHeightM: 1.5, depressionDeg: 1, angleUncertaintyDeg: 0},
  {cameraHeightM: 1e308, depressionDeg: 1}, {cameraHeightM: 1e-320, depressionDeg: 45},
  {cameraHeightM: 1.5, depressionDeg: 30, heightUncertaintyM: null}, {cameraHeightM: 1.5, depressionDeg: 30, angleUncertaintyDeg: undefined},
  {cameraHeightM: '1.5', depressionDeg: 30}, {depressionDeg: 30}, {cameraHeightM: 1.5}
]) run.groundRange(`fixed ${JSON.stringify(o)}`, o);
for (const bad of BAD_OBJECTS) run.groundRange(`options ${String(JSON.stringify(bad))}`, bad);
for (let i = 0; i < 400; i++) {
  const o = {cameraHeightM: logUni(0.01, 1000), depressionDeg: uni(-5, 95)};
  if (rand() < 0.7) o.heightUncertaintyM = rand() < 0.1 ? -uni(0, 1) : uni(0, o.cameraHeightM * 1.2);
  if (rand() < 0.7) o.angleUncertaintyDeg = rand() < 0.1 ? -uni(0, 1) : uni(0, 20);
  if (rand() < 0.05) o[pick(['cameraHeightM', 'depressionDeg', 'heightUncertaintyM', 'angleUncertaintyDeg'])] = pick(BAD_NUMBERS);
  run.groundRange(`random ${i}`, o);
}

// distance3D
run.distance3D('core.test 3-4-12', {x: 0, y: 0, z: 0}, {x: 3, y: 4, z: 12});
run.distance3D('core.test translated', {x: 100, y: -100, z: 7}, {x: 103, y: -96, z: 19});
run.distance3D('core.test zero', {x: 0, y: 0, z: 0}, {x: 0, y: 0, z: 0});
run.distance3D('core.test infinite', {x: 0, y: 0, z: 0}, {x: 0, y: 0, z: Infinity});
for (let i = 0; i < 300; i++) {
  const s = pick([1e-6, 1, 10, 1e3, 1e150, 1e200, 1e307]);
  const p = () => ({x: s * uni(-1, 1), y: s * uni(-1, 1), z: s * uni(-1, 1)});
  run.distance3D(`random scale ${s} ${i}`, p(), p());
}
run.distance3D('overflow', {x: -1.7e308, y: 0, z: 0}, {x: 1.7e308, y: 0, z: 0});
for (const bad of BAD_OBJECTS) { run.distance3D(`bad first ${String(JSON.stringify(bad))}`, bad, {x: 0, y: 0, z: 0}); run.distance3D(`bad second ${String(JSON.stringify(bad))}`, {x: 0, y: 0, z: 0}, bad); }
for (const field of ['x', 'y', 'z']) for (const bad of BAD_NUMBERS) {
  run.distance3D(`bad ${field} ${String(JSON.stringify(bad))}`, {x: 0, y: 0, z: 0, [field]: bad}, {x: 1, y: 1, z: 1});
}

// boxFromEdges (argument order: origin, width, HEIGHT, DEPTH)
{
  const cap = readJson('examples/core-box-capture.json');
  const p = M.validateCapture(cap).points;
  run.boxFromEdges('example core-box-capture (capture order reordered)', p[0], p[1], p[3], p[2]);
  run.boxFromEdges('core.test axis box', {x: 1, y: 2, z: 3}, {x: 4, y: 2, z: 3}, {x: 1, y: 6, z: 3}, {x: 1, y: 2, z: 8});
  const q = Math.SQRT1_2, o = {x: 2, y: 3, z: 4};
  run.boxFromEdges('core.test rotated', o, {x: 2 + 3 * q, y: 3, z: 4 + 3 * q}, {x: 2, y: 7, z: 4}, {x: 2 - 5 * q, y: 3, z: 4 + 5 * q});
  run.boxFromEdges('core.test skew', o, {x: 5, y: 3, z: 4}, {x: 3, y: 7, z: 4}, {x: 2, y: 3, z: 9});
  run.boxFromEdges('core.test collapsed', o, o, {x: 2, y: 7, z: 4}, {x: 2, y: 3, z: 9});
  run.boxFromEdges('core.test tolerance 30', o, {x: 5, y: 3, z: 4}, {x: 2, y: 7, z: 4}, {x: 2, y: 3, z: 9}, {orthogonalityToleranceDeg: 30});
  run.boxFromEdges('integration box', {x: 0, y: 0, z: 0}, {x: 2, y: 0, z: 0}, {x: 0, y: 3, z: 0}, {x: 0, y: 0, z: 4});
}
function randomRotation() {
  // Random unit quaternion -> rotation matrix columns.
  let [a, b, c, d] = [uni(-1, 1), uni(-1, 1), uni(-1, 1), uni(-1, 1)];
  const n = Math.hypot(a, b, c, d); a /= n; b /= n; c /= n; d /= n;
  return [
    {x: a * a + b * b - c * c - d * d, y: 2 * (b * c + a * d), z: 2 * (b * d - a * c)},
    {x: 2 * (b * c - a * d), y: a * a - b * b + c * c - d * d, z: 2 * (c * d + a * b)},
    {x: 2 * (b * d + a * c), y: 2 * (c * d - a * b), z: a * a - b * b - c * c + d * d}
  ];
}
for (let i = 0; i < 400; i++) {
  const R = randomRotation();
  const noise = pick([0, 0, 1e-6, 0.5, 2, 4, 6, 15, 25]);
  const scale = pick([0.01, 1, 10, 1e5]);
  const offset = pick([0, 1, 1e6, 1e12]);
  const o = {x: offset * uni(-1, 1), y: offset * uni(-1, 1), z: offset * uni(-1, 1)};
  const ends = R.map(axis => {
    const L = scale * logUni(0.05, 20);
    const jitter = {x: axis.x + Math.tan(noise * Math.PI / 180) * uni(-1, 1), y: axis.y + Math.tan(noise * Math.PI / 180) * uni(-1, 1), z: axis.z + Math.tan(noise * Math.PI / 180) * uni(-1, 1)};
    const n = Math.hypot(jitter.x, jitter.y, jitter.z);
    return {x: o.x + L * jitter.x / n, y: o.y + L * jitter.y / n, z: o.z + L * jitter.z / n};
  });
  const tolChoice = rand();
  const args = [`random noise ${noise} ${i}`, o, ...ends];
  if (tolChoice < 0.3) run.boxFromEdges(...args);
  else if (tolChoice < 0.4) run.boxFromEdges(...args, undefined);
  else if (tolChoice < 0.5) run.boxFromEdges(...args, {});
  else run.boxFromEdges(...args, {orthogonalityToleranceDeg: pick([0, 1e-7, 2.5e-7, 0.1, 1, 2.5, 3, 5, 7.25, 10, 19.999, 20, 20.000001, -0.1, -0, 1/3])});
}
{
  const o = {x: 0, y: 0, z: 0}, X = {x: 1, y: 0, z: 0}, Y = {x: 0, y: 1, z: 0}, Z = {x: 0, y: 0, z: 1};
  for (const bad of [null, 'opts', 5, [], [1]]) run.boxFromEdges(`options ${JSON.stringify(bad)}`, o, X, Y, Z, bad);
  run.boxFromEdges('options null with bad origin', null, X, Y, Z, null);
  for (const bad of BAD_NUMBERS) run.boxFromEdges(`tolerance ${String(JSON.stringify(bad))}`, o, X, Y, Z, {orthogonalityToleranceDeg: bad});
  for (const k of [0, 1, 2, 3]) for (const bad of BAD_OBJECTS.concat([{x: 1, y: 2}, {x: 0, y: NaN, z: 0}])) {
    const args = [o, X, Y, Z]; args[k] = bad; run.boxFromEdges(`bad point ${k} ${String(JSON.stringify(bad))}`, ...args);
  }
  run.boxFromEdges('edge 1e-9', o, {x: 1e-9, y: 0, z: 0}, Y, Z);
  run.boxFromEdges('edge 1.1e-9', o, {x: 1.1e-9, y: 0, z: 0}, Y, Z);
  run.boxFromEdges('overflow length', {x: -1.7e308, y: 0, z: 0}, {x: 1.7e308, y: 0, z: 0}, Y, Z);
  run.boxFromEdges('overflow volume', o, {x: 1e200, y: 0, z: 0}, {x: 0, y: 1e200, z: 0}, Z);
  run.boxFromEdges('exact 90 tolerance 0', o, X, Y, Z, {orthogonalityToleranceDeg: 0});
}

// roomFromPoints
const floor = coordinates => coordinates.map(([x, z]) => ({x, y: 0, z}));
const rectangle = floor([[0, 0], [4, 0], [4, 3], [0, 3]]);
{
  run.roomFromPoints('example core-room-capture', readJson('examples/core-room-capture.json').points);
  run.roomFromPoints('core.test rectangle h2.5', rectangle, {heightM: 2.5});
  run.roomFromPoints('core.test rectangle', rectangle);
  const concave = floor([[0, 0], [4, 0], [4, 2], [2, 2], [2, 4], [0, 4]]);
  run.roomFromPoints('core.test concave', concave);
  run.roomFromPoints('core.test shifted reversed', concave.slice().reverse().map(p => ({x: p.x + 1e9, y: 123, z: p.z - 1e9})));
  run.roomFromPoints('core.test nonlevel', rectangle.map((p, i) => ({...p, y: i === 0 ? .05 : 0})));
  run.roomFromPoints('core.test repeated first', [...rectangle, rectangle[0]]);
  run.roomFromPoints('core.test crossing', floor([[0, 0], [4, 3], [4, 0], [0, 3]]));
  run.roomFromPoints('core.test touching', floor([[0, 0], [4, 0], [4, 4], [2, 0], [0, 4]]));
  run.roomFromPoints('core.test doubles back', floor([[0, 0], [3, 0], [1, 0], [1, 2], [0, 2]]));
  run.roomFromPoints('core.test collinear', floor([[0, 0], [1, 0], [2, 0]]));
  run.roomFromPoints('core.test height 0', rectangle, {heightM: 0});
  run.roomFromPoints('core.test y noise', rectangle.map((p, i) => ({...p, y: i % 2 ? .01 : 0})));
  run.roomFromPoints('core.test level -1', rectangle, {levelToleranceM: -1});
  run.roomFromPoints('app example', floor([[0, 0], [5, 0], [5, 3], [3, 3], [3, 4], [0, 4]]));
  for (const bad of [null, 'opts', 5, [], [1]]) run.roomFromPoints(`options ${JSON.stringify(bad)}`, rectangle, bad);
  run.roomFromPoints('options undefined', rectangle, undefined);
  run.roomFromPoints('options null with bad points', 'pts', null);
  for (const h of [null, undefined, 2.5, 0, -1, '2.5', NaN, Infinity, 1e308]) run.roomFromPoints(`heightM ${String(h)}`, rectangle, {heightM: h});
  for (const t of [null, undefined, 0, 0.05, -0, '0.1', NaN]) run.roomFromPoints(`levelToleranceM ${String(t)}`, rectangle.map((p, i) => ({...p, y: i * 0.01})), {levelToleranceM: t});
  for (const bad of [null, undefined, 'abc', {}, rectangle.slice(0, 2), [], new Array(1001).fill(0).map((_, i) => ({x: Math.cos(i), y: 0, z: Math.sin(i)}))]) run.roomFromPoints(`points ${Array.isArray(bad) ? 'length ' + bad.length : String(bad)}`, bad);
  for (let k = 0; k < 4; k++) for (const bad of BAD_OBJECTS.concat([{x: 1, z: 2}, {x: 0, y: 0, z: '1'}])) {
    const pts = clone(rectangle); pts[k] = bad; run.roomFromPoints(`bad point ${k} ${String(JSON.stringify(bad))}`, pts);
  }
  run.roomFromPoints('1000-gon', new Array(1000).fill(0).map((_, i) => ({x: 5 * Math.cos(2 * Math.PI * i / 1000), y: 0, z: 5 * Math.sin(2 * Math.PI * i / 1000)})));
  run.roomFromPoints('all same point', floor([[1, 1], [1, 1], [1, 1]]));
  run.roomFromPoints('huge span', floor([[0, 0], [1e200, 0], [1e200, 1e200], [0, 1e200]]));
  run.roomFromPoints('overflow span', floor([[-1.7e308, 0], [1.7e308, 0], [0, 1e300]]));
  run.roomFromPoints('vertex on edge', floor([[0, 0], [4, 0], [4, 4], [0, 4], [2, 0]]));
}
for (let i = 0; i < 400; i++) {
  const n = int(3, 14);
  const angles = Array.from({length: n}, () => uni(0, 2 * Math.PI)).sort((a, b) => a - b);
  const scale = pick([0.5, 5, 50, 1e-3]);
  const level = pick([0, 0, 0.005, 0.019, 0.03]);
  const offset = pick([0, 0, 1e3, 1e9]);
  let pts = angles.map(t => {
    const r = scale * uni(0.2, 1);
    return {x: offset + r * Math.cos(t), y: level * uni(0, 1), z: -offset + r * Math.sin(t)};
  });
  let label = 'star';
  const kind = rand();
  if (kind < 0.15) { for (let k = pts.length - 1; k > 0; k--) { const j = int(0, k); [pts[k], pts[j]] = [pts[j], pts[k]]; } label = 'shuffled'; }
  else if (kind < 0.22) { pts.push({...pts[int(0, pts.length - 1)]}); label = 'duplicate'; }
  else if (kind < 0.27) { const a = pts[0], b = pts[1]; pts.splice(1, 0, {x: a.x + 2 * (b.x - a.x), y: a.y, z: a.z + 2 * (b.z - a.z)}); label = 'backtrack'; }
  else if (kind < 0.32) { pts = pts.map(p => ({x: Math.round(p.x * 2) / 2, y: p.y, z: Math.round(p.z * 2) / 2})); label = 'snapped'; }
  else if (kind < 0.36) { pts.reverse(); label = 'reversed'; }
  const opt = rand();
  const opts = opt < 0.4 ? undefined : opt < 0.7 ? {heightM: logUni(1, 5)} : {heightM: rand() < 0.5 ? null : logUni(1, 5), levelToleranceM: pick([0, 0.01, 0.02, 0.05, 1])};
  run.roomFromPoints(`random ${label} ${n} ${i}`, pts, opts);
}

// validateCapture
const baseCapture = {schemaVersion: '1.0', sessionId: 'synthetic-room-001', coordinateSystem: 'right-handed-y-up', units: 'm', tracking: 'normal', timestamp: '2026-01-01T12:00:00.000Z', points: rectangle, cameraPosition: {x: 1, y: 1.5, z: 1}, source: 'synthetic'};
run.validateCapture('example core-room-capture', readJson('examples/core-room-capture.json'));
run.validateCapture('example core-box-capture', readJson('examples/core-box-capture.json'));
{
  const input = clone(baseCapture); input.normal = {x: 0, y: 1, z: 0}; input.points[0].normal = {x: 0, y: 1, z: 0}; input.points[0].sessionId = input.sessionId; input.points[0].tracking = 'normal'; input.points[0].timestamp = input.timestamp;
  run.validateCapture('core.test optional normals', input);
  for (const [key, value] of [['schemaVersion', '2.0'], ['sessionId', ''], ['coordinateSystem', 'left-handed'], ['units', 'cm'], ['tracking', 'limited'], ['source', 'guessed'], ['timestamp', '2026-01-01']]) run.validateCapture(`core.test bad ${key}`, {...baseCapture, [key]: value});
  for (const [key, value] of [['sessionId', 'other'], ['coordinateSystem', 'left-handed'], ['units', 'cm'], ['tracking', 'lost'], ['source', 'arkit']]) { const c = clone(baseCapture); c.points[1][key] = value; run.validateCapture(`core.test point ${key}`, c); }
  run.validateCapture('core.test no points', {...baseCapture, points: []});
  run.validateCapture('core.test string camera', {...baseCapture, cameraPosition: {x: 0, y: 1, z: '0'}});
  run.validateCapture('core.test zero normal', {...baseCapture, normal: {x: 0, y: 0, z: 0}});
  run.validateCapture('core.test 1001 points', {...baseCapture, points: new Array(1001).fill({x: 0, y: 0, z: 0})});
  run.validateCapture('1000 points', {...baseCapture, points: new Array(1000).fill({x: 0, y: 0, z: 0})});
  run.validateCapture('core.test feb 30', {...baseCapture, timestamp: '2026-02-30T12:00:00Z'});
  run.validateCapture('core.test hour 24', {...baseCapture, timestamp: '2026-01-01T24:00:00Z'});
  run.validateCapture('native extra fields dropped', {...baseCapture, source: 'arkit', mode: 'box', pointLabels: ['a'], points: [{x: 0, y: 0, z: 0, label: 'Origin', confidence: 1}]});
  for (const bad of BAD_OBJECTS) run.validateCapture(`capture ${String(JSON.stringify(bad))}`, bad);
  for (const key of Object.keys(baseCapture)) { const c = clone(baseCapture); delete c[key]; run.validateCapture(`missing ${key}`, c); }
  for (const key of ['schemaVersion', 'sessionId', 'coordinateSystem', 'units', 'tracking', 'timestamp', 'source']) for (const bad of [null, 1, true, {}, [], 'x']) run.validateCapture(`${key} ${JSON.stringify(bad)}`, {...baseCapture, [key]: bad});
  for (const src of ['arkit', 'arcore', 'manual', 'synthetic', 'ARKIT', 'lidar', '']) run.validateCapture(`source ${src}`, {...baseCapture, source: src});
  for (const bad of BAD_OBJECTS.concat([{x: 1, y: 1}, {x: 0, y: 0, z: NaN}])) {
    run.validateCapture(`camera ${String(JSON.stringify(bad))}`, {...baseCapture, cameraPosition: bad});
    const c = clone(baseCapture); c.points[2] = bad; run.validateCapture(`point ${String(JSON.stringify(bad))}`, c);
  }
  for (const n of [{x: 0, y: 1.05, z: 0}, {x: 0, y: 1.0500001, z: 0}, {x: 0, y: 0.95, z: 0}, {x: 0, y: 0.9499999, z: 0}, {x: 0.6, y: 0.8, z: 0}, null, 'up', [], {x: 0, y: 1}, {x: 1e308, y: 1e308, z: 0}, {x: 0, y: -1, z: 0}]) {
    run.validateCapture(`capture normal ${JSON.stringify(n)}`, {...baseCapture, normal: n});
    const c = clone(baseCapture); c.points[3].normal = n; run.validateCapture(`point normal ${JSON.stringify(n)}`, c);
  }
  for (const [field, values] of [['sessionId', [null, 1, 'synthetic-room-001', 'other']], ['units', ['m', 'cm', null]], ['coordinateSystem', ['right-handed-y-up', 'y-up', 0]], ['source', ['synthetic', 'arkit', null]], ['tracking', ['normal', 'limited', null, true]], ['timestamp', ['2026-01-01T00:00:00Z', '2026-01-01', null, 5, '2026-13-01T00:00:00Z', '2026-02-29T00:00:00Z']]]) {
    for (const value of values) { const c = clone(baseCapture); c.points[0][field] = value; run.validateCapture(`point ${field} ${JSON.stringify(value)}`, c); }
  }
  // Session IDs.
  const idChars = 'aZ09._:-/ é\n';
  for (let i = 0; i < 120; i++) {
    const len = pick([0, 1, 2, 5, 127, 128, 129, 200]);
    let s = '';
    for (let k = 0; k < len; k++) s += rand() < 0.97 ? pick('abcXYZ0189._:-'.split('')) : pick(idChars.split(''));
    run.validateCapture(`session id ${i}`, {...baseCapture, sessionId: s});
  }
  for (const s of ['.abc', '-abc', 'a', 'A'.repeat(128), 'A'.repeat(129), 'abc\n', 'ab c', 'café', '9:00']) run.validateCapture(`session id ${JSON.stringify(s)}`, {...baseCapture, sessionId: s});
  // Timestamps: random field values exercise Date.parse acceptance and the calendar check.
  const p2 = n => String(n).padStart(2, '0');
  for (let i = 0; i < 500; i++) {
    const year = pick([0, 1900, 2000, 2024, 2026, 2100, 9999, int(0, 9999)]);
    const month = rand() < 0.8 ? int(1, 12) : int(0, 99);
    const day = rand() < 0.6 ? int(1, 31) : pick([0, 28, 29, 30, 31, 32, int(0, 99)]);
    const hour = rand() < 0.7 ? int(0, 23) : pick([24, 24, 25, int(0, 99)]);
    const minute = rand() < 0.8 ? int(0, 59) : pick([0, 60, int(0, 99)]);
    const second = rand() < 0.8 ? int(0, 59) : pick([0, 60, int(0, 99)]);
    const frac = pick(['', '', '.0', '.000', '.5', '.123456789', '.000000000', '.0000000001', '.', '.0001']);
    const tz = pick(['Z', 'Z', '+00:00', '-05:30', '+23:59', '+24:00', '-12:60', `+${p2(int(0, 99))}:${p2(int(0, 99))}`, 'z', '+0500', '']);
    const ts = `${String(year).padStart(4, '0')}-${p2(month)}-${p2(day)}T${p2(hour)}:${p2(minute)}:${p2(second)}${frac}${tz}`;
    run.validateCapture(`timestamp ${ts}`, {...baseCapture, timestamp: ts});
  }
  for (const ts of ['2024-02-29T00:00:00Z', '2023-02-29T00:00:00Z', '1900-02-29T00:00:00Z', '2000-02-29T00:00:00Z', '2026-04-31T00:00:00Z', '2026-01-01T12:00:00.000Z\n', ' 2026-01-01T12:00:00Z', '2026-01-01t12:00:00Z', '2026-01-01T12:00Z', '+002026-01-01T12:00:00Z', '２０２６-01-01T12:00:00Z']) run.validateCapture(`timestamp ${JSON.stringify(ts)}`, {...baseCapture, timestamp: ts});
  // Random valid captures with optional per-point metadata.
  for (let i = 0; i < 150; i++) {
    const c = {...clone(baseCapture), sessionId: `s-${i}`, source: pick(['arkit', 'arcore', 'manual', 'synthetic'])};
    c.points = Array.from({length: int(1, 12)}, () => {
      const p = {x: uni(-50, 50), y: uni(-5, 5), z: uni(-50, 50)};
      if (rand() < 0.3) p.sessionId = c.sessionId;
      if (rand() < 0.3) p.tracking = 'normal';
      if (rand() < 0.2) p.units = 'm';
      if (rand() < 0.2) p.source = c.source;
      if (rand() < 0.2) p.coordinateSystem = 'right-handed-y-up';
      if (rand() < 0.3) { const t = uni(0, Math.PI), f = uni(0, 2 * Math.PI), s = uni(0.94, 1.06); p.normal = {x: s * Math.sin(t) * Math.cos(f), y: s * Math.cos(t), z: s * Math.sin(t) * Math.sin(f)}; }
      if (rand() < 0.2) p.timestamp = '2026-11-21T08:30:15.25+01:00';
      if (rand() < 0.03) p.sessionId = 'intruder';
      return p;
    });
    if (rand() < 0.3) c.normal = {x: 0, y: uni(0.94, 1.06), z: 0};
    run.validateCapture(`random capture ${i}`, c);
  }
}

// ------------------------------------- uncertainty and outline validation
// Appended last so the PRNG stream of the earlier suites is unchanged.
// measure with explicit tap uncertainty, and measureArea.
{
  const cal = P.calibrateRectangle(planarRequest.referenceCorners, planarRequest.referenceWidthM, planarRequest.referenceHeightM);
  for (const options of [undefined, null, {}, {sigmaPx: 0}, {sigmaPx: 0.5}, {sigmaPx: 3}, {sigmaPx: 1e6}, {sigmaPx: -1}, {sigmaPx: NaN},
    {sigmaPx: '2'}, {sigmaPx: null}, 5, 'x', [], {other: 1}]) {
    run.measure(`example options ${String(JSON.stringify(options))}`, cal, planarRequest.a, planarRequest.b, options);
    run.measureArea(`example options ${String(JSON.stringify(options))}`, cal, planarRequest.referenceCorners, options);
  }
  // The review's floor scene: A4 on the floor 1 m ahead, camera 1.4 m high,
  // 35 degrees down, f = 3000 px; segments and squares marching away.
  const t = 35 * Math.PI / 180;
  const floor = (x, y) => { const zc = y * Math.cos(t) + 1.4 * Math.sin(t), yc = -y * Math.sin(t) + 1.4 * Math.cos(t); return {x: 2016 + 3000 * x / zc, y: 1512 + 3000 * yc / zc}; };
  const fc = P.calibrateRectangle([floor(-.105, 1), floor(.105, 1), floor(.105, 1.297), floor(-.105, 1.297)], .21, .297);
  for (let d = 0.5; d <= 30; d *= 1.25) {
    run.measure(`floor segment at ${d}`, fc, floor(-.5, d), floor(.5, d));
    run.measureArea(`floor square at ${d}`, fc, [floor(-.5, d), floor(.5, d), floor(.5, d + 1), floor(-.5, d + 1)]);
  }
  for (const bad of [null, undefined, 'abc', {}, 5]) run.measureArea(`not an array ${String(bad)}`, cal, bad);
  for (const bad of [null, undefined, 5, {}, {matrix: null}]) run.measureArea(`bad calibration ${String(JSON.stringify(bad))}`, bad, planarRequest.referenceCorners);
  run.measureArea('bad calibration, no points', {matrix: null, corners: cal.corners}, []);
  run.measureArea('no points', cal, []);
  for (const bad of BAD_OBJECTS.concat([{x: 1}, {x: NaN, y: 0}])) run.measureArea(`bad element ${String(JSON.stringify(bad))}`, cal, [{x: 0, y: 0}, bad, {x: 1, y: 1}]);
  for (const corners of [undefined, null, [], cal.corners.slice(0, 3), [cal.corners[0], cal.corners[1], cal.corners[2], {x: 'a', y: 1}],
    [cal.corners[0], 7, cal.corners[2], cal.corners[3]], [cal.corners[0], cal.corners[1], null, cal.corners[3]]]) {
    run.measureArea(`tampered corners ${String(JSON.stringify(corners))}`, {...cal, corners}, planarRequest.referenceCorners);
    run.measure(`tampered corners, sigma 0 ${String(JSON.stringify(corners))}`, {...cal, corners}, {x: 200, y: 200}, {x: 700, y: 200}, {sigmaPx: 0});
  }
  run.measureArea('bow-tie', cal, [{x: 200, y: 200}, {x: 400, y: 300}, {x: 400, y: 200}, {x: 200, y: 300}]);
  run.measureArea('repeated first corner', cal, [{x: 200, y: 200}, {x: 400, y: 200}, {x: 400, y: 300}, {x: 200, y: 200}]);
  run.measureArea('two points', cal, [{x: 200, y: 200}, {x: 400, y: 200}]);
}
// Star-shaped (simple) random outlines over valid calibrations, near and far.
for (const {name, cal} of validCalibrations.slice(0, 300)) {
  const [c0, c1, , c3] = cal.corners;
  const at = (u, v) => ({x: c0.x + (c1.x - c0.x) * u + (c3.x - c0.x) * v, y: c0.y + (c1.y - c0.y) * u + (c3.y - c0.y) * v});
  const n = int(3, 9), range = pick([0.4, 1, 3, 20]), cu = uni(-range, range), cv = uni(-range, range);
  const angles = Array.from({length: n}, () => uni(0, 2 * Math.PI)).sort((p, q) => p - q);
  const outline = angles.map(a => { const r = uni(0.1, 0.5); return at(cu + r * Math.cos(a), cv + r * Math.sin(a)); });
  run.measureArea(`${name} outline`, cal, outline, rand() < 0.3 ? {sigmaPx: pick([0, 0.5, 2, 5])} : undefined);
  run.measure(`${name} segment sigma`, cal, at(uni(0, 1), uni(0, 1)), at(uni(-range, range), uni(-range, range)), {sigmaPx: pick([0, 0.5, 2, 5])});
}

// polygonArea: simple, degenerate and self-crossing outlines.
run.polygonArea('bow-tie', [{x: 0, y: 0}, {x: 2, y: 1}, {x: 2, y: 0}, {x: 0, y: 1}]);
run.polygonArea('two points', [{x: 0, y: 0}, {x: 2, y: 1}]);
run.polygonArea('repeated first corner', [{x: 0, y: 0}, {x: 2, y: 0}, {x: 2, y: 1}, {x: 0, y: 0}]);
run.polygonArea('collinear', [{x: 0, y: 0}, {x: 1, y: 0}, {x: 2, y: 0}]);
run.polygonArea('single point repeated', [{x: 1, y: 1}, {x: 1, y: 1}, {x: 1, y: 1}]);
run.polygonArea('concave', [{x: 0, y: 0}, {x: 4, y: 0}, {x: 4, y: 2}, {x: 2, y: 2}, {x: 2, y: 4}, {x: 0, y: 4}]);
run.polygonArea('self-touching', [{x: 0, y: 0}, {x: 4, y: 0}, {x: 4, y: 4}, {x: 2, y: 0}, {x: 0, y: 4}]);
run.polygonArea('too many points', Array.from({length: 1001}, (_, i) => ({x: Math.cos(i / 1001 * 2 * Math.PI), y: Math.sin(i / 1001 * 2 * Math.PI)})));
for (let i = 0; i < 200; i++) {
  const n = int(3, 24);
  const scale = pick([1, 100, 1e4, 1e9, 1e160, 1e200]);
  const off = pick([0, 0, 1e6, -1e12]);
  const angles = Array.from({length: n}, () => uni(0, 2 * Math.PI)).sort((p, q) => p - q);
  const pts = angles.map(a => { const r = scale * uni(0.05, 1); return {x: off + r * Math.cos(a), y: off + r * Math.sin(a)}; });
  run.polygonArea(`star-shaped ${n} points ${i}`, pts);
}

// ------------------------------------------------------------------ write
fs.mkdirSync(outDir, {recursive: true});
let total = 0;
for (const [fnName, cases] of Object.entries(suites)) {
  const file = path.join(outDir, `${fnName}.json`);
  fs.writeFileSync(file, JSON.stringify({function: fnName, generator: 'photo-measure-app/scripts/export_core_fixtures.mjs', node: process.version, cases}, null, 0) + '\n');
  const ok = cases.filter(c => c.ok).length;
  total += cases.length;
  console.log(`${fnName}: ${cases.length} cases (${ok} accepted, ${cases.length - ok} rejected)`);
}
console.log(`${total} cases written to ${outDir}`);
