'use strict';
// cornerSigmaPx: detected reference corners are more precise than taps. Absent, results
// are unchanged; the Rust mirror (core/src/quick) must give the same numbers.
const assert = require('node:assert/strict');
const G = require('../web/core/planar.js');
const IN = 0.0254;
const paper = [{x: 1905, y: 1417.5}, {x: 2177.5, y: 1405}, {x: 2195, y: 1747.5}, {x: 1922.5, y: 1757.5}];
const cal = G.calibrateRectangle(paper, 8.5 * IN, 11 * IN);
const a = {x: 105, y: 710}, b = {x: 1057.5, y: 685};
const base = G.measure(cal, a, b), same = G.measure(cal, a, b, {sigmaPx: 1.5, cornerSigmaPx: 1.5}), tight = G.measure(cal, a, b, {cornerSigmaPx: 0.6});
assert.equal(same.uncertainty, base.uncertainty);
assert.equal(tight.length, base.length);
assert.ok(tight.uncertainty < 0.5 * base.uncertainty);
assert.equal(tight.uncertainty, 0.033837561812326847);   // mirrored in core/src/quick/planar.rs tests
assert.throws(() => G.measure(cal, a, b, {cornerSigmaPx: -1}), /nonnegative/);
const area = G.measureArea(cal, [a, b, {x: 1075, y: 1310}, {x: 137.5, y: 1310}], {cornerSigmaPx: 0.6});
assert.equal(area.uncertainty, 0.026840225153444426);
console.log('6 corner-sigma checks passed.');
