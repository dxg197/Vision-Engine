'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const M = require('../web/core/measurement.js');
const P = require('../web/core/planar.js');
let checks = 0;
function test(name, fn) { fn(); checks++; process.stdout.write(`PASS ${name}\n`); }
function near(actual, expected, tolerance = 1e-10) { assert.ok(Number.isFinite(actual) && Math.abs(actual-expected) <= tolerance * Math.max(1, Math.abs(expected)), `Expected ${actual} ≈ ${expected}`); }
function fails(fn, text) { assert.throws(fn, text); }
const clone = value => JSON.parse(JSON.stringify(value));
const K = {fx: 1000, fy: 800, cx: 640, cy: 480, width: 1280, height: 960};
const project = ({x,y,z}, k = K) => ({x: k.fx*x/z+k.cx, y: k.fy*y/z+k.cy});
const target = {a: project({x:.4,y:-.2,z:5}), b: project({x:1.4,y:.3,z:5}), knownLengthM:Math.hypot(1,.5), intrinsics:K, imageWidth:1280,imageHeight:960};

test('known-target range recovers off-axis depth and midpoint range with unequal fx/fy', () => {
  const r = M.knownTargetRange(target);
  near(r.depthM,5); near(r.midpointCameraM.x,.9); near(r.midpointCameraM.y,.05); near(r.midpointCameraM.z,5);
  near(r.slantRangeM,Math.hypot(.9,.05,5)); assert.ok(r.slantRangeM>r.depthM);
  assert.equal(r.midpointCoordinateSystem,'camera-x-right-y-down-z-forward');
});
test('endpoint order and image resizing preserve metric range when intrinsics follow the image', () => {
  const flipped=M.knownTargetRange({...target,a:target.b,b:target.a});near(flipped.depthM,5);
  const k={fx:500,fy:400,cx:320,cy:240,width:640,height:480};
  const r=M.knownTargetRange({...target,a:{x:target.a.x/2,y:target.a.y/2},b:{x:target.b.x/2,y:target.b.y/2},intrinsics:k,imageWidth:640,imageHeight:480});
  near(r.depthM,5);near(r.slantRangeM,flipped.slantRangeM);
});
test('camera range rejects stale dimensions, malformed intrinsics and invalid image points', () => {
  fails(()=>M.knownTargetRange({...target,imageWidth:960,imageHeight:1280}),/match/);
  fails(()=>M.knownTargetRange({...target,intrinsics:{...K,fx:0}}),/greater/);
  fails(()=>M.knownTargetRange({...target,intrinsics:{...K,cy:Infinity}}),/finite/);
  fails(()=>M.knownTargetRange({...target,a:{x:-1,y:50}}),/inside/);
  fails(()=>M.knownTargetRange({...target,b:{x:1281,y:50}}),/inside/);
  fails(()=>M.knownTargetRange({...target,a:{x:'50',y:50}}),/finite/);
  fails(()=>M.knownTargetRange({...target,b:target.a}),/at least/);
  fails(()=>M.knownTargetRange({...target,knownLengthM:-1}),/greater/);
  fails(()=>M.knownTargetRange({...target,intrinsics:null}),/object/);
});
test('single-reference focal estimate recovers square-pixel focal scale and declares its assumptions', () => {
  const calibration=M.calibrateFocalFromFrontoparallel({knownLengthM:.5,depthM:2,a:{x:400,y:400},b:{x:650,y:400},imageWidth:1280,imageHeight:960});
  near(calibration.fx,1000);near(calibration.fy,1000);near(calibration.cx,640);near(calibration.cy,480);
  assert.equal(calibration.isApproximate,true);assert.ok(calibration.assumptions.some(a=>a.includes('does not calibrate lens distortion')));
  const r=M.knownTargetRange({knownLengthM:1,a:{x:390,y:480},b:{x:890,y:480},intrinsics:calibration,imageWidth:1280,imageHeight:960});
  near(r.depthM,2);near(r.slantRangeM,2);
});
test('focal estimate uses a rotated segment and rejects invalid dimensions and calibration depth', () => {
  const r=M.calibrateFocalFromFrontoparallel({knownLengthM:.5,depthM:2,a:{x:400,y:300},b:{x:550,y:500},imageWidth:1280,imageHeight:960});
  near(r.fx,1000);
  fails(()=>M.calibrateFocalFromFrontoparallel({knownLengthM:1,depthM:0,a:{x:0,y:0},b:{x:20,y:20},imageWidth:100,imageHeight:100}),/greater/);
  fails(()=>M.calibrateFocalFromFrontoparallel({knownLengthM:1,depthM:1,a:{x:0,y:0},b:{x:20,y:20},imageWidth:100.5,imageHeight:100}),/integer/);
});
test('level-ground geometry matches a known triangle and the vertical limit', () => {
  const r=M.groundRange({cameraHeightM:1.5,depressionDeg:30});
  near(r.horizontalM,1.5*Math.sqrt(3));near(r.slantM,3);near(r.interval.horizontalLowM,r.horizontalM);near(r.interval.slantHighM,r.slantM);
  const vertical=M.groundRange({cameraHeightM:1.5,depressionDeg:90});near(vertical.horizontalM,0);near(vertical.slantM,1.5);
});
test('ground-range bounds contain every extremal height and angle combination', () => {
  const r=M.groundRange({cameraHeightM:1.5,depressionDeg:15,heightUncertaintyM:.1,angleUncertaintyDeg:2});
  assert.equal(r.intervalKind,'deterministic-input-bounds');
  for(const h of [1.4,1.5,1.6])for(const a of [13,15,17]){
    const v=M.groundRange({cameraHeightM:h,depressionDeg:a});
    assert.ok(v.horizontalM>=r.interval.horizontalLowM-1e-12&&v.horizontalM<=r.interval.horizontalHighM+1e-12);
    assert.ok(v.slantM>=r.interval.slantLowM-1e-12&&v.slantM<=r.interval.slantHighM+1e-12);
  }
});
test('ground range refuses horizon crossing, near-horizontal estimates and invalid bounds', () => {
  fails(()=>M.groundRange({cameraHeightM:1.5,depressionDeg:.8}),/at least/);
  fails(()=>M.groundRange({cameraHeightM:1.5,depressionDeg:2,angleUncertaintyDeg:3}),/horizon/);
  fails(()=>M.groundRange({cameraHeightM:1.5,depressionDeg:1.5,angleUncertaintyDeg:1}),/at least/);
  fails(()=>M.groundRange({cameraHeightM:1.5,depressionDeg:89,angleUncertaintyDeg:2}),/90/);
  fails(()=>M.groundRange({cameraHeightM:1.5,depressionDeg:30,heightUncertaintyM:1.5}),/positive/);
  fails(()=>M.groundRange({cameraHeightM:1.5,depressionDeg:30,angleUncertaintyDeg:-1}),/negative/);
  fails(()=>M.groundRange({cameraHeightM:1.5,depressionDeg:NaN}),/finite/);
});
test('3D Euclidean distances are frame-translation invariant and reject invalid coordinates', () => {
  near(M.distance3D({x:0,y:0,z:0},{x:3,y:4,z:12}),13);
  near(M.distance3D({x:100,y:-100,z:7},{x:103,y:-96,z:19}),13);
  near(M.distance3D({x:0,y:0,z:0},{x:0,y:0,z:0}),0);
  fails(()=>M.distance3D({x:0,y:0,z:0},{x:0,y:0,z:Infinity}),/finite/);
});
test('box uses local x as width, local y as height, and local z as depth', () => {
  const r=M.boxFromEdges({x:1,y:2,z:3},{x:4,y:2,z:3},{x:1,y:6,z:3},{x:1,y:2,z:8});
  near(r.widthM,3);near(r.heightM,4);near(r.depthM,5);near(r.volumeM3,60);near(r.orthogonalityMaxErrorDeg,0);
});
test('rotated rectangular boxes remain valid; skew and collapsed edges are rejected', () => {
  // Rotation about global Y: local X and Z axes both rotate by 45 degrees.
  const q=Math.SQRT1_2,o={x:2,y:3,z:4};
  const r=M.boxFromEdges(o,{x:2+3*q,y:3,z:4+3*q},{x:2,y:7,z:4},{x:2-5*q,y:3,z:4+5*q});
  near(r.volumeM3,60);
  fails(()=>M.boxFromEdges(o,{x:5,y:3,z:4},{x:3,y:7,z:4},{x:2,y:3,z:9}),/perpendicular/);
  fails(()=>M.boxFromEdges(o,o,{x:2,y:7,z:4},{x:2,y:3,z:9}),/distinct/);
  fails(()=>M.boxFromEdges(o,{x:5,y:3,z:4},{x:2,y:7,z:4},{x:2,y:3,z:9},{orthogonalityToleranceDeg:30}),/between/);
});
const floor=coordinates=>coordinates.map(([x,z])=>({x,y:0,z}));
const rectangle=floor([[0,0],[4,0],[4,3],[0,3]]);
test('room polygon calculates floor area, perimeter, wall lengths and optional volume', () => {
  const r=M.roomFromPoints(rectangle,{heightM:2.5});near(r.floorAreaM2,12);near(r.perimeterM,14);near(r.volumeM3,30);assert.deepEqual(r.wallLengthsM,[4,3,4,3]);
  assert.equal(M.roomFromPoints(rectangle).volumeM3,null);
});
test('room area is stable under winding reversal, translation and concave boundaries', () => {
  const concave=floor([[0,0],[4,0],[4,2],[2,2],[2,4],[0,4]]);
  const r=M.roomFromPoints(concave);near(r.floorAreaM2,12);near(r.perimeterM,16);
  const shifted=concave.slice().reverse().map(p=>({x:p.x+1e9,y:123,z:p.z-1e9}));
  const s=M.roomFromPoints(shifted);near(s.floorAreaM2,12);near(s.perimeterM,16);near(s.floorElevationM,123);
});
test('room measurement rejects nonlevel, repeated, crossing and self-touching boundaries', () => {
  fails(()=>M.roomFromPoints(rectangle.map((p,i)=>({...p,y:i===0?.05:0}))),/horizontal level/);
  fails(()=>M.roomFromPoints([...rectangle,rectangle[0]]),/distinct/);
  fails(()=>M.roomFromPoints(floor([[0,0],[4,3],[4,0],[0,3]])),/crosses/);
  fails(()=>M.roomFromPoints(floor([[0,0],[4,0],[4,4],[2,0],[0,4]])),/crosses|touches/);
  fails(()=>M.roomFromPoints(floor([[0,0],[3,0],[1,0],[1,2],[0,2]])),/doubles back/);
  fails(()=>M.roomFromPoints(floor([[0,0],[1,0],[2,0]])),/doubles back|zero/);
  fails(()=>M.roomFromPoints(rectangle,{heightM:0}),/greater/);
});
test('small accepted floor Y noise does not inflate horizontal wall lengths', () => {
  const r=M.roomFromPoints(rectangle.map((p,i)=>({...p,y:i%2?.01:0})));near(r.floorAreaM2,12);near(r.perimeterM,14);
  fails(()=>M.roomFromPoints(rectangle,{levelToleranceM:-1}),/negative/);
});
const capture={schemaVersion:'1.0',sessionId:'synthetic-room-001',coordinateSystem:'right-handed-y-up',units:'m',tracking:'normal',timestamp:'2026-01-01T12:00:00.000Z',points:rectangle,cameraPosition:{x:1,y:1.5,z:1},source:'synthetic'};
test('capture validation clones canonical values and preserves valid optional normals', () => {
  const input=clone(capture);input.normal={x:0,y:1,z:0};input.points[0].normal={x:0,y:1,z:0};input.points[0].sessionId=input.sessionId;input.points[0].tracking='normal';input.points[0].timestamp=input.timestamp;
  const result=M.validateCapture(input);assert.deepEqual(result.points[0].normal,{x:0,y:1,z:0});assert.notEqual(result,input);assert.notEqual(result.points,input.points);result.points[0].x=100;assert.equal(input.points[0].x,0);
});
test('capture validation rejects session/frame/unit/tracking mixtures and malformed metadata', () => {
  for(const [key,value] of [['schemaVersion','2.0'],['sessionId',''],['coordinateSystem','left-handed'],['units','cm'],['tracking','limited'],['source','guessed'],['timestamp','2026-01-01']]){
    fails(()=>M.validateCapture({...capture,[key]:value}));
  }
  for(const [key,value] of [['sessionId','other'],['coordinateSystem','left-handed'],['units','cm'],['tracking','lost'],['source','arkit']]){
    const input=clone(capture);input.points[1][key]=value;fails(()=>M.validateCapture(input));
  }
  fails(()=>M.validateCapture({...capture,points:[]}));
  fails(()=>M.validateCapture({...capture,cameraPosition:{x:0,y:1,z:'0'}}),/finite/);
  fails(()=>M.validateCapture({...capture,normal:{x:0,y:0,z:0}}),/unit/);
  fails(()=>M.validateCapture({...capture,points:new Array(1001).fill({x:0,y:0,z:0})}),/between/);
  fails(()=>M.validateCapture({...capture,timestamp:'2026-02-30T12:00:00Z'}),/invalid calendar/);
  fails(()=>M.validateCapture({...capture,timestamp:'2026-01-01T24:00:00Z'}),/invalid calendar/);
});
test('planar module recovers a known oblique metric diagonal independently of the distance module', () => {
  const image=(x,y)=>({x:(700*x+90*y+300)/(1+.2*x+.1*y),y:(-80*x+500*y+250)/(1+.2*x+.1*y)});
  const c=P.calibrateRectangle([image(0,0),image(.2,0),image(.2,.15),image(0,.15)],.2,.15);
  near(P.measure(c,image(.3,.1),image(.6,.5)).length,.5);assert.equal(P.measure(c,image(.3,.1),image(.6,.5)).extrapolated,true);
  fails(()=>P.mapPoint({matrix:[1,2,3]},{x:10,y:10}),/valid reference/);
});
test('polygon area rejects crossing, repeated and too-few corners instead of returning a wrong area', () => {
  const pts = list => list.map(([x,y]) => ({x,y}));
  fails(() => P.polygonArea(pts([[0,0],[2,1],[2,0],[0,1]])), /crosses or touches/);
  fails(() => P.polygonArea(pts([[0,0],[2,1]])), /between 3 and 1000/);
  fails(() => P.polygonArea([]), /between 3 and 1000/);
  fails(() => P.polygonArea(pts([[0,0],[2,0],[2,1],[0,0]])), /distinct/);
  fails(() => P.polygonArea(pts([[0,0],[1,0],[2,0]])), /doubles back/);
  near(P.polygonArea(pts([[0,0],[4,0],[4,2],[2,2],[2,4],[0,4]])), 12);
});
// The review's floor scene: 4032x3024 photo, camera 1.4 m high and 35 degrees down, f = 3000 px, A4 on the floor 1 m ahead.
const tilt = 35 * Math.PI / 180;
const floorPoint = (x, y) => { const zc = y * Math.cos(tilt) + 1.4 * Math.sin(tilt), yc = -y * Math.sin(tilt) + 1.4 * Math.cos(tilt); return {x: 2016 + 3000 * x / zc, y: 1512 + 3000 * yc / zc}; };
const floorCal = P.calibrateRectangle([floorPoint(-.105,1), floorPoint(.105,1), floorPoint(.105,1.297), floorPoint(-.105,1.297)], .21, .297);
test('planar lengths far from the reference carry a wide tap-error interval', () => {
  const far = P.measure(floorCal, floorPoint(-.5,6), floorPoint(.5,6));
  near(far.length, 1, 1e-9); assert.equal(far.extrapolated, true);
  assert.ok(far.uncertainty / far.length > .1, `relative uncertainty ${far.uncertainty / far.length}`);
  assert.equal(far.low, far.length - far.uncertainty); assert.equal(far.high, far.length + far.uncertainty);
  const close = P.measure(floorCal, floorPoint(-.1,1.1), floorPoint(.1,1.1));
  assert.ok(close.uncertainty / close.length < .02); assert.equal(close.extrapolated, false);
  assert.equal(P.measure(floorCal, floorPoint(-.1,1.1), floorPoint(.1,1.1), {sigmaPx: 0}).uncertainty, 0);
  fails(() => P.measure(floorCal, floorPoint(-.1,1.1), floorPoint(.1,1.1), {sigmaPx: -1}), /nonnegative/);
  // 20 px below the horizon a tap shift can cross it: the length has no bound at all.
  const edge = P.measure(floorCal, floorPoint(0,3), {x: 2016, y: 1512 - 3000 * Math.tan(tilt) + 20});
  assert.ok(edge.length > 100); assert.equal(edge.uncertainty, null); assert.equal(edge.low, null); assert.equal(edge.high, null);
});
test('planar areas report extrapolation and a tap-error interval', () => {
  const far = P.measureArea(floorCal, [floorPoint(-.5,5), floorPoint(.5,5), floorPoint(.5,6), floorPoint(-.5,6)]);
  near(far.area, 1, 1e-9); assert.equal(far.extrapolated, true); assert.ok(far.uncertainty / far.area > .1);
  const inside = P.measureArea(floorCal, [floorPoint(-.05,1.05), floorPoint(.05,1.05), floorPoint(.05,1.15), floorPoint(-.05,1.15)]);
  near(inside.area, .01, 1e-9); assert.equal(inside.extrapolated, false); assert.ok(inside.uncertainty / inside.area < .1);
  fails(() => P.measureArea(floorCal, [floorPoint(0,1.05), floorPoint(.05,1.1), floorPoint(.05,1.05), floorPoint(0,1.1)]), /crosses/);
});
test('browser UMD module exposes the same API without CommonJS or external packages', () => {
  const context=vm.createContext({});vm.runInContext(fs.readFileSync(path.join(__dirname,'../web/core/measurement.js'),'utf8'),context);
  assert.equal(typeof context.MeasurementCore.knownTargetRange,'function');assert.equal(typeof context.MeasurementCore.roomFromPoints,'function');
  near(context.MeasurementCore.groundRange({cameraHeightM:2,depressionDeg:45}).horizontalM,2);
});
process.stdout.write(`\n${checks} core checks passed. Synthetic geometry is not a physical accuracy certification.\n`);
