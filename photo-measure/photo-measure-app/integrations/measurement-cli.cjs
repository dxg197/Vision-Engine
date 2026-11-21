#!/usr/bin/env node
'use strict';
/** Offline/development bridge. Do not launch this subprocess from packaged Diamond. */
const crypto = require('node:crypto');
const core = require('../web/core/measurement.js');
const planar = require('../web/core/planar.js');
const {assertRecord, validateRecord} = require('./measurement-record.cjs');
const MAX_REQUEST_BYTES = 1024 * 1024;

function plain(value, name) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${name} must be an object.`);
  return value;
}
function checkedImage(value) {
  plain(value, 'image');
  if (!Number.isInteger(value.width) || value.width < 1 || value.width > 100000 || !Number.isInteger(value.height) || value.height < 1 || value.height > 100000) throw new Error('image must declare the exact orientation-normalized measurement-raster width and height.');
  if (value.orientationNormalized !== true) throw new Error('Normalize EXIF orientation, the image, intrinsics, and all points before measuring.');
  const image = {width: value.width, height: value.height, orientationNormalized: true};
  for (const key of ['sha256', 'originalExifOrientation']) if (value[key] !== undefined) image[key] = value[key];
  return image;
}
function checkedPoint(value, image) {
  plain(value, 'image point');
  if (typeof value.x !== 'number' || !Number.isFinite(value.x) || value.x < 0 || value.x > image.width || typeof value.y !== 'number' || !Number.isFinite(value.y) || value.y < 0 || value.y > image.height) throw new Error('Points must use the declared measurement-raster pixels, within its dimensions.');
  return {x: value.x, y: value.y};
}
function createRecord(request, mode, method, values, assumptions, extra = {}) {
  const source = extra.capture?.source ?? request.source ?? 'vision';
  if (extra.capture && request.source !== undefined && request.source !== source) throw new Error('Request source must match the capture source.');
  if (!extra.capture && !['manual', 'synthetic', 'vision'].includes(source)) throw new Error('AR sources require a validated metric capture.');
  const id = request.id || `measurement-${crypto.randomUUID()}`;
  const context = {...(request.context || {})};
  if (extra.capture) {
    if (context.sessionId && context.sessionId !== extra.capture.sessionId) throw new Error('Context and capture session IDs differ.');
    context.sessionId = extra.capture.sessionId;
  }
  const record = {
    schemaVersion: '1.0', id, createdAt: request.createdAt || new Date().toISOString(),
    mode, method, source, units: 'm', values, assumptions,
    warnings: ['Consumer estimate. Physical accuracy has not been established for this record.'],
    validationStatus: source === 'synthetic' ? 'synthetic' : 'unvalidated', context,
    ...extra
  };
  if (source === 'synthetic') record.warnings.push('Synthetic fixture: these values are not measurements of a real object.');
  assertRecord(record);
  return record;
}
function calibration(request, kind, image) {
  return {id: `cal-${request.id || crypto.randomUUID()}`.slice(0, 128), kind, verified: false, ...(image ? {image: {width: image.width, height: image.height, orientationNormalized: true}} : {})};
}
function runRequest(request) {
  plain(request, 'request');
  if (request.operation === 'validate-record') return validateRecord(request.record);
  const allowed = ['operation', 'source', 'id', 'createdAt', 'context', 'image', 'parameters', 'capture'];
  for (const key of Object.keys(request)) if (!allowed.includes(key)) throw new Error(`Unsupported request field: ${key}`);
  const p = plain(request.parameters || {}, 'parameters');
  let record;
  switch (request.operation) {
    case 'planar-size': {
      if (p.samePlaneConfirmed !== true) throw new Error('Planar measurement requires an explicit samePlaneConfirmed:true assertion; a detector box does not establish metric scale.');
      const image = checkedImage(request.image);
      if (!Array.isArray(p.referenceCorners) || p.referenceCorners.length !== 4) throw new Error('Four ordered reference rectangle corners are required.');
      const corners = p.referenceCorners.map(point => checkedPoint(point, image));
      const a = checkedPoint(p.a, image), b = checkedPoint(p.b, image);
      const c = planar.calibrateRectangle(corners, p.referenceWidthM, p.referenceHeightM);
      const measured = planar.measure(c, a, b);
      const assumptions = ['The reference is a rectangle with the supplied physical width and height.', 'Both selected endpoints lie in the same physical plane as the reference.', 'The four corners are ordered around the reference, with the first edge corresponding to its width.', 'Residual lens distortion and point-selection error are not quantified.'];
      record = createRecord(request, 'size', 'planar-reference', {lengthM: measured.length}, assumptions, {
        image: {...image, referenceCorners: corners, endpoints: [a, b]},
        inputs: {referenceWidthM: p.referenceWidthM, referenceHeightM: p.referenceHeightM},
        calibration: calibration(request, 'planar-reference', image)
      });
      if (measured.extrapolated) record.warnings.push('One or both endpoints lie outside the reference rectangle. Extrapolation can amplify error.');
      break;
    }
    case 'known-target-range': {
      if (p.frontoparallelConfirmed !== true) throw new Error('The known target segment must be confirmed parallel to the image plane.');
      const image = checkedImage(request.image);
      const a = checkedPoint(p.a, image), b = checkedPoint(p.b, image);
      const intrinsics = plain(p.intrinsics, 'intrinsics');
      const measured = core.knownTargetRange({a, b, knownLengthM: p.knownLengthM, intrinsics, imageWidth: image.width, imageHeight: image.height});
      record = createRecord(request, 'distance', 'known-target-intrinsics', {depthM: measured.depthM, slantRangeM: measured.slantRangeM}, measured.assumptions, {
        image: {...image, endpoints: [a, b]},
        inputs: {knownLengthM: p.knownLengthM, fx: intrinsics.fx, fy: intrinsics.fy, cx: intrinsics.cx, cy: intrinsics.cy, imageWidth: image.width, imageHeight: image.height},
        calibration: calibration(request, 'camera-intrinsics', image)
      });
      break;
    }
    case 'ground-distance': {
      const measured = core.groundRange(p);
      record = createRecord(request, 'distance', 'ground-height-angle', {horizontalM: measured.horizontalM, slantRangeM: measured.slantM}, measured.assumptions, {
        inputs: {cameraHeightM: p.cameraHeightM, depressionDeg: p.depressionDeg, heightUncertaintyM: p.heightUncertaintyM ?? 0, angleUncertaintyDeg: p.angleUncertaintyDeg ?? 0},
        calibration: calibration(request, 'ground-model'),
        uncertainty: {kind: 'bounded-input', intervals: {horizontalM: [measured.interval.horizontalLowM, measured.interval.horizontalHighM], slantRangeM: [measured.interval.slantLowM, measured.interval.slantHighM]}}
      });
      break;
    }
    case 'tracked-distance':
    case 'camera-distance':
    case 'box':
    case 'room': {
      const capture = core.validateCapture(request.capture);
      const pts = capture.points;
      let mode, method, values, assumptions;
      if (request.operation === 'box') {
        if (pts.length !== 4) throw new Error('A box capture requires exactly four points: origin, width endpoint, depth endpoint, height endpoint.');
        // The UI/native envelope is origin,width,depth,height. The math API is origin,x,y,z.
        const measured = core.boxFromEdges(pts[0], pts[1], pts[3], pts[2]);
        mode = 'box'; method = 'tracked-box-edges';
        values = {widthM: measured.widthM, heightM: measured.heightM, depthM: measured.depthM, volumeM3: measured.volumeM3}; assumptions = measured.assumptions;
      } else if (request.operation === 'room') {
        const measured = core.roomFromPoints(pts, {heightM: p.heightM});
        mode = 'room'; method = 'tracked-floor-polygon';
        values = {floorAreaM2: measured.floorAreaM2, perimeterM: measured.perimeterM, wallLengthsM: measured.wallLengthsM, heightM: measured.heightM, volumeM3: measured.volumeM3}; assumptions = measured.assumptions;
      } else {
        const camera = request.operation === 'camera-distance';
        if (pts.length !== (camera ? 1 : 2)) throw new Error(camera ? 'Camera distance requires exactly one target point.' : 'Point distance requires exactly two selected points.');
        mode = camera ? 'distance' : 'size'; method = camera ? 'tracked-camera-to-point' : 'tracked-point-to-point';
        values = camera ? {slantRangeM: core.distance3D(capture.cameraPosition, pts[0])} : {lengthM: core.distance3D(pts[0], pts[1])};
        assumptions = ['Points and camera position share one metric coordinate frame and capture session.', 'Normal tracking is required; tracking state does not establish physical accuracy.'];
      }
      record = createRecord(request, mode, method, values, assumptions, {capture, calibration: calibration(request, 'tracked-ar')});
      break;
    }
    default: throw new Error('Unsupported operation. Use planar-size, known-target-range, ground-distance, tracked-distance, camera-distance, box, room, or validate-record.');
  }
  assertRecord(record);
  return {record};
}

if (require.main === module) {
  let bytes = 0, chunks = [], ended = false;
  const fail = error => {
    if (ended) return;
    ended = true;
    process.stdout.write(JSON.stringify({ok: false, error: {code: 'INVALID_MEASUREMENT_INPUT', message: error.message}}) + '\n');
    process.exitCode = 1;
  };
  process.stdin.on('data', chunk => {
    if (ended) return;
    bytes += chunk.length;
    if (bytes > MAX_REQUEST_BYTES) { fail(new Error('Request exceeds the 1 MiB limit.')); process.stdin.destroy(); return; }
    chunks.push(chunk);
  });
  process.stdin.on('error', fail);
  process.stdin.on('end', () => {
    if (ended) return;
    try {
      const request = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const result = runRequest(request);
      ended = true;
      process.stdout.write(JSON.stringify({ok: true, result}) + '\n');
    } catch (error) { fail(error); }
  });
}
module.exports = {runRequest, MAX_REQUEST_BYTES};
