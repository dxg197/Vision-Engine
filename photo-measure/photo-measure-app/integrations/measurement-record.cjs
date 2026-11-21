'use strict';
/** Dependency-free semantic validator for measurement.schema.json. Not a signature verifier. */
const crypto = require('node:crypto');
const SCALAR_KEYS = Object.freeze(['lengthM', 'widthM', 'heightM', 'depthM', 'slantRangeM', 'horizontalM', 'areaM2', 'floorAreaM2', 'perimeterM', 'volumeM3']);
const VALUE_KEYS = Object.freeze([...SCALAR_KEYS, 'wallLengthsM']);
const CONTEXT_KEYS = Object.freeze(['businessId', 'workspaceId', 'itemId', 'inspectionId', 'sessionId', 'deviceId']);
const TOP_KEYS = ['schemaVersion', 'id', 'createdAt', 'mode', 'method', 'source', 'units', 'values', 'assumptions', 'warnings', 'validationStatus', 'context', 'image', 'calibration', 'uncertainty', 'capture', 'inputs'];
const INPUT_KEYS = ['knownLengthM', 'fx', 'fy', 'cx', 'cy', 'imageWidth', 'imageHeight', 'cameraHeightM', 'depressionDeg', 'heightUncertaintyM', 'angleUncertaintyDeg', 'referenceWidthM', 'referenceHeightM'];
const REQUIRED_KEYS = TOP_KEYS.slice(0, 12);
const isObject = x => x !== null && typeof x === 'object' && !Array.isArray(x) && (Object.getPrototypeOf(x) === Object.prototype || Object.getPrototypeOf(x) === null);
const quantity = x => typeof x === 'number' && Number.isFinite(x) && x >= 0;
const text = (x, max = 128) => typeof x === 'string' && x.trim().length > 0 && x.length <= max && !/[\u0000-\u001f]/.test(x);
const has = (o, key) => Object.prototype.hasOwnProperty.call(o, key);

function validateRecord(record) {
  const errors = [];
  const problem = (path, message) => errors.push(`${path}: ${message}`);
  function keys(object, allowed, path) {
    for (const key of Object.keys(object)) if (!allowed.includes(key)) problem(`${path}.${key}`, 'unknown field');
  }
  function imageCheck(image, path, extended) {
    if (!isObject(image)) { problem(path, 'must be an object'); return; }
    keys(image, ['width', 'height', 'orientationNormalized', ...(extended ? ['originalExifOrientation', 'sha256', 'referenceCorners', 'endpoints', 'outline'] : [])], path);
    for (const dim of ['width', 'height']) if (!Number.isInteger(image[dim]) || image[dim] < 1 || image[dim] > 100000) problem(`${path}.${dim}`, 'must be an integer between 1 and 100000 pixels');
    if (image.orientationNormalized !== true) problem(`${path}.orientationNormalized`, 'must be true; normalize EXIF orientation and all coordinates first');
    if (has(image, 'originalExifOrientation') && (!Number.isInteger(image.originalExifOrientation) || image.originalExifOrientation < 1 || image.originalExifOrientation > 8)) problem(`${path}.originalExifOrientation`, 'must be an integer 1 through 8');
    if (has(image, 'sha256') && (typeof image.sha256 !== 'string' || !/^sha256:[0-9a-f]{64}$/.test(image.sha256))) problem(`${path}.sha256`, 'must be sha256:<64 lowercase hex digits>');
    for (const [field, count] of [['referenceCorners', 4], ['endpoints', 2], ['outline', null]]) {
      if (!has(image, field)) continue;
      if (!Array.isArray(image[field]) || (count === null ? image[field].length < 3 || image[field].length > 1000 : image[field].length !== count)) { problem(`${path}.${field}`, count === null ? 'must contain 3–1000 points' : `must contain ${count} points`); continue; }
      image[field].forEach((p, i) => {
        const at = `${path}.${field}[${i}]`;
        if (!isObject(p)) { problem(at, 'must be an {x,y} object'); return; }
        keys(p, ['x', 'y'], at);
        if (!quantity(p.x) || p.x > image.width || !quantity(p.y) || p.y > image.height) problem(at, 'point must lie within the declared measurement-raster pixel dimensions');
      });
    }
  }
  if (!isObject(record)) return {valid: false, errors: ['record: must be an object']};
  keys(record, TOP_KEYS, 'record');
  for (const key of REQUIRED_KEYS) if (!has(record, key)) problem(`record.${key}`, 'required');
  if (record.schemaVersion !== '1.0') problem('record.schemaVersion', 'expected 1.0');
  if (!text(record.id)) problem('record.id', 'must be a nonempty identifier of at most 128 characters');
  const datePattern = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$/;
  if (typeof record.createdAt !== 'string' || record.createdAt.length > 40 || !datePattern.test(record.createdAt) || !Number.isFinite(Date.parse(record.createdAt))) problem('record.createdAt', 'must be an ISO date-time with timezone');
  if (!['size', 'distance', 'box', 'room'].includes(record.mode)) problem('record.mode', 'unsupported mode');
  if (!text(record.method, 100)) problem('record.method', 'must be a nonempty string of at most 100 characters');
  if (!['manual', 'synthetic', 'arkit', 'arcore', 'vision'].includes(record.source)) problem('record.source', 'unsupported source');
  if (record.units !== 'm') problem('record.units', 'must be m; area and volume use m² and m³ as indicated by their names');
  if (!['unvalidated', 'synthetic', 'field-validated'].includes(record.validationStatus)) problem('record.validationStatus', 'unsupported status');
  if (record.source === 'synthetic' && record.validationStatus !== 'synthetic') problem('record.validationStatus', 'synthetic source must retain synthetic status');
  for (const name of ['assumptions', 'warnings']) {
    if (!Array.isArray(record[name]) || record[name].length > 100 || record[name].some(s => !text(s, 2000))) problem(`record.${name}`, 'must be an array of up to 100 nonempty strings, each at most 2000 characters');
  }
  if (!isObject(record.context)) problem('record.context', 'must be an object');
  else {
    keys(record.context, CONTEXT_KEYS, 'record.context');
    for (const [key, value] of Object.entries(record.context)) if (!text(value)) problem(`record.context.${key}`, 'must be a nonempty identifier of at most 128 characters');
  }
  if (!isObject(record.values) || !Object.keys(record.values).length) problem('record.values', 'must be a nonempty object');
  else {
    keys(record.values, VALUE_KEYS, 'record.values');
    for (const [key, value] of Object.entries(record.values)) {
      if (key === 'wallLengthsM') {
        if (!Array.isArray(value) || value.length < 3 || value.length > 1000 || value.some(n => !quantity(n))) problem(`record.values.${key}`, 'must contain 3–1000 nonnegative finite lengths');
      } else if (!(value === null && ['heightM', 'volumeM3'].includes(key) && record.mode !== 'box') && !quantity(value)) problem(`record.values.${key}`, 'must be a nonnegative finite number');
    }
    const required = {size: [], distance: [], box: ['widthM', 'heightM', 'depthM', 'volumeM3'], room: ['floorAreaM2', 'perimeterM', 'wallLengthsM']}[record.mode] || [];
    for (const key of required) if (!has(record.values, key)) problem(`record.values.${key}`, `required for ${record.mode}`);
    if (record.mode === 'distance' && !['slantRangeM', 'horizontalM', 'depthM'].some(k => has(record.values, k))) problem('record.values', 'distance needs slantRangeM, horizontalM, or depthM');
    if (record.mode === 'size' && !['lengthM', 'areaM2'].some(k => has(record.values, k))) problem('record.values', 'size needs lengthM or areaM2');
  }
  if (has(record, 'image')) imageCheck(record.image, 'record.image', true);
  if (has(record, 'inputs')) {
    if (!isObject(record.inputs)) problem('record.inputs', 'must be an object');
    else {
      keys(record.inputs, INPUT_KEYS, 'record.inputs');
      for (const [key, value] of Object.entries(record.inputs)) {
        if (typeof value !== 'number' || !Number.isFinite(value)) problem(`record.inputs.${key}`, 'must be a finite number');
        if (['imageWidth', 'imageHeight'].includes(key) && (!Number.isInteger(value) || value < 1 || value > 100000)) problem(`record.inputs.${key}`, 'must be an integer between 1 and 100000');
      }
      if (record.image) {
        for (const [input, dim] of [['imageWidth', 'width'], ['imageHeight', 'height']]) if (has(record.inputs, input) && record.inputs[input] !== record.image[dim]) problem(`record.inputs.${input}`, 'must match record.image');
      }
    }
  }
  if (has(record, 'capture')) {
    const c = record.capture;
    if (!isObject(c)) problem('record.capture', 'must be an object');
    else {
      keys(c, ['schemaVersion', 'sessionId', 'coordinateSystem', 'units', 'tracking', 'timestamp', 'points', 'cameraPosition', 'source', 'normal'], 'record.capture');
      if (isObject(c.cameraPosition)) keys(c.cameraPosition, ['x', 'y', 'z'], 'record.capture.cameraPosition');
      if (isObject(c.normal)) keys(c.normal, ['x', 'y', 'z'], 'record.capture.normal');
      if (Array.isArray(c.points)) c.points.forEach((p, i) => {
        if (isObject(p)) keys(p, ['x', 'y', 'z', 'normal', 'timestamp', 'sessionId', 'tracking'], `record.capture.points[${i}]`);
        if (isObject(p?.normal)) keys(p.normal, ['x', 'y', 'z'], `record.capture.points[${i}].normal`);
      });
      try { require('../web/core/measurement.js').validateCapture(c); }
      catch (error) { problem('record.capture', error.message); }
      if (record.source !== c.source) problem('record.capture.source', 'must match record.source');
      if (isObject(record.context) && record.context.sessionId !== c.sessionId) problem('record.context.sessionId', 'must match record.capture.sessionId');
    }
  }
  if (has(record, 'calibration')) {
    const c = record.calibration;
    if (!isObject(c)) problem('record.calibration', 'must be an object');
    else {
      keys(c, ['id', 'kind', 'verified', 'image'], 'record.calibration');
      if (!text(c.id)) problem('record.calibration.id', 'must be a nonempty identifier');
      if (!['planar-reference', 'camera-intrinsics', 'ground-model', 'tracked-ar'].includes(c.kind)) problem('record.calibration.kind', 'unsupported kind');
      if (typeof c.verified !== 'boolean') problem('record.calibration.verified', 'must be boolean');
      if (has(c, 'image')) imageCheck(c.image, 'record.calibration.image', false);
      if (record.image && c.image && (record.image.width !== c.image.width || record.image.height !== c.image.height)) problem('record.calibration.image', 'dimensions must match record.image exactly');
    }
  }
  if (has(record, 'uncertainty')) {
    const u = record.uncertainty;
    if (!isObject(u)) problem('record.uncertainty', 'must be an object');
    else {
      keys(u, ['kind', 'intervals', 'coverage'], 'record.uncertainty');
      if (!['bounded-input', 'empirical'].includes(u.kind)) problem('record.uncertainty.kind', 'unsupported kind');
      if (has(u, 'coverage') && (typeof u.coverage !== 'number' || !Number.isFinite(u.coverage) || u.coverage <= 0 || u.coverage > 1)) problem('record.uncertainty.coverage', 'must be greater than 0 and at most 1');
      if (u.kind === 'bounded-input' && has(u, 'coverage')) problem('record.uncertainty.coverage', 'bounded-input intervals are not statistical confidence intervals');
      if (!isObject(u.intervals) || !Object.keys(u.intervals).length) problem('record.uncertainty.intervals', 'must be a nonempty object');
      else {
        keys(u.intervals, SCALAR_KEYS, 'record.uncertainty.intervals');
        for (const [key, bounds] of Object.entries(u.intervals)) {
          const at = `record.uncertainty.intervals.${key}`;
          if (!Array.isArray(bounds) || bounds.length !== 2 || !bounds.every(quantity) || bounds[0] > bounds[1]) { problem(at, 'must be [low,high] with finite 0 ≤ low ≤ high'); continue; }
          if (!isObject(record.values) || !quantity(record.values[key])) problem(at, 'must refer to a recorded scalar quantity');
          else if (record.values[key] < bounds[0] || record.values[key] > bounds[1]) problem(at, 'must contain the recorded estimate');
        }
      }
    }
  }
  return {valid: errors.length === 0, errors};
}

function assertRecord(record) {
  const check = validateRecord(record);
  if (!check.valid) throw new Error(check.errors.join('; '));
  return record;
}

/** Stable local attachment fingerprint only. Deliberately NOT RFC 8785 or a digital signature. */
function localFingerprint(record) {
  assertRecord(record);
  function sorted(value) {
    if (Array.isArray(value)) return value.map(sorted);
    if (!isObject(value)) return value;
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, sorted(value[key])]));
  }
  return 'sha256:' + crypto.createHash('sha256').update(JSON.stringify(sorted(record)), 'utf8').digest('hex');
}

module.exports = {validateRecord, assertRecord, localFingerprint, SCALAR_KEYS, VALUE_KEYS, CONTEXT_KEYS, INPUT_KEYS};
