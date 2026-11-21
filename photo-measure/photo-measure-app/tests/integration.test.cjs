'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {spawnSync} = require('node:child_process');
const {validateRecord, assertRecord, localFingerprint} = require('../integrations/measurement-record.cjs');
const {runRequest} = require('../integrations/measurement-cli.cjs');
const {prepareLocalImport} = require('../integrations/diamond-adapter.cjs');
const {compareTolerance, attachDetection} = require('../integrations/vision-adapter.cjs');
const root = path.resolve(__dirname, '..');
const request = JSON.parse(fs.readFileSync(path.join(root, 'examples/vision-planar-request.json'), 'utf8'));
const clone = value => JSON.parse(JSON.stringify(value));
const base = () => runRequest(clone(request)).record;
const capture = points => ({schemaVersion: '1.0', sessionId: 'session-1', coordinateSystem: 'right-handed-y-up', units: 'm', tracking: 'normal', timestamp: '2026-11-21T12:00:00Z', points, cameraPosition: {x: 0, y: 1, z: 3}, source: 'synthetic'});

test('planar fixture computes 50 mm and remains explicitly synthetic', () => {
  const record = base();
  assert.equal(record.values.lengthM, 0.05);
  assert.equal(record.validationStatus, 'synthetic');
  assert.equal(record.calibration.verified, false);
  assertRecord(record);
});

test('all modes produce valid records through the actual shared geometry', () => {
  const fixtures = [
    {operation: 'known-target-range', image: {width: 1000, height: 800, orientationNormalized: true}, parameters: {a: {x: 450, y: 400}, b: {x: 550, y: 400}, knownLengthM: 0.2, intrinsics: {fx: 1000, fy: 1000, cx: 500, cy: 400, width: 1000, height: 800}, frontoparallelConfirmed: true}},
    {operation: 'ground-distance', parameters: {cameraHeightM: 1.5, depressionDeg: 45, heightUncertaintyM: 0.05, angleUncertaintyDeg: 2}},
    {operation: 'tracked-distance', capture: capture([{x: 0, y: 0, z: 0}, {x: 3, y: 4, z: 0}])},
    {operation: 'camera-distance', capture: capture([{x: 0, y: 1, z: 0}])},
    {operation: 'box', capture: capture([{x: 0, y: 0, z: 0}, {x: 2, y: 0, z: 0}, {x: 0, y: 0, z: 4}, {x: 0, y: 3, z: 0}])},
    {operation: 'room', capture: capture([{x: 0, y: 0, z: 0}, {x: 4, y: 0, z: 0}, {x: 4, y: 0, z: 3}, {x: 0, y: 0, z: 3}])},
    {operation: 'room', parameters: {heightM: 2.5}, capture: capture([{x: 0, y: 0, z: 0}, {x: 4, y: 0, z: 0}, {x: 4, y: 0, z: 3}, {x: 0, y: 0, z: 3}])}
  ];
  const records = fixtures.map(input => runRequest(input).record);
  records.forEach(assertRecord);
  assert.equal(records[0].values.depthM, 2);
  assert.ok(Math.abs(records[1].values.horizontalM - 1.5) < 1e-12);
  assert.equal(records[2].values.lengthM, 5);
  assert.equal(records[3].values.slantRangeM, 3);
  assert.equal(records[4].values.volumeM3, 24);
  assert.equal(records[4].values.widthM, 2);
  assert.equal(records[4].values.depthM, 4);
  assert.equal(records[4].values.heightM, 3);
  assert.equal(records[5].values.volumeM3, null);
  assert.equal(records[6].values.volumeM3, 30);
});

test('UI-style area, image, inputs, and native sanitized capture records validate', () => {
  const area = base();
  area.method = 'planar-polygon'; area.values = {areaM2: 0.005};
  delete area.image.endpoints;
  area.image.outline = clone(area.image.referenceCorners);
  assertRecord(area);
  const native = runRequest({operation: 'box', capture: {...capture([{x: 0, y: 0, z: 0}, {x: 2, y: 0, z: 0}, {x: 0, y: 0, z: 4}, {x: 0, y: 3, z: 0}]), source: 'arkit', mode: 'box', pointLabels: ['Origin', 'Width', 'Depth', 'Height']}}).record;
  assert.equal(native.source, 'arkit');
  assert.equal(native.validationStatus, 'unvalidated');
  assert.equal(native.capture.mode, undefined);
  assert.equal(native.context.sessionId, native.capture.sessionId);
  assertRecord(native);
});

test('schema rejects wrong units, nonfinite values, unrecognized fields, and unsupported versions', () => {
  for (const mutate of [
    r => {r.units = 'mm';}, r => {r.values.lengthM = Infinity;}, r => {r.values.lengthM = NaN;},
    r => {r.schemaVersion = '2.0';}, r => {r.status = 'pass';}, r => {r.values.detectorConfidence = 0.99;},
    r => {r.inputs.other = {nested: 'untrusted'};}, r => {r.validationStatus = 'field-validated';},
    r => {r.createdAt = 'yesterday';}, r => {r.context.businessId = 123;}
  ]) {
    const record = base(); mutate(record); assert.equal(validateRecord(record).valid, false);
  }
});

test('source dimensions and orientation are enforced for pixels and intrinsics', () => {
  for (const mutate of [
    r => {r.image.orientationNormalized = false;},
    r => {r.image.endpoints[0].x = 1201;},
    r => {r.calibration.image.width = 500;},
    r => {r.image.originalExifOrientation = 9;}
  ]) {const record = base(); mutate(record); assert.equal(validateRecord(record).valid, false);}
  const bad = clone(request); bad.image.orientationNormalized = false;
  assert.throws(() => runRequest(bad), /Normalize EXIF/);
  assert.throws(() => runRequest({operation: 'known-target-range', image: {width: 1000, height: 800, orientationNormalized: true}, parameters: {a: {x: 450, y: 400}, b: {x: 550, y: 400}, knownLengthM: .2, intrinsics: {fx: 1000, fy: 1000, cx: 500, cy: 400, width: 500, height: 400}, frontoparallelConfirmed: true}}), /exact image/);
});

test('an unscaled bounding box and missing coplanarity assertion cannot produce size', () => {
  const bad = clone(request); delete bad.parameters.samePlaneConfirmed;
  assert.throws(() => runRequest(bad), /samePlaneConfirmed/);
  assert.throws(() => runRequest({operation: 'planar-size', parameters: {bbox: [1, 2, 30, 40], detectorConfidence: .999}}), /metric scale/);
});

test('intervals must be ordered, finite, tied to quantities, and contain estimates', () => {
  for (const interval of [[.06, .07], [.06, .04], [0, Infinity], [-1, .1], [0]]) {
    const record = base(); record.uncertainty = {kind: 'bounded-input', intervals: {lengthM: interval}};
    assert.equal(validateRecord(record).valid, false);
  }
  const record = base(); record.uncertainty = {kind: 'bounded-input', intervals: {depthM: [0, 1]}};
  assert.equal(validateRecord(record).valid, false);
  record.uncertainty = {kind: 'bounded-input', intervals: {lengthM: [.04, .06]}, coverage: .95};
  assert.equal(validateRecord(record).valid, false);
});

test('unvalidated or synthetic sizes cannot become inspection pass/fail', () => {
  const decision = compareTolerance(base(), {quantity: 'lengthM', min: .04, max: .06});
  assert.equal(decision.comparison, 'unassessed');
  assert.equal(decision.inspectionDisposition, null);
  assert.equal(decision.reviewRequired, true);
  assert.ok(decision.reasons.includes('synthetic-source'));
});

test('self-asserted calibration flags cannot replace host validation evidence', () => {
  const record = base(); record.source = 'vision'; record.validationStatus = 'field-validated'; record.calibration.verified = true;
  record.uncertainty = {kind: 'empirical', intervals: {lengthM: [.049, .051]}, coverage: .95};
  const decision = compareTolerance(record, {quantity: 'lengthM', min: .04, max: .06});
  assert.equal(decision.comparison, 'unassessed');
  assert.ok(decision.reasons.includes('trusted-validation-evidence-missing-or-mismatched'));
});

test('trusted comparison handles inside, outside, and overlap while retaining review', () => {
  const record = base(); record.source = 'vision'; record.validationStatus = 'field-validated'; record.calibration.verified = true;
  record.uncertainty = {kind: 'empirical', intervals: {lengthM: [.049, .051]}, coverage: .95};
  const evidence = {recordFingerprint: localFingerprint(record), calibrationId: record.calibration.id, calibrationVerified: true, validationAccepted: true, validationStudyId: 'example-host-study'};
  for (const [min, max, expected] of [[.04, .06, 'within-interval'], [.06, .07, 'outside-interval'], [.05, .06, 'overlaps-limit']]) {
    const d = compareTolerance(record, {quantity: 'lengthM', min, max}, evidence);
    assert.equal(d.comparison, expected); assert.equal(d.inspectionDisposition, null); assert.equal(d.reviewRequired, true);
  }
  record.values.lengthM = .0501;
  assert.equal(compareTolerance(record, {quantity: 'lengthM', min: .04, max: .06}, evidence).comparison, 'unassessed');
});

test('Diamond import preserves scope and does not fabricate signed spatial results', () => {
  const record = base();
  const scope = {businessId: 'example-business', workspaceId: 'example-workspace', canImportMeasurements: true};
  const prepared = prepareLocalImport(record, scope);
  assert.equal(prepared.businessId, record.context.businessId);
  assert.equal(prepared.reviewRequired, true);
  assert.equal(prepared.record.schema, undefined); assert.equal(prepared.record.signature, undefined);
  assert.equal(prepared.trust, 'unsigned-consumer-estimate');
  record.values.lengthM = .1;
  assert.equal(prepared.record.values.lengthM, .05);
  assert.throws(() => prepareLocalImport(base(), {...scope, businessId: 'different-business'}), /mismatch/);
  assert.throws(() => prepareLocalImport(base(), {...scope, workspaceId: 'different-workspace'}), /mismatch/);
  assert.throws(() => prepareLocalImport(base(), {...scope, canImportMeasurements: false}), /not authorized/);
});

test('detector score remains separate from dimension validation', () => {
  const linked = attachDetection(base(), {modelId: 'example-segmentation-model', score: .99});
  assert.equal(linked.measurement.validationStatus, 'synthetic');
  assert.equal(linked.detection.scoreMeaning, 'detector-output-not-measurement-accuracy');
  assert.equal(linked.measurement.confidence, undefined);
  assert.equal(linked.reviewRequired, true);
});

test('captured records reject mixed sessions and cross-source relabeling', () => {
  const record = runRequest({operation: 'camera-distance', capture: capture([{x: 0, y: 1, z: 0}])}).record;
  record.context.sessionId = 'different-session'; assert.equal(validateRecord(record).valid, false);
  assert.throws(() => runRequest({operation: 'camera-distance', source: 'arkit', capture: capture([{x: 0, y: 1, z: 0}])}), /source must match/);
});

test('CLI executes outside project cwd and returns machine-readable rejection', () => {
  const cli = path.join(root, 'integrations/measurement-cli.cjs');
  const ok = spawnSync(process.execPath, [cli], {input: JSON.stringify(request), encoding: 'utf8', cwd: os.tmpdir()});
  assert.equal(ok.status, 0); assert.equal(JSON.parse(ok.stdout).result.record.values.lengthM, .05);
  const bad = spawnSync(process.execPath, [cli], {input: '{"operation":"anything"}', encoding: 'utf8', cwd: os.tmpdir()});
  assert.equal(bad.status, 1); assert.equal(JSON.parse(bad.stdout).ok, false);
});

test('Python stdlib caller invokes the bundled CLI end to end', () => {
  const binary = process.env.PHOTO_MEASURE_PYTHON || (process.platform === 'win32' ? 'py' : 'python3');
  const prefix = !process.env.PHOTO_MEASURE_PYTHON && process.platform === 'win32' ? ['-3'] : [];
  const python = spawnSync(binary, [...prefix, path.join(root, 'integrations/vision_bridge.py'), path.join(root, 'examples/vision-planar-request.json')], {encoding: 'utf8', cwd: os.tmpdir()});
  assert.equal(python.status, 0, python.stderr || python.stdout);
  assert.equal(JSON.parse(python.stdout).result.record.values.lengthM, .05);
});
