'use strict';
const {assertRecord, localFingerprint, SCALAR_KEYS} = require('./measurement-record.cjs');

/**
 * Pure comparison aid. It never returns an inspection pass/fail or changes inventory.
 * Evidence MUST be looked up by the host in a trusted calibration/validation registry.
 * Supplying evidence from the imported measurement JSON is not an authorization boundary.
 */
function compareTolerance(record, policy, trustedEvidence) {
  assertRecord(record);
  if (!policy || !SCALAR_KEYS.includes(policy.quantity)) throw new Error('Policy must name a supported scalar quantity.');
  if (typeof policy.min !== 'number' || !Number.isFinite(policy.min) || typeof policy.max !== 'number' || !Number.isFinite(policy.max) || policy.min < 0 || policy.max < policy.min) throw new Error('Policy must provide finite 0 ≤ min ≤ max, in the quantity’s SI units.');
  const result = {
    comparison: 'unassessed', reviewRequired: true, inspectionDisposition: null,
    quantity: policy.quantity, acceptedInterval: [policy.min, policy.max], reasons: []
  };
  const interval = record.uncertainty?.intervals?.[policy.quantity];
  if (record.source === 'synthetic') result.reasons.push('synthetic-source');
  if (record.validationStatus !== 'field-validated') result.reasons.push('measurement-not-field-validated');
  if (!record.calibration?.verified) result.reasons.push('calibration-not-verified');
  if (!interval) result.reasons.push('measurement-interval-missing');
  const e = trustedEvidence;
  if (!e || e.recordFingerprint !== localFingerprint(record) || e.calibrationId !== record.calibration?.id || e.calibrationVerified !== true || e.validationAccepted !== true || typeof e.validationStudyId !== 'string' || !e.validationStudyId.trim()) result.reasons.push('trusted-validation-evidence-missing-or-mismatched');
  if (e?.excludedEffects?.length) result.reasons.push('validation-excludes-relevant-effects');
  if (result.reasons.length) return result;
  result.measurementInterval = [...interval];
  if (interval[0] >= policy.min && interval[1] <= policy.max) result.comparison = 'within-interval';
  else if (interval[1] < policy.min || interval[0] > policy.max) result.comparison = 'outside-interval';
  else result.comparison = 'overlaps-limit';
  result.reasons.push('operator-review-required');
  return result;
}

/** Keep detector scores separate from metric results. Bboxes do not create metric scale. */
function attachDetection(record, detection) {
  assertRecord(record);
  if (!detection || typeof detection.modelId !== 'string' || !detection.modelId.trim() || detection.modelId.length > 128) throw new Error('A detector model ID is required.');
  if (typeof detection.score !== 'number' || !Number.isFinite(detection.score) || detection.score < 0 || detection.score > 1) throw new Error('Detector score must be between 0 and 1.');
  return {
    measurement: JSON.parse(JSON.stringify(record)),
    detection: {modelId: detection.modelId, score: detection.score, scoreMeaning: 'detector-output-not-measurement-accuracy'},
    reviewRequired: true
  };
}

module.exports = {compareTolerance, attachDetection};
