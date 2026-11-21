'use strict';
const {assertRecord, localFingerprint} = require('./measurement-record.cjs');

/**
 * Prepare an attachment for an EXPLICIT local import into an already authorized host.
 * No network calls, new pairing, capability changes, or signed inspection records.
 * `activeScope` must come from the host's trusted current session, never from this file.
 */
function prepareLocalImport(record, activeScope) {
  assertRecord(record);
  if (!activeScope || typeof activeScope !== 'object') throw new Error('The host must supply its active authorized scope.');
  for (const key of ['businessId', 'workspaceId']) {
    if (typeof activeScope[key] !== 'string' || !activeScope[key].trim()) throw new Error(`The host must supply activeScope.${key}.`);
    if (record.context[key] !== activeScope[key]) throw new Error(`${key} mismatch or missing: bind this record to the intended scope before export.`);
  }
  if (activeScope.canImportMeasurements !== true) throw new Error('The active host scope has not authorized measurement import.');
  // Clone before returning so a caller cannot later change the checked source object.
  const snapshot = JSON.parse(JSON.stringify(record));
  return {
    attachmentType: 'diamond-photo-measure/1.0',
    contentType: 'application/vnd.diamond.photo-measure+json',
    businessId: activeScope.businessId,
    workspaceId: activeScope.workspaceId,
    record: snapshot,
    fingerprint: localFingerprint(snapshot),
    reviewRequired: true,
    trust: 'unsigned-consumer-estimate'
  };
}

module.exports = {prepareLocalImport};
