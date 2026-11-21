'use strict';
// Installed copies only drop their old cache when the cache name changes, so
// the name must track the web assets' content.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {webAssetHash, stampedHash} = require('../scripts/web_asset_hash.cjs');

const stamped = stampedHash();
assert.ok(stamped, 'web/service-worker.js must declare CACHE as photo-measure-web-<16 hex digits>.');
assert.equal(stamped, webAssetHash(), 'Web assets changed without a new service-worker cache name. Run: node scripts/web_asset_hash.cjs --write');
const worker = fs.readFileSync(path.join(__dirname, '../web/service-worker.js'), 'utf8');
const assets = JSON.parse(/const ASSETS=(\[[^\]]*\])/.exec(worker)[1].replace(/'/g, '"'));
for (const asset of assets.filter(a => a !== './')) assert.ok(fs.existsSync(path.join(__dirname, '../web', asset)), `Precached asset missing: ${asset}`);
assert.match(worker, /respondWith\(fetch\(/, 'The service worker must try the network before the cache.');
console.log(`PASS service-worker cache name tracks web assets (${stamped})`);
