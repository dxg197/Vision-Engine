'use strict';
// Content hash of every shipped web asset except the service worker itself.
// The service worker's CACHE name must end in this hash, so any asset change
// produces a new cache name (checked by tests/service-worker.test.cjs).
//   node scripts/web_asset_hash.cjs          print the hash
//   node scripts/web_asset_hash.cjs --write  stamp it into web/service-worker.js
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');

const web = path.resolve(__dirname, '../web');
const worker = path.join(web, 'service-worker.js');
const CACHE_LINE = /^const CACHE='photo-measure-web-([0-9a-f]{16})';$/m;

function walk(dir) {
  return fs.readdirSync(dir, {withFileTypes: true}).flatMap(e => e.isDirectory() ? walk(path.join(dir, e.name)) : [path.join(dir, e.name)]);
}
function webAssetHash() {
  const hash = crypto.createHash('sha256');
  const files = walk(web).filter(f => f !== worker && path.basename(f) !== '.DS_Store')
    .map(f => path.relative(web, f).split(path.sep).join('/')).sort();
  for (const rel of files) hash.update(rel + '\0').update(fs.readFileSync(path.join(web, rel))).update('\0');
  return hash.digest('hex').slice(0, 16);
}
function stampedHash() {
  const match = CACHE_LINE.exec(fs.readFileSync(worker, 'utf8'));
  return match ? match[1] : null;
}
module.exports = {webAssetHash, stampedHash};

if (require.main === module) {
  const hash = webAssetHash();
  if (process.argv.includes('--write')) {
    const text = fs.readFileSync(worker, 'utf8');
    if (!CACHE_LINE.test(text)) throw new Error('service-worker.js has no CACHE line to stamp.');
    fs.writeFileSync(worker, text.replace(CACHE_LINE, `const CACHE='photo-measure-web-${hash}';`));
  }
  console.log(hash);
}
