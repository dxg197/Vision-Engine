'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const root=path.resolve(__dirname,'..'),web=path.join(root,'web');
const walk=p=>fs.readdirSync(p,{withFileTypes:true}).flatMap(e=>e.isDirectory()?walk(path.join(p,e.name)):[path.join(p,e.name)]);
let count=0;
for(const filename of walk(web).filter(f=>f.endsWith('.html'))){const text=fs.readFileSync(filename,'utf8');for(const match of text.matchAll(/(?:src|href)="([^"#]+)"/g)){const ref=match[1];if(/^(data:|https?:|mailto:)/.test(ref))continue;const target=path.resolve(path.dirname(filename),ref.split('?')[0]);assert.ok(target.startsWith(web),`Runtime reference leaves web root: ${ref}`);assert.ok(fs.existsSync(target),`Missing runtime file ${target}`);count++;}}
for(const relative of ['native/ios/PhotoMeasure/Resources/www','native/android/app/src/main/assets/www']){const dest=path.join(root,relative);assert.ok(fs.existsSync(path.join(dest,'index.html')),'Run python3 scripts/sync_native_assets.py before packaging.');for(const filename of walk(web)){const rel=path.relative(web,filename),copy=path.join(dest,rel);assert.ok(fs.existsSync(copy),`Native asset missing: ${copy}`);assert.equal(fs.readFileSync(copy).compare(fs.readFileSync(filename)),0,`Native asset is stale: ${copy}`);}}
const names=walk(web);for(const file of names.filter(f=>f.endsWith('.js'))){const text=fs.readFileSync(file,'utf8');assert.ok(!/\b(?:sk-proj-|ghp_)[A-Za-z0-9_-]{12,}/.test(text),`Possible credential in ${file}`);}
console.log(`PASS ${count} local HTML asset references and exact native asset parity`);
