#!/usr/bin/env node
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const checks=[['--check','web/app.js'],['--check','web/planar/app.js'],['--check','web/service-worker.js'],['tests/core.test.cjs'],['tests/paper.test.cjs'],['tests/paper-tap.test.cjs'],['tests/floor.test.cjs'],['tests/corner-sigma.test.cjs'],['tests/scan-viewer.test.cjs'],['tests/integration.test.cjs'],['tests/service-worker.test.cjs'],['tests/package.test.cjs']];
for(const args of checks){console.log('\n'+args.join(' '));const r=spawnSync(process.execPath,args,{cwd:root,stdio:'inherit'});if(r.status!==0)process.exit(r.status||1);}
console.log('\nAll executable checks passed. Native SDK builds and physical device accuracy are separate release gates.');
