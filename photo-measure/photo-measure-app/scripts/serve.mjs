#!/usr/bin/env node
import http from 'node:http';
import path from 'node:path';
import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';

const root=await fs.realpath(path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../web'));
const port=Number(process.env.PHOTO_MEASURE_PORT||8080),host=process.env.PHOTO_MEASURE_HOST||'127.0.0.1';
if(!Number.isInteger(port)||port<1||port>65535)throw Error('PHOTO_MEASURE_PORT must be a port from 1 through 65535.');
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json','.webmanifest':'application/manifest+json','.svg':'image/svg+xml','.png':'image/png'};
const server=http.createServer(async(req,res)=>{
  if(!['GET','HEAD'].includes(req.method)){res.writeHead(405,{'Allow':'GET, HEAD'}).end('Read-only application server.');return;}
  try{
    const url=new URL(req.url,'http://localhost'),requested=decodeURIComponent(url.pathname);
    let local=path.resolve(root,'.'+requested);
    if(local!==root&&!local.startsWith(root+path.sep)){res.writeHead(403).end();return;}
    let stat=await fs.stat(local);if(stat.isDirectory()){local=path.join(local,'index.html');stat=await fs.stat(local);}
    const real=await fs.realpath(local);if(!real.startsWith(root+path.sep)||!stat.isFile()){res.writeHead(403).end();return;}
    res.writeHead(200,{'Content-Type':types[path.extname(local)]||'application/octet-stream','Content-Length':stat.size,'Cache-Control':'no-cache','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer'});
    if(req.method==='HEAD')res.end();else res.end(await fs.readFile(local));
  }catch{res.writeHead(404,{'Content-Type':'text/plain'}).end('File not found.');}
});
server.listen(port,host,()=>console.log(`Photo Measure: http://${host}:${port}/\nPress Ctrl+C to stop.`));
