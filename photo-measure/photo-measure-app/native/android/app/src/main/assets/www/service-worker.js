/* Offline fallback for the local app; measurement records stay in the browser's own storage.
   Network first: an installed copy picks up app updates whenever the server is reachable and
   uses the cache only offline. CACHE is stamped by `node scripts/web_asset_hash.cjs --write`. */
const CACHE='photo-measure-web-af00747a5f0e635f';
const ASSETS=['./','./index.html','./app.css','./app.js','./icon.svg','./manifest.webmanifest','./core/measurement.js','./core/planar.js','./core/exif.js','./core/paper.js','./core/floor.js','./scan-viewer.js','./planar/index.html','./planar/styles.css','./planar/app.js'];
self.addEventListener('install',event=>event.waitUntil(caches.open(CACHE).then(cache=>cache.addAll(ASSETS.map(url=>new Request(url,{cache:'reload'})))).then(()=>self.skipWaiting())));
self.addEventListener('activate',event=>event.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(key=>key.startsWith('photo-measure-')&&key!==CACHE).map(key=>caches.delete(key)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',event=>{
  const request=event.request,url=new URL(request.url);
  if(request.method!=='GET'||url.origin!==self.location.origin)return;
  event.respondWith(fetch(request,{cache:'no-cache'}).then(response=>{
    if(response.ok&&response.type==='basic'){const copy=response.clone();event.waitUntil(caches.open(CACHE).then(cache=>cache.put(request,copy)).catch(()=>{}));}
    return response;
  }).catch(()=>caches.match(request,{ignoreSearch:true}).then(cached=>cached||Response.error())));
});
