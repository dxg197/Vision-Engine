/* Static local app cache; measurement records stay in the browser's own storage. */
const CACHE='photo-measure-0.2.0-spatial-capture';
const ASSETS=['./','./index.html','./app.css','./app.js','./icon.svg','./manifest.webmanifest','./core/measurement.js','./core/planar.js','./planar/index.html','./planar/styles.css','./planar/app.js'];
self.addEventListener('install',event=>event.waitUntil(caches.open(CACHE).then(cache=>cache.addAll(ASSETS)).then(()=>self.skipWaiting())));
self.addEventListener('activate',event=>event.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(key=>key.startsWith('photo-measure-')&&key!==CACHE).map(key=>caches.delete(key)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',event=>{const url=new URL(event.request.url);if(event.request.method!=='GET'||url.origin!==self.location.origin)return;event.respondWith(caches.match(event.request,{ignoreSearch:true}).then(cached=>cached||fetch(event.request)));});
