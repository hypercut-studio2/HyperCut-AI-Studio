// The page opens without a network. What the engine answers is never kept.
const kept='hypercut-19',files=['/','/studio.css','/app.js','/timeline.js','/panels.js','/project.js','/review.js','/curves.js','/fine.js','/designs.js','/effects.js','/cutouts.js','/team.js','/start.js','/icon.svg']
self.addEventListener('install',e=>e.waitUntil(caches.open(kept).then(c=>c.addAll(files)).then(()=>self.skipWaiting())))
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(n=>n!==kept).map(n=>caches.delete(n))))))
self.addEventListener('fetch',e=>{if(files.includes(new URL(e.request.url).pathname))e.respondWith(fetch(e.request).catch(()=>caches.match(e.request)))})
