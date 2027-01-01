// Everything is loaded. Put back what this browser remembers, then show the project.
margins();hush();toggles()
if(kept.deck)deck(kept.deck)
tab(kept.tab||(narrow.matches?'bin':'clip'))
known().catch(()=>{}).then(refresh).then(async()=>{
  if(duration)await still();else video.hidden=true
  msg('Connected to the engine on this computer')
}).catch(tell)
if('serviceWorker' in navigator)navigator.serviceWorker.register('/sw.js')
