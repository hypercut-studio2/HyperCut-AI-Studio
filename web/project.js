// Files, exports, checks, versions, history, the plan and the memory of the project.

// ---------------------------------------------------------------- media library

let files={},seenFiles=''
const SOUND=/\.(wav|flac|mp3|ogg|m4a|aac)$/i,WORKING=/^(review-|splice-|monitor\.png$)/
const amount=n=>n>1e9?(n/1e9).toFixed(1)+' GB':n>1e6?(n/1e6).toFixed(1)+' MB':Math.max(1,Math.round(n/1e3))+' KB'
async function library(force){
  const data=await api('/library?details=true'),text=JSON.stringify([data,p&&Object.values(p.assets).map(a=>a.path)])
  files=data
  if(text!==seenFiles||force){seenFiles=text;media.forEach((r,k)=>{if(r.failed)media.delete(k)});shelf()}
  else for(const f of data.assets)card(f.name)
}
function shelf(){
  const box=$('library');box.replaceChildren()
  const here=new Set(files.assets.map(f=>f.name)),lost=p?Object.keys(p.assets).filter(k=>p.assets[k].path.startsWith('assets/')&&!here.has(fileOf(k))):[]
  for(const k of lost){ // A film cannot be made with files that are gone, so this comes first
    const d=node('div','',box,'missing');node('b','Missing: '+fileOf(k),d)
    const s=node('select','',d);s.setAttribute('aria-label','File to use instead of '+fileOf(k));s.add(new Option('Choose the file that replaces it',''))
    for(const f of files.assets)s.add(new Option(f.name,f.name));s.onchange=()=>s.value&&run([{command:'RELINK',args:[k,s.value]}])
  }
  for(const f of files.assets){
    const d=node('div','',box,'asset');d.dataset.file=f.name;d.draggable=true;d.title=f.name
    node('div','',d,'thumb');const t=node('div','',d);node('b',f.name,t);node('small',amount(f.bytes),t)
    iconButton('plus','Add '+f.name+' to the film',d,()=>addFile(f.name))
    d.ondragstart=e=>{const x=media.get(f.name)?.facts;carried={name:f.name,sound:SOUND.test(f.name),seconds:x?.still?5:x?.duration};e.dataTransfer.setData('text/plain',f.name);e.dataTransfer.effectAllowed='copy'}
    d.ondragend=()=>{carried=null;clear()}
    if(/\.(json|vtt|srt|ass|cube)$/i.test(f.name))icon('text',d.firstChild);else{watcher.observe(d);card(f.name)}
  }
  if(!files.assets.length)node('p','Nothing here yet. Drop files anywhere on this page.',box,'nothing')
  const some_=files.assets.length>0 // The next step is always in the middle of the empty page
  $('askTeam').hidden=!some_;$('demo').hidden=some_;$('firstImport').classList.toggle('primary',!some_);$('emptyTitle').textContent=some_?'Your files are here':'Start your film'
  $('emptyText').textContent=some_?'Drag them into the timeline, or let seven helpers make a first film.':'Drop videos, pictures or music here.'
  if(crewBox?.isConnected)crewFiles()
  if(files.fonts.length)node('small',files.fonts.length+' of your own '+(files.fonts.length>1?'fonts':'font')+' in this project',box)
}
const watcher=new IntersectionObserver(rows=>{for(const r of rows)if(r.isIntersecting)factsOf(r.target.dataset.file)},{root:null})
function card(name){
  const d=document.querySelector(`.asset[data-file="${CSS.escape(name)}"]`),x=media.get(name);if(!d)return
  const used=p?Object.values(p.clips).filter(c=>fileOf(c.asset)===name).length:0,f=x?.facts,note=used?used>1?', used '+used+' times':', used':''
  d.querySelector('small').textContent=(x?.failed?'Cannot be read':!f?'Looking…':f.still?`Picture ${f.width} × ${f.height}`:(f.width?'Film ':'Sound ')+clock(f.duration))+note
  const t=d.querySelector('.thumb');if(!f||t.dataset.done||f.tiles&&!x.image)return // Its picture is still on the way
  t.dataset.done='1'
  if(!x.image){ // Sound shows its shape
    if(!f.peaks)return void icon('x',t)
    const c=node('canvas','',t),v=f.peaks.values;c.width=152;c.height=86;const g=c.getContext('2d');g.fillStyle='#5fbf98';c.className='wave'
    for(let i=0;i<38;i++){const top=Math.max(0,...v.slice(Math.floor(i*v.length/38),Math.floor((i+1)*v.length/38)+1)),y=Math.max(2,(top/255)**.7*74);g.fillRect(i*4,43-y/2,2.4,y)}
    return
  }
  t.style.backgroundImage=`url("${x.image.src}")`;t.style.backgroundSize=`${76*f.tiles}px 100%`
  const show=n=>{t.style.backgroundPosition=`${-76*n}px 0`}
  t.onpointermove=e=>show(Math.min(f.tiles-1,Math.floor(e.offsetX/t.clientWidth*f.tiles)));t.onpointerleave=()=>show(0) // Skim through the film
}
async function addFile(name,spot){
  if(/\.json$/i.test(name))return run([{command:'LOTTIE',args:['add',name,'ON','T1','AT',onGrid(spot?.at??here()),'AS',unused(name.replace(/\.\w+$/,''),p.clips)]}])
  if(/\.(vtt|srt|ass)$/i.test(name))return run([{command:'CAPTIONS',args:['import',name,'PREFIX',unused(name.replace(/\.\w+$/,''),p.clips)]}])
  if(/\.cube$/i.test(name))return msg('This is a look. Use it in the panel Colour')
  const cmds=[],row=factsOf(name);while(!row.facts&&!row.failed){msg('Reading '+name);await wait(150)}
  if(row.failed)return tell(Error(name+' cannot be read. '+row.failed))
  const f=row.facts,sound=!f.width
  let id=Object.keys(p.assets).find(k=>fileOf(k)===name)
  if(!id){id=unused(name.replace(/\.\w+$/,''),p.assets);cmds.push({command:'IMPORT',args:[name,'AS',id]})}
  let track=spot?.track&&isSound(spot.track)===sound?spot.track:sound?Object.keys(p.tracks).find(isSound):mainRow()
  if(!track){track=sound?'A1':'V1';cmds.push({command:'TRACK',args:['add',sound?'audio':'video',track]})}
  // The first film decides the shape of the canvas, as long as nobody has chosen another one than the usual
  if(!sound&&!Object.keys(p.clips).length&&!p.brief&&p.width/p.height>1.7&&Math.abs(f.width/f.height-p.width/p.height)>.01&&f.width<=4096&&f.height<=4096)
    cmds.push({command:'PROJECT',args:['resize',`${2*Math.round(f.width/2)}x${2*Math.round(f.height/2)}`]})
  const end=Math.max(0,...Object.values(p.clips).filter(c=>c.track===track).map(c=>c.at+c.dur)),clip=unused(id,p.clips)
  cmds.push({command:'CLIP',args:['add',id,'ON',track,'AT',onGrid(spot?.at??end),'AS',clip,...(spot?.insert?['INSERT','all']:[])]})
  const r=await run(cmds,revision);if(r)choose(clip)
  return r
}
function send(file,name,progress){ // Like api(), but it can say how far the upload is
  return new Promise((done,fail)=>{
    const x=new XMLHttpRequest(),body=new FormData();body.append('file',file,name);x.open('POST','/upload')
    x.upload.onprogress=e=>e.lengthComputable&&progress(e.loaded/e.total)
    x.onload=()=>{let d={};try{d=JSON.parse(x.responseText)}catch{};x.status<300?done(d):fail(Object.assign(Error(typeof d.detail==='string'?d.detail:'The upload failed'),{status:x.status}))}
    x.onerror=()=>fail(Error('The connection broke while sending '+name));x.send(body)
  })
}
async function take(list,spot){ // Files from the computer go into the project, and into the film when dropped there
  busy++
  try{
    for(const [i,file] of list.entries()){
      const base=file.name.replace(/[^\p{L}\p{N}_ .()-]+/gu,'-'),dot=base.lastIndexOf('.');let name=base
      if(files.assets?.some(f=>f.name===name&&f.bytes===file.size)){msg(name+' is here already');if(spot)await addFile(name,spot);continue}
      for(let n=2;;n++)try{await send(file,name,k=>msg(`Importing ${name}, ${Math.round(k*100)}%`+(list.length>1?` (${i+1} of ${list.length})`:'')));break}
      catch(e){if(e.status!==409||n>50)throw e;name=base.slice(0,dot)+' ('+n+')'+base.slice(dot)}
      await library();msg('Imported '+name)
      if(spot)await addFile(name,spot)
    }
  }catch(e){tell(e)}finally{busy--}
}
$('import').onclick=$('firstImport').onclick=()=>$('file').click()
$('file').onchange=async e=>{const list=[...e.target.files];e.target.value='';await take(list)}
$('addText').onclick=async()=>{
  const row=Object.keys(p.tracks).find(k=>p.tracks[k].type==='text'),k=unused('title',p.clips),cmds=row?[]:[{command:'TRACK',args:['add','text','T1']}]
  const r=await run([...cmds,{command:'TEXT',args:['add','Your text','ON',row||'T1','AT','f:'+seek.value,'DUR','3','AS',k,'SIZE',String(Math.round(p.height/9)),'ANIM_IN','fade']}],revision)
  if(r){choose(k);tab('clip',true);$('words')?.select()}
}

$('captions').onclick=async()=>{ // From the chosen clips, or from the main row
  const speaks=k=>{const c=p.clips[k];return c.kind==='clip'&&p.assets[c.asset].audio&&!c.mute&&!c.remap&&!c.reverse&&!c.freeze}
  let ids=chosen().filter(speaks);if(!ids.length)ids=Object.keys(p.clips).filter(k=>speaks(k)&&p.clips[k].track===mainRow())
  if(!ids.length)return msg('Choose a clip in which somebody speaks')
  const row=Object.keys(p.tracks).find(k=>p.tracks[k].type==='text'),tall=p.height>p.width,rev=revision,cmds=row?[]:[{command:'TRACK',args:['add','text','T1']}]
  const look={size:Math.round(p.height/(tall?28:16)),pos:tall?'50%,72%':'50%,86%',box:'#0b0e11b8',padding:Math.round(p.height/90),highlight:'#ffd60a',...p.memory?.captions}
  busy++
  try{
    let last,found=0
    for(const k of ids){
      msg('Listening to '+k+'. The first time takes longer')
      const one={command:'CAPTIONS',args:['auto',k,'ON',row||'T1','PREFIX','cap-'+k+'-',...Object.entries(look).flatMap(([a,b])=>[a,String(b)])]}
      const old=Object.keys(p.clips).filter(j=>new RegExp('^cap-'+k.replace(/[.]/g,'\\.')+'-\\d+$').test(j)).map(j=>({command:'CLIP',args:['delete',j]}))
      const r=await execute([...cmds,...old,one],rev,{dry_run:true})
      if(r.status==='ok'){cmds.push(...old,one);found++}else last=r
    }
    if(!found)throw new Refused(last)
    const r=await run(cmds,rev);if(r)msg(`Captions for ${found} ${found>1?'clips':'clip'}. Please read them once, names are often misheard`)
  }catch(e){tell(e)}finally{busy--}
}

// ---------------------------------------------------------------- exports

const jobs=new Map()
async function startExport(command){
  try{
    const job=await api('/jobs',post({command}))
    $('delivery').close();jobs.set(job.id,job);showJobs();msg('Exporting in the background. You can keep editing')
  }catch(e){$('delivery').close();tell(e)}
}
$('export').onclick=()=>{
  if(!duration)return msg('Add a clip first')
  const w=p.width,h=p.height;$('deliveryNote').textContent=`${clock(duration)} at ${w} × ${h}, ${Number(p.fps.toFixed(3))} pictures a second. The file goes to the project's folder out.`
  $('delivery').showModal()
}
$('outMore').onclick=()=>{const r=$('outBestRow');r.hidden=!r.hidden;$('outMore').setAttribute('aria-expanded',String(!r.hidden))}
$('save').onclick=e=>{
  e.preventDefault()
  let name=$('filename').value.trim()||'final.mp4';if(!/\.\w{2,4}$/.test(name))name+='.mp4'
  const more=$('outSize').value+($('crf').value?' CRF '+$('crf').value:'')+($('chip').checked?' HW':'')+($('outBest').checked?' BEST':'')
  if($('outBest').checked&&$('inParts').checked)return msg('Best quality makes the whole film at once. Untick the parts')
  if($('inParts').checked)return ask('PARTS start "'+name+'" 5s '+more).then(()=>{$('delivery').close();msg('Finished parts are exported while you go on. Press Finish the film at the end');return partsShow()}).catch(e=>{$('delivery').close();tell(e)})
  startExport('EXPORT "'+name+'" '+more)
}
function showJobs(){
  const box=$('jobs');box.replaceChildren()
  for(const job of jobs.values()){
    const row=node('div','',box,'job'),live=['queued','running'].includes(job.status),again=['interrupted','cancelled','error'].includes(job.status)
    node('b',jobName(job)||job.command.replace(/^EXPORT\s+"?([^"\s]+(?: [^"]*(?="))?)"?.*/i,'$1'),row)
    if(live){
      const bar=node('progress','',row);bar.max=1;bar.value=job.progress;bar.setAttribute('aria-label','Progress')
      node('span',job.status==='queued'?'Waiting':Math.round(job.progress*100)+'%'+(job.eta_seconds?', about '+Math.ceil(job.eta_seconds)+' s left':''),row)
      node('button','Cancel',row,'small').onclick=()=>api('/jobs/'+job.id,{method:'DELETE'}).catch(tell)
      continue
    }
    node('span',job.said||(job.status==='interrupted'?'Stopped by a restart':job.status==='cancelled'?'Cancelled':job.error?'Failed: '+job.error.replace(/^\w*(Error|Exception): /,''):'Finished'),row,'end '+(job.verdict||''))
    if(again)node('button','Try again',row,'small').onclick=async()=>{
      const r=await execute('JOB retry '+job.id);if(r.status!=='ok')return tell(new Refused(r))
      const next=r.results[0];jobs.delete(job.id);jobs.set(next.id,next);showJobs()
    }
    if(job.status==='done'&&job.url){
      const a=node('a','Download',row);a.href=job.url;a.download=''
      if(!job.verdict)node('button','Check the file',row,'small').onclick=async e=>{e.target.disabled=true;const v=await verdict(job.url.split('/').pop());if(v)Object.assign(job,{verdict:v.verdict,said:spoken(v)});showJobs()}
    }
    iconButton('x','Dismiss',row,()=>{jobs.delete(job.id);keep({dismissed:[...(kept.dismissed||[]).slice(-60),job.id]});showJobs()})
  }
}
const spoken=v=>{const n=v.counts,bad=n.FAIL+n.WARNING;return v.verdict==='PASS'?`All ${n.PASS} checks passed`:[n.FAIL&&n.FAIL+' failed',n.WARNING&&n.WARNING+' to look at',n.UNCHECKED&&n.UNCHECKED+' could not be checked',n.PASS+' passed'].filter(Boolean).join(', ')}
async function verdict(name){ // The finished file against the timeline
  busy++;msg('Comparing '+name+' with the film…')
  try{const v=await ask(`VERIFY "${decodeURIComponent(name)}"`);report(v,'The file '+decodeURIComponent(name));msg('Checked');return v}catch(e){tell(e)}finally{busy--}
}
let restored=false
async function poll(){
  try{
    if(!restored){
      for(const j of (await api('/jobs')).jobs)if(/^(export|cutout) /i.test(j.command)&&['queued','running','interrupted'].includes(j.status)&&!kept.dismissed?.includes(j.id))jobs.set(j.id,j)
      restored=true;showJobs()
    }
    for(const job of jobs.values())if(['queued','running'].includes(job.status)){
      const now=await api('/jobs/'+job.id);jobs.set(job.id,now);showJobs()
      if(now.status==='done'&&now.url){msg('Exported '+now.url.split('/').pop());await library();built='';panels()}
    }
    // The team, an AI app or another window may have edited this project.
    if(p&&!busy&&!document.querySelector('dialog[open]')&&!document.hidden){
      const s=await api('/status')
      if(s.team!==board?.seq)watch()
      if(!busy&&s.revision!==revision&&await sync()&&!teamOn())msg((s.undo_by&&s.undo_by!=='you'?editor(s.undo_by)+': ':'Changed from outside: ')+(s.undo?plain(s.undo):'the film'))
    }
    if(poll.lost){poll.lost=false;msg('Connected again')}
  }catch(e){
    if(e.code==='corrupt_project'){if($('toast').hidden)tell(e)}
    else{poll.lost=true;msg('Connection lost. Trying again. Nothing that was saved is lost')}
  }
  setTimeout(poll,1500)
}
setTimeout(poll,1500)

// ---------------------------------------------------------------- checks

function report(v,title){
  const box=$('issues');box.replaceChildren();$('qsummary').textContent=title+': '+spoken(v);$('fix').hidden=true
  const order={FAIL:0,WARNING:1,UNCHECKED:2,PASS:3}
  for(const c of [...v.checks].sort((a,b)=>order[a.status]-order[b.status])){
    const many=c.problems||[],row=node('div','',box,'issue '+({FAIL:'error',WARNING:'warning',PASS:'done'}[c.status]||''))
    const t=node('b','',row);node('span',{PASS:'Fine',WARNING:'Look',FAIL:'Wrong',UNCHECKED:'Not checked'}[c.status],t,c.status);t.append('  '+c.about)
    for(const x of many.slice(0,6))node('small',(x.start!==undefined?clock(x.start)+'  ':'')+x.message,row)
    if(many.length>6)node('small',`and ${many.length-6} more`,row)
  }
  if(!$('quality').open)$('quality').showModal()
}
async function check(){
  busy++;msg('Measuring picture, words and sound…')
  try{
    const q=await ask('QUALITY'),box=$('issues');box.replaceChildren()
    let brief=null
    if(p.brief){
      brief=await ask('CHECK')
      node('h3','Goals met: '+brief.met+' of '+brief.total,box)
      for(const g of brief.goals){
        const row=node('div','',box,'issue '+(g.ok?'done':g.ok===false?'error':'info'))
        node('b',(g.ok?'✓ ':g.ok===false?'✗ ':'? ')+g.goal.replaceAll('_',' '),row)
        if(g.hint)node('small',g.hint,row)
      }
      if(q.issues.length)node('h3','Technical checks',box)
    }
    $('qsummary').textContent=q.issues.length?['error','warning','info'].map(k=>[q.counts[k],k]).filter(([n])=>n).map(([n,k])=>n+' '+({info:'note'}[k]??k)+(n>1?'s':'')).join(', '):'No problems found by the automatic checks.'
    for(const i of q.issues){
      const row=node('button','',box,'issue '+i.severity)
      node('b',i.message,row);node('small',(i.clip?i.clip+', ':'')+i.start.toFixed(2)+' to '+i.end.toFixed(2)+' s',row)
      row.onclick=()=>{$('quality').close();if(i.clip&&p.clips[i.clip]){selected=i.clip;also.clear()}seek.value=Math.round(i.start*p.fps);draw();still().catch(tell)}
    }
    $('fix').hidden=!q.issues.some(i=>i.fix==='QUALITY fix')&&!brief?.failed.some(g=>['size','loudness','quality'].includes(g))
    if(!$('quality').open)$('quality').showModal()
    msg('Check finished')
  }catch(e){tell(e)}finally{busy--}
}
$('check').onclick=()=>duration?check():msg('Add a clip first')
$('qclose').onclick=()=>$('quality').close()
$('fix').onclick=async()=>{await run(p.brief?'CHECK fix':'QUALITY fix');await check()}
$('deep').onclick=async()=>{const b=$('deep');b.disabled=true;busy++;$('qsummary').textContent='Drawing the film and looking at it. This takes a moment…';try{report(await ask('VERIFY timeline sampled'),'The film')}catch(e){tell(e)}finally{busy--;b.disabled=false}}

// ---------------------------------------------------------------- project, versions, history

const when=s=>s?new Date(s).toLocaleString([],{dateStyle:'medium',timeStyle:'short'}):'Date not recorded'
PANEL.film=async box=>{
  const mine=built,f=part(box,'about','Project'),n=document.createElement('input');n.value=p.name;n.maxLength=120;labelled(f,'Name',n);n.onchange=()=>n.value.trim()&&run([{command:'PROJECT',args:['rename',n.value]}])
  const line=node('div','',f,'line');node('button','New project',line,'small').onclick=()=>newProject()
  const v=part(box,'versions','Versions'),row=node('div','',v,'line'),i=node('input','',row);i.type='text';i.placeholder='Name of this version';i.setAttribute('aria-label','Name of this version')
  const save=async()=>{const k=i.value.trim()||new Date().toLocaleString([],{dateStyle:'medium',timeStyle:'short'});i.value='';await run([{command:'SNAPSHOT',args:[k]}])}
  i.onkeydown=e=>{if(e.key==='Enter')save()};node('button','Save version',row,'small').onclick=save
  const h=part(box,'history','History'),done=part(box,'films','Finished films')
  try{
    const [{versions},past]=await Promise.all([ask('INSPECT versions'),ask('INSPECT history 120')]);if(built!==mine)return
    if(!versions.length)node('small','Save a version before you try something bold. You can always come back to it.',v)
    for(const x of versions.reverse()){
      const r=node('div','',v,'item');node('b',x.name,r);const b=node('div','',r)
      node('button','Open',b).onclick=()=>run([{command:'RESTORE',args:[x.name]}])
      node('button','Compare',b).onclick=()=>compare(x.name)
      iconButton('trash','Delete version '+x.name,b,()=>confirm(`Delete the version “${x.name}”? This cannot be undone.`)&&run([{command:'SNAPSHOT',args:['drop',x.name]}]),'icon small')
      node('small',`${when(x.saved)}. ${clock(x.duration)}, ${x.clips} clips, ${x.size}`,r)
    }
    const folded=steps=>{ // What the team made in one run is one step for a person
      const out=[]
      steps.forEach((s,i)=>{const o=out.at(-1);if(o&&s.session?.startsWith('team-')&&o.s.session===s.session)o.end=i;else out.push({s,start:i,end:i})})
      return out
    }
    const step=({s,start,end},word,cls)=>{
      const n=end-start+1,b=node('button','',h,'item '+cls);node('b',n>1?`The work of the team, ${n} steps`:plain(s.commands[0])+(s.count>1?` and ${s.count-1} more`:''),b)
      node('small',word+(s.at?', '+when(s.at):'')+(s.by&&s.by!=='you'&&n<2?', '+editor(s.by):''),b);b.onclick=()=>run(word==='Undone'?'REDO '+(end+1):'UNDO '+(end+1));b.title=word==='Undone'?'Do everything up to here again':'Go back to before this step'
    }
    folded(past.redo).slice(0,4).reverse().forEach(x=>step(x,'Undone','muted'));folded(past.undo).slice(0,14).forEach((x,i)=>step(x,i?'Earlier':'Last step',''))
    if(!past.undo.length&&!past.redo.length)node('small','Every edit will be listed here. Choose one to go back to before it.',h)
  }catch(e){node('small',e.message,v)}
  const out=(files.out||[]).filter(f=>!WORKING.test(f.name)&&/\.(mp4|mov|webm|gif|mp3|wav|aac)$/i.test(f.name))
  if(!out.length)node('small','Exports appear here.',done)
  for(const x of out.slice(0,20)){
    const r=node('div','',done,'item');node('b',x.name,r);const b=node('div','',r),a=node('a','Download',b);a.href='/out/'+encodeURIComponent(x.name);a.download=x.name
    if(!/\.(gif|mp3|wav|aac)$/i.test(x.name))node('button','Check',b).onclick=()=>verdict(x.name)
    node('small',amount(x.bytes)+', '+when(x.modified*1000),r)
  }
}
async function compare(name){
  busy++;msg('Comparing with '+name+'…')
  try{
    const d=await ask('INSPECT differences "'+name.replaceAll('"','')+'"'),box=$('issues');box.replaceChildren();$('fix').hidden=true
    $('qsummary').textContent=d.same_picture&&d.same_sound?`The film looks and sounds like “${name}”.`:`What differs from “${name}”:`
    for(const x of d.picture||[]){const b=node('button','',box,'issue warning');node('b',`Picture, ${clock(x.start)} to ${clock(x.end)}`,b);b.onclick=()=>{$('quality').close();goTo(x.start)}}
    if(!d.same_sound)node('div','The sound',box,'issue warning')
    for(const [k,w] of [['added','New: '],['removed','Gone: ']])if(d.edits?.[k]?.length)node('div',w+d.edits[k].join(', '),box,'issue')
    const c=Object.keys(d.edits?.changed||{});if(c.length)node('div','Changed: '+c.join(', '),box,'issue')
    $('quality').showModal();msg('Compared')
  }catch(e){tell(e)}finally{busy--}
}
function newProject(){
  $('newNote').textContent=duration?`“${p.name}” is saved as a version first, so nothing is lost.`:'';$('newDialog').showModal()
}
$('newClose').onclick=()=>$('newDialog').close()
$('newForm').onsubmit=async e=>{
  e.preventDefault();$('newDialog').close()
  const old=p.name+' '+new Date().toLocaleString([],{dateStyle:'medium',timeStyle:'short'})
  const r=await run([...(duration?[{command:'SNAPSHOT',args:[old]}]:[]),{command:'PROJECT',args:['new',$('newName').value,$('newSize').value,$('newRate').value+'fps']}])
  if(r){selected=undefined;also.clear();seek.value=0;draw()}
}

// ---------------------------------------------------------------- goals, plan and memory

const GOALS={duration:'Length',size:'Picture size',fps:'Pictures per second',text:'Words to show',loudness:'Loudness',uses:'Must use',safe_area:'Free edge for titles',fill_frame:'No empty bars',shots:'Number of shots',max_shot:'Longest shot',quality:'No technical problems',story:'Order of events',visible:'Must be seen',verified:'Checked',language:'Language of titles',palette:'Colours of titles',topic:'Topic',audience:'For',platform:'Platform',style:'Style',mood:'Mood'}
const said=v=>Array.isArray(v)?v.map(said).join(', '):v&&typeof v==='object'?v.text??v.id??Object.entries(v).map(([k,x])=>k+' '+said(x)).join(', '):v===true?'yes':String(v)
PANEL.plan=async box=>{
  crew(box)
  const mine=built,g=part(box,'goals','Goals'),b=p.brief||{}
  for(const [k,v] of Object.entries(b)){const r=node('div','',g,'item');node('b',GOALS[k]||k.replaceAll('_',' '),r);node('span','',r);node('small',said(v),r)}
  if(!Object.keys(b).length)node('small','Say what the film must fulfil: its length, its shape, the words it shows. Check then measures it.',g)
  const l=node('div','',g,'line');node('button',Object.keys(b).length?'Change goals':'Set goals',l,'small').onclick=()=>$('goals').click();node('button','Check',l,'small').onclick=()=>$('check').click()
  const s=part(box,'plan','Plan'),doing=async(words,script,after)=>{msg(words);const r=await run(script);if(r&&after)after(r.results.at(-1))}
  if(!p.plan){
    node('small','A first plan from your footage and your goals. It says why it chose each shot, and changes nothing yet.',s)
    const l=node('div','',s,'line');node('button','Draft a plan',l,'small primary').onclick=()=>Object.keys(p.assets).length?doing('Measuring your footage…','PLAN draft'):msg('Add footage to the film or import it first')
  }else{
    for(const x of p.plan.scenes||[]){
      const r=node('div','',s,'scene');node('b',`${clock(x.from)} to ${clock(x.to)}  ${x.shot?.asset||x.card?.template||x.id}`,r)
      for(const t of x.text||[])node('div','“'+t.say+'”',r);if(x.why)node('small',x.why,r)
    }
    for(const d of p.plan.decisions||[])node('small',d,s)
    const l=node('div','',s,'line'),state=node('small','',s),show=v=>{state.textContent=spoken(v);if(v.verdict!=='PASS')report(v,'The plan')}
    node('button','Build the film',l,'small primary').onclick=()=>doing('Building…','PLAN build')
    node('button','Review',l,'small').onclick=async()=>{busy++;msg('Looking at the film…');try{const v=await ask('PLAN review');report(v,'The film and its plan');if(files.out)await library();const im=node('img','',$('issues'),'sheet');im.alt='Pictures of every scene';im.src='/out/review-plan.png?v='+Date.now();msg('Reviewed')}catch(e){tell(e)}finally{busy--}}
    node('button','Fix',l,'small').onclick=()=>doing('Correcting…','PLAN fix')
    node('button','Forget the plan',l,'small').onclick=()=>doing('','PLAN clear')
    ask('PLAN check').then(v=>{if(built===mine)show(v)}).catch(e=>{state.textContent=e.message})
  }
  const m=part(box,'memory','Memory of this project'),mem=p.memory||{}
  node('small','What later edits must respect: fonts, colours, style, and what you have turned down. It stays in this project.',m)
  try{
    const {keys}=await ask('MEMORY show');if(built!==mine)return
    for(const [k,v] of Object.entries(mem)){
      const rows=Array.isArray(v)?v.map(x=>[said(x.value?`${x.kind} ${x.value}${x.why?' ('+x.why+')':''}`:x),typeof x==='object'?null:x]):typeof v==='object'?Object.entries(v).map(([n,x])=>[n+': '+said(x),n]):[[said(v),null]]
      const r=node('div','',m,'item');node('b',k[0].toUpperCase()+k.slice(1),r);const c=node('div','',r)
      iconButton('trash','Forget '+k,c,()=>run([{command:'MEMORY',args:['remove',k]}]),'icon small');node('small',rows.map(x=>x[0]).join('; '),r)
    }
    const l=node('div','',m,'line'),s=node('select','',l),i=node('input','',l),lists=['fonts','transitions','effects','restrictions','notes'];i.type='text';i.setAttribute('aria-label','What to remember');s.setAttribute('aria-label','Kind')
    for(const k of [...lists,'style','language'])if(keys[k])s.add(new Option(k[0].toUpperCase()+k.slice(1),k))
    s.onchange=()=>{i.placeholder=keys[s.value]};s.value='restrictions';s.onchange()
    const add=()=>i.value.trim()&&run([{command:'MEMORY',args:[lists.includes(s.value)?'add':'set',s.value,i.value.trim()]}]);i.onkeydown=e=>{if(e.key==='Enter')add()}
    node('button','Remember',l,'small').onclick=add
  }catch(e){node('small',e.message,m)}
}
