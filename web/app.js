// Core of the studio: the local engine, the project, the monitor and playback.
const $=id=>document.getElementById(id),video=$('player'),seek=$('seek')
let p,duration=0,revision=0,busy=0,selected,offset=0
const also=new Set() // More selected clips, besides selected

// What this browser remembers between visits. A private window may refuse.
const kept=(()=>{try{return JSON.parse(localStorage.getItem('hypercut'))||{}}catch{return {}}})()
function keep(values){Object.assign(kept,values);try{localStorage.setItem('hypercut',JSON.stringify(kept))}catch{}}

function msg(text){ // On a phone the line shows for a moment only
  const s=$('status');s.textContent=text;s.classList.add('fresh');clearTimeout(msg.timer);msg.timer=setTimeout(()=>s.classList.remove('fresh'),3500)
}
function node(type,text,parent,cls=''){
  const n=document.createElement(type);n.className=cls;n.textContent=text;parent.append(n);return n
}
function icon(name,parent){
  const s=document.createElementNS('http://www.w3.org/2000/svg','svg'),u=document.createElementNS(s.namespaceURI,'use')
  s.setAttribute('class','i');s.setAttribute('aria-hidden','true');u.setAttribute('href','#i-'+name);s.append(u);parent?.append(s);return s
}
function iconButton(name,label,parent,act,cls='icon'){
  const b=node('button','',parent,cls);b.type='button';b.title=label;b.setAttribute('aria-label',label);icon(name,b);b.onclick=act;return b
}
const wait=ms=>new Promise(done=>setTimeout(done,ms))
const clock=t=>{const s=Math.max(0,t),m=Math.floor(s/60);return m+':'+(s%60).toFixed(1).padStart(4,'0')}

// The engine explains every refusal. Show its words, its hint and what it suggests.
class Refused extends Error{
  constructor(r){
    const words=String(r.error||r.message||'The engine gave no reason').replace(/^\w*(Error|Exception): /,'')
    super(words+(r.suggestions?.length?'. Did you mean '+r.suggestions.join(', ')+'?':''))
    this.code=r.code;this.hint=r.hint
  }
}
function tell(e){
  // A line at the bottom is easy to miss, so an error also stands out until it is closed.
  msg(e.message)
  const box=$('toast'),text=(box.replaceChildren(),node('div','',box))
  node('b',e.message,text)
  if(e.hint)node('small',e.hint,text)
  const damaged=e.code==='corrupt_project'
  if(damaged){
    const b=node('button','Open the newest copy',text,'primary small')
    b.onclick=async()=>{box.hidden=true;if(await run('PROJECT recover'))msg('The newest copy is open. The damaged file was kept')}
  }
  iconButton('x','Close message',box,()=>{box.hidden=true})
  box.hidden=false;clearTimeout(tell.timer);if(!damaged)tell.timer=setTimeout(()=>{box.hidden=true},15000)
}
async function api(path,opts={}){
  const r=await fetch(path,opts)
  if(r.status===401){
    const key=prompt('Enter the access token from your HyperCut host')
    if(!key)throw Error('Token required')
    const auth=await fetch('/session',{method:'POST',headers:{Authorization:'Bearer '+key}})
    if(!auth.ok)throw Error('Invalid token')
    return api(path,opts)
  }
  const data=await r.json().catch(()=>({detail:'The engine sent no readable answer'}))
  if(!r.ok){
    const d=data.detail
    throw new Refused(Array.isArray(d)?{error:d.map(x=>x.msg).join(', ')}:typeof d==='object'&&d?d:{error:d})
  }
  return data
}
const post=body=>({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
const execute=(script,expect_revision,more)=>api('/exec',post({script,expect_revision,...more}))
async function ask(script){ // One question, its answer or an error
  const r=await execute(script);if(r.status!=='ok')throw new Refused(r)
  return r.results.at(-1)
}
setInterval(()=>document.body.classList.toggle('busy',busy>0||!!making),200)

// The playhead counts whole frames.
const allFrames=()=>Math.ceil(duration*(p?.fps||30)-1e-3) // A thousandth of a picture is rounding
const lastFrame=()=>Math.max(0,allFrames()-1)
const here=()=>+seek.value/p.fps
function time(n){
  if(!p)return
  n=Math.min(lastFrame(),Math.max(0,Math.round(n)))
  seek.value=n
  const f=Math.round(p.fps)
  $('clock').textContent=[Math.floor(n/f/3600),Math.floor(n/f/60)%60,Math.floor(n/f)%60,n%f].map(x=>String(x).padStart(2,'0')).join(':')
  seek.setAttribute('aria-valuetext',(n/p.fps).toFixed(2)+' seconds')
  needle();head();fineMoved()
  for(const s of syncs)s() // Values that move show what they are here
}
function goTo(t){seek.value=Math.min(lastFrame(),Math.max(0,Math.round(t*p.fps)));seek.oninput()}
seek.oninput=()=>{rewind=false;video.pause();time(+seek.value);still().catch(tell)}

let asked=0
async function refresh(){
  const turn=++asked,r=await execute('INSPECT timeline');if(r.status!=='ok')throw new Refused(r)
  if(turn!==asked)return // Somebody asked again meanwhile, and that answer is newer
  p=r.results[0];duration=r.new_duration;revision=r.revision
  if(!p.clips[selected])selected=undefined
  for(const k of also)if(!p.clips[k])also.delete(k)
  draw()
  const s=await api('/status')
  for(const [id,word] of [['undo','Undo'],['redo','Redo']]){
    const n=steps[id]=s[id+'_steps']||1 // What a team made in one go also goes in one go
    $(id).disabled=!s[id];$(id).title=s[id]?word+': '+(n>1?`the work of the team, ${n} steps`:plain(s[id])):'Nothing to '+id
  }
  await library()
}
const steps={undo:1,redo:1}

// While somebody holds a clip or a slider, nothing is redrawn under the finger, and the team waits.
let holding=null,behind=false
function hold(on){
  if(on===!!holding)return
  clearInterval(holding);holding=null
  const say=x=>teamLive()&&execute([{command:'TEAM',args:['hold',x]}]).catch(()=>{})
  if(on){say('on');holding=setInterval(()=>say('on'),4000)}else{say('off');if(behind)sync()}
}
addEventListener('pointerdown',e=>{if(!e.button&&e.target.closest?.('.clip,#outline,#graph,.wheel,input[type=range]:not(#seek,#zoom)'))hold(true)},true)
for(const k of ['pointerup','pointercancel'])addEventListener(k,()=>setTimeout(()=>hold(false),busy?600:200),true)
let syncing=null
function sync(){ // Show what others have changed, as soon as it disturbs nobody
  behind=!!(holding||busy||document.querySelector('dialog[open]'))
  if(behind)return Promise.resolve(false)
  syncing??=refresh().then(()=>duration&&video.hidden?still():duration||video.hidden||(shown=[],outline()),()=>{}).then(()=>true).finally(()=>{syncing=null})
  return syncing
}

// One command in plain words, for Undo and the history.
const VERBS={split:'Split',trim:'Trim',move:'Move',delete:'Delete',lift:'Delete',ripple:'Delete',duplicate:'Copy',loop:'Repeat',boomerang:'Boomerang',reverse:'Reverse',freeze:'Freeze',extract:'Take the sound out of',slip:'Slip',slide:'Slide',roll:'Move the cut after',replace:'Replace',link:'Link',unlink:'Unlink',attributes:'Copy the look of',add:'Add'}
function plain(line){
  const a=(String(line).match(/"[^"]*"|\S+/g)||[]).map(x=>x.replace(/^"|"$/g,'')),v=(a[0]||'').toUpperCase(),s=(a[1]||'').toLowerCase()
  const as=a[a.findIndex(x=>x.toLowerCase()==='as')+1],name=k=>(NAMES[(k||'').toLowerCase()]||k||'').toLowerCase()
  if(v==='CLIP')return (VERBS[s]||'Change')+' '+(s==='add'?as||a[2]:a[2])
  if(v==='SET')return 'Change '+a[1]+(a[2]?', '+name(a[2]):'')
  if(v==='TEXT')return 'Add text “'+(a[2]||'').slice(0,24)+'”'
  if(v==='SHAPE'||v==='TEMPLATE'&&s==='add'||v==='SCENE'&&s==='add')return 'Add '+a[2]
  if(v==='TEMPLATE')return 'Change the design '+a[2]
  if(v==='IMPORT')return 'Import '+a[1]
  if(v==='KEYFRAME'){const [k,q]=(a[2]||'').split('.');return 'Movement of '+k+(q?', '+name(q):'')}
  if(v==='TRANSITION')return s==='between'?'Transition '+a[4]+' before '+a[3]:'Transition of '+a[1]
  if(v==='FX')return (s==='remove'?'Take off ':'Effect ')+a[3]
  if(v==='TIME')return s==='off'?'Normal time for '+a[2]:(a[3]||'').replace(/-/g,' ')+' of '+a[2]
  if(v==='SYNC')return s==='beats'?'Exact beat':'Everything on the beat'
  if(v==='POPOUT')return 'Cut out the subject of '+a[1]
  if(v==='FORMULA')return s==='add'?'Add a formula':'Change '+a[2]
  if(v==='CHART')return 'Add a graph'
  if(v==='CUTOUT')return {find:'Cut out '+(a[3]||'')+' of '+a[2],only:s==='only'&&a[3]==='off'?'Show all of '+a[2]:'Only '+a[3]+' of '+a[2],front:'Put '+(a[3]||'the person')+' in front',fix:'Correct the outline of '+a[2],set:'Edge of '+a[2],again:'Follow '+a[2]+' again',drop:'Forget '+a[2]}[s]||'Cut-out'
  if(v==='STABILIZE')return (a.at(-1).toLowerCase()==='off'?'As recorded: ':'Steady picture: ')+a[1]
  if(v==='COLOR')return {auto:'Correct the colour of ',match:'Match the colour of ',balance:'White balance of ',off:'Normal colour for '}[s]?({auto:'Correct the colour of ',match:'Match the colour of ',balance:'White balance of ',off:'Normal colour for '}[s]+(a[2]==='all'?'all shots':a[2])):'Colour of '+a[2]
  if(v==='PROJECT')return {new:'New project '+a[2],resize:'Picture format '+a[2],rename:'New name',rate:a[2]+' pictures a second'}[s]||'Project setting'
  if(v==='TRACK')return {add:'Add row '+a[3],drop:'Remove row '+a[2]}[s]||'Row '+a[2]+': '+s
  if(v==='AUDIO')return 'Sound of '+(s==='master'?'the film':a[2])
  if(v==='MARKER')return 'Marker '+(s==='drop'?a[2]:a[1])
  if(v==='RESTORE')return 'Open version '+a[1]
  return {QUALITY:'Fix technical problems',CHECK:'Fix for the goals',BRIEF:'Goals',PLAN:'Plan: '+s,TRANSCRIPT:'Cut words',SOCIAL:'Format for '+a[1],MULTICAM:'Switch camera',CAPTIONS:'Captions',SPEED:'Speed of '+a[2],CROP:'Crop '+a[1],MEMORY:'Memory'}[v]||line.slice(0,60)
}

// ---------------------------------------------------------------- monitor

const stage=$('stage')
function cell(){ // Where the picture lies inside the black stage
  const W=stage.clientWidth,H=stage.clientHeight,k=Math.min(W/p.width,H/p.height)
  return {w:p.width*k,h:p.height*k,x:(W-p.width*k)/2,y:(H-p.height*k)/2}
}
let wanted=null,drawing=null
function still(){ // One picture at a time. While one is drawn, only the newest wish counts
  if(!duration)return Promise.resolve()
  wanted=+seek.value
  drawing??=(async()=>{
    try{
      while(wanted!==null){
        const n=wanted,im=$('still');wanted=null
        const w=Math.min(1920,Math.ceil(cell().w*Math.min(2,devicePixelRatio)/160)*160),url=`/live/frame/${n}?width=${w}&r=${revision}`
        await new Promise((done,fail)=>{im.onload=done;im.onerror=()=>api(url).then(done,fail);im.src=url})
        video.hidden=true;im.hidden=false
      }
      await outlines()
    }finally{drawing=null}
  })()
  return drawing
}

// Clips can be chosen, moved and sized on the picture itself.
let shown=[]
async function outlines(){
  if(!duration||!video.hidden){shown=[];return outline()}
  const n=+seek.value,d=await api('/live/outlines/'+n).catch(()=>({clips:[]}))
  if(n!==+seek.value)return
  shown=d.clips;outline()
}
function outline(){
  const box=$('overlay'),g=$('outline');box.hidden=!p||!duration
  if(box.hidden)return
  const c=cell();Object.assign(box.style,{left:c.x+'px',top:c.y+'px',width:c.w+'px',height:c.h+'px'})
  g.setAttribute('viewBox',`0 0 ${c.w} ${c.h}`);g.replaceChildren()
  if(!video.hidden)return
  const at=(q,dx=0,dy=0,k=1,o=[0,0])=>q.map(([x,y])=>[(o[0]+(x-o[0])*k+dx)*c.w,(o[1]+(y-o[1])*k+dy)*c.h])
  const points=q=>q.map(v=>v.map(x=>x.toFixed(1)).join()).join(' ')
  for(const r of shown)if(r.clip!==selected){
    const q=svg('polygon',{points:points(at(r.corners)),class:'hold'},g);svg('title',{},q).textContent=r.clip
    q.onclick=()=>{selected=r.clip;also.clear();draw();outline()}
  }
  const r=shown.find(r=>r.clip===selected)
  if(!r)return
  if(p.tracks[p.clips[selected]?.track]?.lock)return void svg('polygon',{points:points(at(r.corners)),class:'chosen shut'},g)
  const frame=svg('polygon',{points:points(at(r.corners)),class:'chosen'},g),grips=r.corners.map(()=>svg('circle',{r:6,class:'grip'},g)),lines=[svg('line',{class:'middle'},g),svg('line',{class:'middle'},g)]
  const paint=(dx,dy,k)=>{
    const q=at(r.corners,dx,dy,k,[r.x,r.y]);frame.setAttribute('points',points(q))
    grips.forEach((d,i)=>{d.setAttribute('cx',q[i][0]);d.setAttribute('cy',q[i][1])})
    for(const [l,on,x,y] of [[lines[0],r.x+dx,1,0],[lines[1],r.y+dy,0,1]]){
      l.style.display=(dx||dy)&&Math.abs(on-.5)<1e-6?'':'none'
      for(const [a,v] of Object.entries(x?{x1:c.w/2,x2:c.w/2,y1:0,y2:c.h}:{x1:0,x2:c.w,y1:c.h/2,y2:c.h/2}))l.setAttribute(a,v)
    }
  }
  paint(0,0,1)
  const grab=(el,sizing)=>{el.onpointerdown=e=>{
    if(e.button)return
    e.preventDefault();el.setPointerCapture(e.pointerId)
    const box=g.getBoundingClientRect(),from=[(e.clientX-box.left)/c.w,(e.clientY-box.top)/c.h],far=v=>Math.hypot((v[0]-r.x)*c.w,(v[1]-r.y)*c.h)
    let dx=0,dy=0,k=1,moved=false
    el.onpointermove=m=>{
      const to=[(m.clientX-box.left)/c.w,(m.clientY-box.top)/c.h]
      if(!moved&&Math.hypot(m.clientX-e.clientX,m.clientY-e.clientY)<4)return
      moved=true
      if(sizing)k=Math.max(.02,far(to)/Math.max(4,far(from)))
      else{
        dx=to[0]-from[0];dy=to[1]-from[1]
        if(!m.altKey){if(Math.abs(r.x+dx-.5)*c.w<7)dx=.5-r.x;if(Math.abs(r.y+dy-.5)*c.h<7)dy=.5-r.y} // Pulls to the middle
      }
      paint(dx,dy,k);msg(sizing?'Size '+Math.round(r.scale*k*100)+'%':`Place ${Math.round((r.x+dx)*100)}% across, ${Math.round((r.y+dy)*100)}% down`)
    }
    el.onpointercancel=()=>paint(0,0,1)
    el.onpointerup=()=>{
      el.onpointermove=null
      if(moved)change(sizing?{scale:+(r.scale*k).toFixed(4)}:{x:+(r.x+dx).toFixed(4),y:+(r.y+dy).toFixed(4)},[selected])
    }
  }}
  grab(frame,false);grips.forEach(d=>grab(d,true))
}
new ResizeObserver(()=>{if(p){outline();strips()}}).observe(stage)
$('safe').onclick=()=>{keep({margins:!kept.margins});margins()}
function margins(){$('margins').hidden=!kept.margins;$('safe').setAttribute('aria-pressed',String(!!kept.margins))}
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():stage.requestFullscreen?.().catch(()=>msg('This browser cannot fill the screen'))

// ---------------------------------------------------------------- playback

// Playing needs a rendered film. A long one is made piece by piece, and nothing is made twice.
const WHOLE=60,PIECE=30
let film=null,making=null
let rewind=false // Play begins at the beginning, although another picture is shown
let ahead=false,wished=false // The film is prepared before anybody asked, and then somebody asked
async function play(){
  if(!duration)return msg('Add a clip first')
  if(making&&ahead){wished=true;return msg('Preparing the film. It plays as soon as it is ready')}
  if(making){api('/jobs/'+making,{method:'DELETE'}).catch(()=>{});return}
  if(!video.hidden&&!video.paused)return video.pause()
  const from=rewind||+seek.value>=lastFrame()?0:here();rewind=false
  if(!film||film.revision!==revision||from<film.from-1e-6||from>=film.to-1/p.fps)if(!await make(from))return
  offset=film.from;$('still').hidden=true;video.hidden=false;$('empty').hidden=true
  if(!video.src.endsWith(film.url))video.src=film.url
  video.currentTime=Math.max(0,from-film.from)+1e-4
  outline();msg('Playing')
  try{await video.play()}catch(e){if(e.name!=='AbortError')tell(Error('The browser could not play the preview: '+e.message))}
}
async function make(from,quiet){
  const whole=duration<=WHOLE,a=whole?0:Math.floor(from*p.fps),b=whole?allFrames():Math.min(allFrames(),a+Math.round(PIECE*p.fps))
  const long=Math.min(960,Math.max(p.width,p.height)),side=x=>Math.max(2,2*Math.round(x*long/Math.max(p.width,p.height)/2)),now=revision
  try{
    let job=await api('/jobs',post({command:`PREVIEW clip f:${a} f:${b} ${side(p.width)}x${side(p.height)}`}))
    making=job.id
    while(['queued','running'].includes(job.status)){
      $('playText').textContent=Math.round(job.progress*100)+'%';if(!quiet)msg('Preparing the film. Press again to stop')
      await wait(300);job=await api('/jobs/'+job.id)
    }
    if(job.status==='cancelled'){msg('Stopped');return false}
    if(job.status!=='done')throw new Refused(job)
    film={revision:now,url:job.url,from:a/p.fps,to:b/p.fps}
    return true
  }catch(e){tell(e);return false}finally{making=null;playing()}
}
function playing(){
  const on=!video.hidden&&!video.paused
  $('playIcon').setAttribute('href',on?'#i-pause':'#i-play');$('playText').textContent=on?'Pause':'Play'
}
function follow(){
  if(video.hidden||video.paused)return
  time(Math.floor((video.currentTime+offset)*p.fps+1e-3));reveal();requestAnimationFrame(follow)
}
video.onplay=()=>{playing();requestAnimationFrame(follow)}
video.onpause=playing
video.onended=()=>{playing();if(film&&film.to<duration-1/p.fps&&film.revision===revision){goTo(film.to);msg('Press Play for the next part')}}
video.ontimeupdate=()=>{if(!video.hidden&&p)time(Math.floor((video.currentTime+offset)*p.fps+1e-3))}
$('render').onclick=()=>play()
$('hush').onclick=()=>{keep({hush:!kept.hush});hush()}
function hush(){video.muted=!!kept.hush;$('hush').setAttribute('aria-pressed',String(!!kept.hush));$('hushIcon').setAttribute('href',kept.hush?'#i-sound-off':'#i-sound')}
for(const [key,n] of [['back',-1],['next',1]])$(key).onclick=()=>{if(p){seek.value=+seek.value+n;seek.oninput()}}

// ---------------------------------------------------------------- commands

async function run(script,expected){
  busy++
  try{
    video.pause();msg('Working…')
    if(typeof script==='string'&&/^[\[{]/.test(script.trim())){const obj=JSON.parse(script);script=obj.script??obj}
    const r=await execute(script,expected,{by:'you',merge:true,uses:[]})
    $('result').textContent=JSON.stringify(r,null,2)
    if(r.code==='revision_conflict'){const c=r.conflicts?.[0];await refresh();throw Error(c?`${editor(c.by)} changed ${p.clips[c.what]?`“${c.what}”`:c.what} at the same moment. It is shown as it is now. Try again`:'Someone else changed the film. It is shown as it is now. Try again')}
    if(r.status!=='ok'){
      if(typeof script==='string'&&script.trim().includes('\n'))r.error='Line '+r.line+': '+r.error
      throw new Refused(r)
    }
    await refresh()
    if(r.preview_url?.match(/\.(mp4|webm|mov)$/)){
      $('still').hidden=true;video.hidden=false;video.src=r.preview_url+'?v='+Date.now()
      const token=String(script).match(/preview clip\s+(\S+)/i)?.[1]||'0'
      offset=token.startsWith('f:')?+token.slice(2)/p.fps:parseFloat(token)/(token.endsWith('ms')?1000:1)||0
      outline()
    }else if(duration)await still()
    else{video.hidden=true;$('still').hidden=true;shown=[];outline()}
    const note=r.warnings?.[0]?.message
    const made=r.preview_url?.replace('/out/','')
    msg(note?'Saved. Please look: '+note:made?made.startsWith('review-')?'The preview is ready. Press Play':'Made '+made:'Saved')
    return r
  }catch(e){tell(e)}finally{busy--}
}
$('undo').onclick=async()=>{if(teamOn())await stopTeam();run(steps.undo>1?'UNDO '+steps.undo:'UNDO')}
$('redo').onclick=()=>run(steps.redo>1?'REDO '+steps.redo:'REDO')
$('demo').onclick=async()=>await run('PROJECT new "Opening titles" 640x360 24fps\nSHAPE add circle AS orb COLOR #246b58 DUR 2s RADIUS 29%\nTEXT add "HyperCut" SIZE 70 COLOR #91ffd4 DUR 2s AS title ANIM_IN pop\nKEYFRAME set title.scale AT 0 VALUE 1 -> AT 2 VALUE 1.28 EASE ease-in-out')&&play()
$('canvas').onchange=()=>{if($('canvas').value)run('PROJECT resize '+$('canvas').value);$('canvas').selectedIndex=0}
$('run').onclick=()=>run($('script').value)
$('script').onkeydown=e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter')$('run').click()}
$('examples').onchange=e=>{if(e.target.value)$('script').value=e.target.value;e.target.selectedIndex=0}
$('test').onclick=async()=>{ // Says what would change. Nothing is saved
  busy++
  try{
    const text=$('script').value,script=/^[\[{]/.test(text.trim())?(o=>o.script??o)(JSON.parse(text)):text
    const r=await execute(script,undefined,{dry_run:true})
    $('result').textContent=JSON.stringify(r,null,2)
    if(r.status!=='ok')throw new Refused(r)
    const d=r.diff,n=d.added.length+d.removed.length+Object.keys(d.changed).length+Object.keys(d.project).length
    msg(n?`It would change ${n} ${n>1?'things':'thing'}. Nothing was saved`:'It would change nothing')
  }catch(e){tell(e)}finally{busy--}
}

// ---------------------------------------------------------------- panels

const TABS=['bin','clip','look','sound','plan','film','code'],narrow=matchMedia('(max-width: 900px)')
function tab(name,scroll){
  if(!TABS.includes(name)||(name==='bin'&&!narrow.matches))name='clip'
  document.body.dataset.tab=name;keep({tab:name})
  for(const k of TABS){
    const b=$('tab-'+k),on=k===name;b.setAttribute('aria-selected',String(on));b.tabIndex=on?0:-1
    if(k!=='bin')$('panel-'+k).hidden=!on
  }
  if(p)panels()
  if(scroll&&narrow.matches)$(name==='bin'?'bin':'side').scrollIntoView({behavior:'smooth',block:'start'})
}
$('tabs').onclick=e=>{const k=e.target.closest('button')?.id.slice(4);if(k)tab(k,true)}
$('tabs').onkeydown=e=>{ // Arrow keys walk through the tabs, as screen readers expect
  const shown=TABS.filter(k=>$('tab-'+k).offsetParent),i=shown.indexOf(document.body.dataset.tab),d={ArrowRight:1,ArrowLeft:-1}[e.key]
  if(!d)return
  const k=shown[(i+d+shown.length)%shown.length];tab(k);$('tab-'+k).focus();e.preventDefault()
}
narrow.onchange=()=>tab(document.body.dataset.tab)
$('project').onclick=()=>tab('film',true)
$('edit').onclick=()=>{
  if(!p.clips[selected])return msg('Choose a clip first')
  tab('clip',true);$('panel-clip').querySelector('textarea,input,select')?.focus({preventScroll:true})
}

// The height of the timeline
const deck=px=>{const h=Math.round(Math.min(innerHeight*.7,Math.max(130,px)));document.documentElement.style.setProperty('--deck',h+'px');$('splitter').setAttribute('aria-valuenow',h);keep({deck:h})}
$('splitter').onpointerdown=e=>{
  const s=e.target,y=e.clientY,h=$('timeline').clientHeight;s.setPointerCapture(e.pointerId)
  s.onpointermove=m=>deck(h+y-m.clientY);s.onpointerup=s.onpointercancel=()=>{s.onpointermove=null}
}
$('splitter').onkeydown=e=>{const d={ArrowUp:20,ArrowDown:-20}[e.key];if(d){deck($('timeline').clientHeight+d);e.preventDefault()}}
