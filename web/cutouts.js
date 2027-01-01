// Exact cut-outs: click on a person, an eye or a thing, and it is followed through the clip.
// Measuring takes a while, so it runs as a job with a bar. After that every effect can work only inside or outside of it.

// ---------------------------------------------------------------- pointing at the picture

let aiming=null
function pickPoint(text){ // {x,y} as shares of the finished picture, or null when somebody changes their mind
  aiming?.(null)
  if(!duration)return Promise.resolve(null)
  if(!video.hidden){video.pause();video.hidden=true;still().catch(tell)}
  return new Promise(done=>{
    const box=node('div','',$('overlay'),'aim'),say=node('span',text,box),dot=node('i','',box)
    const end=v=>{removeEventListener('keydown',key,true);box.remove();aiming=null;msg(v?'':'Nothing was chosen');done(v)}
    const key=e=>{if(e.key==='Escape'){e.preventDefault();e.stopPropagation();end(null)}}
    const at=e=>{const b=box.getBoundingClientRect();return{x:clamp((e.clientX-b.left)/b.width,0,1),y:clamp((e.clientY-b.top)/b.height,0,1)}}
    box.onpointermove=e=>{const v=at(e);dot.style.left=v.x*100+'%';dot.style.top=v.y*100+'%';say.classList.toggle('low',v.y<.2)}
    box.onclick=e=>{e.stopPropagation();const v=at(e);end({x:+v.x.toFixed(4),y:+v.y.toFixed(4)})}
    addEventListener('keydown',key,true);aiming=end;msg(text)
    if(innerWidth<900)document.querySelector('.viewer').scrollIntoView({block:'nearest'})
  })
}
const frameNow=()=>['FRAME',String(+here().toFixed(5))]

// ---------------------------------------------------------------- measuring

const NAMES_={eyes:'the eyes',whites:'the white of the eyes',irises:'the irises',pupils:'the pupils',person:'the person',subject:'what stands out',object:'the thing',box:'the thing',circle:'the round thing'}
const jobName=job=>{const a=job.command.trim().split(/\s+/);return /^cutout$/i.test(a[0])?'Cutting out '+(NAMES_[(a[3]||'').toLowerCase()]||a[3]):null}
async function measured_(args){ // Runs CUTOUT find in the background. true when the edit finds everything ready
  let job
  try{job=await api('/jobs',post({command:['CUTOUT','find',...args].map(x=>/[\s"]/.test(x)?JSON.stringify(x):x).join(' ')}))}catch(e){tell(e);return false}
  jobs.set(job.id,job);showJobs();msg('Following '+(NAMES_[args[1]]||'it')+' through the clip. You can go on editing')
  while(['queued','running'].includes(job.status)){await wait(700);try{job=await api('/jobs/'+job.id)}catch{continue}if(jobs.has(job.id))jobs.set(job.id,job);showJobs()}
  jobs.delete(job.id);showJobs()
  if(job.status==='error')tell(Error(job.error.replace(/^\w*(Error|Exception): /,'')))
  return job.status==='done'
}
const cutsOf=k=>{const c=p?.clips[k];return Object.entries(p?.cuts||{}).filter(([,a])=>a.asset===c?.asset).map(([n,a])=>({name:n,...a}))}
const quality=()=>['QUALITY',kept.cutQuality||'fine']
async function cutFind(clip,what,point){ // Returns the name of the cut-out
  const spot=point?[`${point.x},${point.y}${what==='circle'&&point.r?','+point.r:''}`,...frameNow()]:[]
  const args=[clip,what,...spot,...quality()]
  if(!await measured_(args)||!p.clips[clip])return null
  const r=await run([{command:'CUTOUT',args:['find',...args]}],revision);if(!r)return null
  const w=r.warnings.find(w=>w.cutout);if(w)msg(w.message)
  return r.affected_ids.find(k=>p.cuts?.[k])||null
}
async function cutReady(clip,word){ // whites, person and so on are measured the first time they are needed
  if(p.cuts?.[word])return word
  const old=cutsOf(clip).find(a=>a.what===word&&!a.spot);if(old)return old.name
  return cutFind(clip,word)
}

// ---------------------------------------------------------------- the panel of a clip

function cutPanel(b,live){
  const id=selected,line=node('div','',b,'line')
  const find=(w,label,title,point)=>{const x=node('button',label,line,'small');x.title=title;x.onclick=async()=>{
    if(point&&!inside(live()))return msg('Put the playhead over the clip first')
    const at=point?await pickPoint(point):null;if(point&&!at)return
    x.disabled=true;try{await cutFind(id,w,at)}finally{x.disabled=false}
  }}
  find('person','Person','Finds the largest person')
  find('whites','White of the eyes','Behind the lashes, without the iris. The eyes must look towards the camera')
  find('eyes','Eyes','Everything between the lids')
  find('object','A thing…','Click on it in the picture','Click on the middle of the thing. Esc ends it')
  find('circle','Something round…','A ball, a wheel, a plate','Click on the middle of the round thing. Esc ends it')
  const row=node('div','',b,'dial plain'),l=node('label','Exactness',row),s=document.createElement('select')
  for(const [v,w] of [['fast','Quick, for slow computers'],['fine','Fine'],['ultra','Highest, for strong computers']])s.add(new Option(w,v))
  s.value=kept.cutQuality||'fine';s.onchange=()=>keep({cutQuality:s.value});s.id='cutQuality';l.htmlFor=s.id;row.append(s)
  const list=node('div','',b,'cuts')
  syncs.push(()=>{
    const rows=cutsOf(selected),now=JSON.stringify([rows,live().cutout,revision]);if(list.now===now)return
    list.now=now;list.replaceChildren()
    for(const a of rows){
      const r=node('div','',list,'cut');node('b',a.name,r);const m=node('div','',r,'line')
      const go=(w,title,act)=>{const x=node('button',w,m,'small');x.title=title;x.onclick=act;return x}
      go('Effect…','Fire, darkness, light and more, only inside or outside of it',()=>{fxInto='in '+a.name;fxGroup='inside';$('effects').click()})
      if(!['whites','irises','pupils'].includes(a.what)){
        go('Alone','Take the rest of the picture away, so that a row below shows',()=>run([{command:'CUTOUT',args:['only',selected,live().cutout===a.name?'off':a.name]}],revision)).setAttribute('aria-pressed',String(live().cutout===a.name))
        go('Before titles','Put it in front of the titles, which then stand behind it',()=>run([{command:'CUTOUT',args:['front',selected,a.name]}],revision))
      }
      go('Look at the edge','Shows the outline enlarged',()=>cutLook(a.name))
      if(!['eyes','whites','irises','pupils'].includes(a.what))for(const [w,yes,t] of [['Belongs to it…','yes','Click on a part that is missing'],['Does not…','no','Click on a part that should not be cut out']])go(w,t,async()=>{
        if(!inside(live()))return msg('Put the playhead over the clip first')
        const at=await pickPoint(t);if(!at)return
        msg('Correcting the outline…');busy++;try{await run([{command:'CUTOUT',args:['fix',a.name,yes,`${at.x},${at.y}`,...frameNow()]}],revision)}finally{busy--}
      })
      go('Forget it','',()=>run([{command:'CUTOUT',args:['drop',a.name]}],revision))
    }
    if(!rows.length)node('small','Follows the outline through every picture, finer than a pixel. After that, effects can work only inside it, or only behind it.',list)
  })
}
async function cutLook(name){
  busy++;msg('Drawing the edge…')
  try{
    const c=p.clips[selected],r=await ask([{command:'INSPECT',args:['cutout',name,...(c&&inside(c)?['FRAME',String(here())]:[])]}])
    $('sheetTitle').textContent='The edge of '+name;$('sheetPicture').src=r.sheet;$('sheetPicture').alt='The outline and the mask of '+name
    $('sheetNote').textContent=`Enlarged ${r.enlarged} times. Left the outline, right the mask. It covers ${(r.covers*100).toFixed(1)}% of the picture.`
    $('sheetDialog').showModal();msg('')
  }catch(e){tell(e)}finally{busy--}
}
$('sheetClose').onclick=()=>$('sheetDialog').close()

// ---------------------------------------------------------------- measuring screens and white balance

function scopes(b){ // Drawn again after every change, as long as the part is open
  const im=node('img','',b,'scopes'),say=node('small','',b);let now='',timer=null
  im.alt='Waveform, parade, vectorscope and histogram';im.hidden=true
  const draw=async()=>{
    if(!b.parentNode?.open||!b.isConnected||!duration||busy||!video.hidden)return
    const key=revision+'|'+seek.value;if(key===now)return
    now=key
    try{const r=await ask([{command:'INSPECT',args:['scopes','f:'+seek.value]}]);im.src=r.sheet;im.hidden=false;say.textContent=r.remarks.join('. ')||'Nothing stands out.'}catch(e){say.textContent=e.message}
  }
  im.onclick=()=>{$('sheetTitle').textContent='Measuring screens';$('sheetPicture').src=im.src;$('sheetPicture').alt=im.alt;$('sheetNote').textContent=say.textContent;$('sheetDialog').showModal()}
  im.title='Click to enlarge'
  b.parentNode.addEventListener('toggle',draw)
  syncs.push(()=>{clearTimeout(timer);timer=setTimeout(draw,450)})
}
async function whiteBalance(){
  if(!inside(p.clips[selected]))return msg('Put the playhead over the clip first')
  const at=await pickPoint('Click on something that is white or grey in reality. Esc ends it');if(!at)return
  const r=await run([{command:'COLOR',args:['balance',selected,`${at.x},${at.y}`,...frameNow()]}],revision)
  if(r)msg('The colour of the light was taken out')
}

// ---------------------------------------------------------------- export in parts

let partly=null,partsSeen=0
async function partsShow(){
  partsSeen=Date.now()
  try{partly=await ask('PARTS show')}catch{return}
  partsRow()
}
function partsRow(){ // One line with a small square for every part of the film
  const box=$('parts');box.replaceChildren();box.hidden=!partly?.on;if(!partly?.on)return
  const row=node('div','',box,'job'),n=partly.parts.length
  node('b',partly.file,row).title='Finished parts are exported while you go on editing'
  const bar=node('div','',row,'pieces');bar.setAttribute('role','img');bar.setAttribute('aria-label',`${partly.done||0} of ${n} parts are finished`)
  for(const q of partly.parts)node('i','',bar,q.state).title=`${clock(q.from)} to ${clock(q.to)}: ${{done:'finished',exporting:'being exported',waiting:'waits its turn',open:'waits until nothing changes there any more'}[q.state]}`
  node('span',`${partly.done||0} of ${n} parts finished`,row)
  const b=node('button','Finish the film',row,'small');b.title='Exports what is missing and joins everything into one film'
  b.onclick=async()=>{try{const r=await ask('PARTS finish');jobs.set(r.job.id,r.job);showJobs();msg('Finishing the film. You can keep editing');partly={on:false};partsRow()}catch(e){tell(e)}}
  node('button','Stop',row,'small').onclick=async()=>{try{await ask('PARTS stop');partly={on:false};partsRow();msg('Stopped. What is finished is kept')}catch(e){tell(e)}}
}
setInterval(()=>{if(p&&!document.hidden&&!busy&&Date.now()-partsSeen>(partly?.on?2500:15000))partsShow()},1000)
