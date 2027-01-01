// The timeline: rows, film strips, waveforms, dragging, trimming, snapping and dropping.
const scroller=$('scroller'),tracks=$('tracks')
let span=5 // Seconds from the left to the right end of the rows
const lane=()=>$('ruler').clientWidth||1,pps=()=>lane()/span
const onGrid=t=>{const n=t*p.fps,r=Math.round(n);return Math.abs(n-r)<1e-3?'f:'+r:String(+t.toFixed(6))}
const chosen=()=>[...new Set([selected,...also])].filter(k=>p?.clips[k])
const isSound=k=>p.tracks[k]?.type==='audio'
const mainRow=()=>Object.keys(p.tracks).find(k=>!isSound(k)) // The lowest row with pictures
const closing=k=>kept.ripple&&k===mainRow() // Whether edits on this row close gaps
const unused=(base,taken)=>{base=(base.replace(/[^\p{L}\p{N}_.-]+/gu,'-').replace(/-{2,}/g,'-').replace(/^-+|-+$/g,'')||'clip').slice(0,40);let k=base;for(let i=2;k in taken;i++)k=base+'-'+i;return k}

function rowsInOrder(){ // Upper rows cover lower ones. Sound comes last
  const all=Object.entries(p.tracks)
  return [...all.filter(([,t])=>t.type!=='audio').reverse(),...all.filter(([,t])=>t.type==='audio')]
}
function draw(){
  $('project').textContent=p.name;$('project').title=p.name+': versions, history and name'
  $('spec').textContent=p.width+' × '+p.height+', '+Number(p.fps.toFixed(3))+' fps'
  $('length').textContent='of '+clock(duration)
  span=Math.max(3,duration*1.04+.4) // Room to put something behind the last clip
  seek.max=lastFrame()
  const held=document.activeElement?.closest?.('.clip')?.dataset.clip,all=Object.entries(p.clips)
  tracks.replaceChildren()
  for(const [id,tr] of rowsInOrder()){
    const mine=all.filter(([,c])=>c.track===id),film=mine.some(([,c])=>c.kind==='clip'),sound=tr.type==='audio'
    const row=node('div','',tracks,'row '+(sound?'audio':film||id===mainRow()?'video':'thin')+(tr.hide||tr.mute&&sound?' shut':''));row.dataset.track=id
    const top=node('div','',row,'head'),name=id==='fx-all'?'Effects':id
    node('span',name,top).title=name
    const flip=(what,on,off,words)=>{const b=iconButton(tr[what]?on:off,words+' '+name,top,()=>run([{command:'TRACK',args:[what,id,tr[what]?'off':'on']}]));b.setAttribute('aria-pressed',String(!!tr[what]))}
    if(!mine.length&&!['T1','A1',mainRow()].includes(id))iconButton('x','Remove the empty row '+name,top,()=>run([{command:'TRACK',args:['drop',id]}]))
    if(!sound)flip('hide','eye-off','eye','Hide row')
    if(sound||mine.some(([,c])=>p.assets[c.asset]?.audio))flip('mute','sound-off','sound','Silence row')
    flip('lock','lock','unlock','Lock row')
    const line=node('div','',row,'lane')
    for(const [k,c] of mine)clipOn(line,k,c,sound)
  }
  const marks=$('marks');marks.replaceChildren()
  for(const [k,t] of Object.entries(p.markers)){
    if(t>span)continue
    const m=node('button','',marks,'marker');m.dataset.name=k;m.title=k+' at '+t.toFixed(2)+' s. Double-click to remove';m.setAttribute('aria-label','Marker '+k);m.style.left=100*t/span+'%'
    m.onclick=()=>goTo(t);m.ondblclick=()=>run([{command:'MARKER',args:['drop',k]}])
    m.onkeydown=e=>{if(e.key==='Delete'){e.stopPropagation();m.ondblclick()}}
  }
  $('empty').hidden=!!duration
  const c=p.clips[selected];$('split').disabled=!duration;$('remove').disabled=$('edit').disabled=!c
  if(held&&p.clips[held])tracks.querySelector(`[data-clip="${CSS.escape(held)}"]`)?.focus({preventScroll:true})
  panels();time(+seek.value);ruler();strips();drawCurves();fineSoon();dressed()
}
function clipOn(line,k,c,sound){
  const a=p.assets[c.asset],film=c.kind==='clip'&&!sound,words=c.text||c.formula?.tex||k
  const el=node('button','',line,'clip '+(sound?'audio':c.formula?'text':c.kind)+(film?' footage':'')+(k===selected||also.has(k)?' selected':''))
  el.type='button';el.dataset.clip=k;el.title=`${k}, ${c.at.toFixed(2)} to ${(c.at+c.dur).toFixed(2)} s`+(c.by?`. Made by ${editor(c.by)}`:'')
  if(seatOf(c.by))el.dataset.seat=seatOf(c.by)
  if(coming.has(k))el.classList.add('coming')
  el.setAttribute('aria-label',`${words}, ${sound?'sound':c.kind==='clip'?'film':c.kind}, from ${c.at.toFixed(1)} to ${(c.at+c.dur).toFixed(1)} seconds`)
  if(k===selected)el.setAttribute('aria-current','true')
  el.style.left=100*c.at/span+'%';el.style.width=100*c.dur/span+'%'
  if(a)el.append(document.createElement('canvas'))
  node('span',words,el,'name')
  for(const t of new Set(Object.values(c.keys||{}).flat().map(e=>e[0]-c.offset)))
    if(t>=0&&t<=c.dur)node('i','',el,'key').style.left=100*t/c.dur+'%'
  node('span','',el,'handle left').title='Drag to change the beginning';node('span','',el,'handle right').title='Drag to change the end'
  el.onpointerdown=e=>grab(e,el,k,c)
  el.addEventListener('touchmove',e=>{if(el.classList.contains('lifted'))e.preventDefault()},{passive:false})
  el.onclick=e=>{if(!el.dragged)choose(k,e)}
}
function choose(k,e){
  if(e?.shiftKey||e?.ctrlKey||e?.metaKey){
    if(k===selected)[selected]=also,also.delete(selected)
    else if(also.has(k))also.delete(k);else if(selected)also.add(k);else selected=k
  }else{selected=k;also.clear()}
  draw();outline();msg(k?'Chosen: '+chosen().join(', '):'Nothing is chosen')
}

// ---------------------------------------------------------------- moving and trimming

function room(c){ // Seconds of hidden footage before and after a clip
  const a=p.assets[c.asset],hidden=[c.offset,c.span-c.offset-c.dur]
  if(c.remap||c.freeze||c.sequence||c.reverse)return hidden
  if(c.kind!=='clip'||a.still)return [1e9,1e9]
  const rate=c.length/c.span
  return [hidden[0]+c.in/rate,hidden[1]+(a.duration-c.in-c.length)/rate]
}
function magnets(skip){ // Times that edges are pulled to
  const out=[0,here(),...Object.values(p.markers),...(p.beats||[])]
  for(const [k,c] of Object.entries(p.clips))if(!skip.includes(k)&&!c.follow)out.push(c.at,c.at+c.dur)
  return out
}
function pull(edges,points,e){ // The shortest way from one of the edges to a magnet
  if(kept.snap===false||e.altKey)return null
  let best=null
  for(const t of edges)for(const q of points)if(Math.abs(q-t)*pps()<8&&(best===null||Math.abs(q-t)<Math.abs(best.by)))best={by:q-t,at:q}
  return best
}
function guide(t,wide=false){const g=$('guide');g.hidden=t===null;g.className=wide?'room':'';if(t!==null)g.style.left=100*t/span+'%'}
function cutNear(k,row,t){ // The same rule as INSERT in the engine
  const cuts=Object.entries(p.clips).filter(([j,c])=>j!==k&&c.track===row).map(([,c])=>[c.at,c.at+c.dur]),in_=cuts.find(([a,b])=>a<t&&t<b)
  if(in_)return t-in_[0]<in_[1]-t?in_[0]:in_[1]
  return Math.min(t,Math.max(0,...cuts.map(c=>c[1])))
}
const timeAt=x=>Math.max(0,(x-$('ruler').getBoundingClientRect().left)/pps())
function rowAt(y){return [...tracks.children].find(r=>{const b=r.getBoundingClientRect();return y>=b.top&&y<b.bottom})?.dataset.track}
function lit(row){for(const r of tracks.children)r.classList.toggle('target',r.dataset.track===row)}
function edgeScroll(x){const b=scroller.getBoundingClientRect();if(x>b.right-30)scroller.scrollLeft+=12;else if(x<b.left+$('ruler').offsetLeft+30)scroller.scrollLeft-=12}

function grab(e,el,k,c){
  if(e.button)return
  const side=e.target.classList.contains('left')?'left':e.target.classList.contains('right')?'right':null
  if(p.tracks[c.track].lock)return msg('Row '+c.track+' is locked')
  if(e.pointerType!=='touch'||side)return drag(e,el,k,c,side)
  // A swipe scrolls. Holding still for a moment lifts the clip.
  const hold=setTimeout(()=>{el.classList.add('lifted');navigator.vibrate?.(15);drag(e,el,k,c,null)},260)
  el.onpointermove=m=>{if(Math.hypot(m.clientX-e.clientX,m.clientY-e.clientY)>8)clearTimeout(hold)}
  el.onpointerup=el.onpointercancel=()=>clearTimeout(hold)
}
function drag(e,el,k,c,side){
  const f=1/p.fps,start=c.at,end=c.at+c.dur,scroll=scroller.scrollLeft,scale=pps(),spare=room(c),round=t=>Math.round(t*p.fps)/p.fps
  const team=!side&&chosen().includes(k)?chosen():[k],points=magnets(team),many=team.length>1
  let a=start,b=end,row=c.track,cut=null,moved=false
  try{el.setPointerCapture(e.pointerId)}catch{}
  const show=()=>{
    if(many){for(const j of team){const other=tracks.querySelector(`[data-clip="${CSS.escape(j)}"]`);if(other)other.style.left=100*(p.clips[j].at+a-start)/span+'%'}}
    else el.style.left=100*a/span+'%'
    el.style.width=100*(b-a)/span+'%'
  }
  const stop=()=>{el.onpointermove=el.onpointerup=el.onpointercancel=null;el.classList.remove('lifted');guide(null);lit(null)}
  el.onpointermove=m=>{
    if(!moved&&Math.abs(m.clientX-e.clientX)<4&&Math.abs(m.clientY-e.clientY)<6)return
    moved=true;el.classList.add('lifted');edgeScroll(m.clientX);guide(null)
    const by=(m.clientX-e.clientX+scroller.scrollLeft-scroll)/scale
    if(side){
      let t=round((side==='left'?start:end)+by),near=pull([t],points,m)
      if(near)t=near.at
      if(side==='left')a=clamp(t,Math.max(0,start-spare[0]),end-f);else b=clamp(t,start+f,end+spare[1])
      if(near&&(side==='left'?a:b)===near.at)guide(near.at)
      msg(`${k}: ${(b-a).toFixed(2)} s, ${b-a>c.dur?'+':''}${(b-a-c.dur).toFixed(2)}`)
    }else{
      const under=many?null:rowAt(m.clientY);row=under&&isSound(under)===isSound(c.track)&&!p.tracks[under].lock&&under!=='fx-all'?under:c.track
      lit(row===c.track?null:row)
      const low=Math.min(...team.map(j=>p.clips[j].at))
      let d=Math.max(-low,round(by));cut=null
      if(!many&&closing(row)){cut=row===c.track&&timeAt(m.clientX)>start&&timeAt(m.clientX)<end?start:cutNear(k,row,timeAt(m.clientX));guide(cut,true)}
      else{const near=pull([start+d,end+d],points,m);if(near&&start+d+near.by>=0){d+=near.by;guide(near.at)}}
      a=start+d;b=end+d
      msg(cut===null?`${k} at ${a.toFixed(2)} s${row===c.track?'':', row '+row}`:`${k} goes to ${cut.toFixed(2)} s. The rest makes room`)
    }
    show()
  }
  el.onpointercancel=()=>{stop();draw()}
  el.onpointerup=()=>{
    stop()
    if(!moved)return
    el.dragged=true;if(!team.includes(selected)||!many){selected=k;also.clear()}
    const same=side?a===start&&b===end:row===c.track&&(cut!==null?cut===start||Math.abs(cut-end)<1e-6:a===start)
    if(same)return draw()
    const on=row===c.track?[]:['ON',row]
    run(side?[{command:'CLIP',args:['trim',k,onGrid(a),onGrid(b),...(closing(c.track)?['RIPPLE','all']:[])]}]
      :cut!==null?[{command:'CLIP',args:['move',k,'AT',onGrid(cut),...on,'INSERT','all']}]
      :team.map(j=>({command:'CLIP',args:['move',j,'AT',onGrid(p.clips[j].at+a-start),...on]})),revision).then(r=>{if(!r)draw()})
  }
}

// ---------------------------------------------------------------- playhead, ruler, zoom

function needle(){const x=100*here()/span+'%';$('needle').style.left=x;$('flag').style.left=x}
$('ruler').onpointerdown=e=>{
  if(e.button||!duration)return
  const set=m=>{edgeScroll(m.clientX);const t=timeAt(m.clientX),near=m.shiftKey?pull([t],magnets([]).filter(q=>q!==here()),m):null;const n=Math.min(lastFrame(),Math.round((near?near.at:t)*p.fps));if(n!==+seek.value||!video.hidden){seek.value=n;seek.oninput()}}
  $('ruler').setPointerCapture(e.pointerId);set(e);seek.focus({preventScroll:true})
  $('ruler').onpointermove=set;$('ruler').onpointerup=$('ruler').onpointercancel=()=>{$('ruler').onpointermove=null}
}
function ruler(){
  const c=$('ticks'),w=Math.max(1,scroller.clientWidth-$('ruler').offsetLeft),r=devicePixelRatio||1,k=pps(),from=scroller.scrollLeft/k
  c.width=w*r;c.height=24*r;c.style.width=w+'px'
  const g=c.getContext('2d'),fps=p?.fps||30;g.scale(r,r);g.font='11px "Segoe UI",system-ui,sans-serif';g.fillStyle='#98a5b2';g.strokeStyle='#4a5560'
  const steps=[1/fps,2/fps,5/fps,10/fps,.5,1,2,5,10,15,30,60,120,300,600,1800,3600],big=steps.find(s=>s*k>=64&&(s>=.5||.5*k>420))||3600, // Single frames only when there is much room
    small=big/(big>=1&&big<2?4:big===2/fps||big===1/fps?1:5)
  g.beginPath()
  for(let i=Math.floor(from/small);i*small<=from+w/k;i++){const x=Math.round((i*small-from)*k)+.5;g.moveTo(x,24);g.lineTo(x,Math.abs(i*small/big-Math.round(i*small/big))<1e-6?14:20)}
  g.stroke()
  for(let i=Math.floor(from/big);i*big<=from+w/k;i++){
    const t=i*big,s=Math.floor(t+1e-6),f=Math.round((t-s)*fps)
    g.fillText(big===.5?s+(f?'.5':'.0'):big<1?(f?'+'+f:s+' s'):Math.floor(t/60)+':'+String(Math.round(t%60)).padStart(2,'0'),(t-from)*k+4,12)
  }
}
const most=()=>Math.max(4,span*(p?.fps||30)*14/Math.max(1,scroller.clientWidth-$('ruler').offsetLeft)) // One frame can become 14 pixels wide
function zoomTo(share,t=here()){
  const x=t*pps()-scroller.scrollLeft
  $('zoom').value=clamp(share,0,100);$('timeline').style.setProperty('--zoom',most()**($('zoom').value/100))
  scroller.scrollLeft=t*pps()-x;ruler();strips();hands(true)
}
$('zoom').oninput=()=>zoomTo(+$('zoom').value)
$('zoomIn').onclick=()=>zoomTo(+$('zoom').value+12);$('zoomOut').onclick=()=>zoomTo(+$('zoom').value-12);$('zoomFit').onclick=()=>zoomTo(0)
scroller.addEventListener('wheel',e=>{
  if(e.ctrlKey||e.metaKey){e.preventDefault();zoomTo(+$('zoom').value-Math.sign(e.deltaY)*6,timeAt(e.clientX))}
  else if(e.shiftKey||!e.deltaX&&scroller.scrollHeight<=scroller.clientHeight+1){scroller.scrollLeft+=e.deltaY;e.preventDefault()}
},{passive:false})
let pinch=null // Two fingers zoom
scroller.addEventListener('touchstart',e=>{if(e.touches.length===2)pinch={gap:Math.abs(e.touches[0].clientX-e.touches[1].clientX)||1,from:+$('zoom').value,at:timeAt((e.touches[0].clientX+e.touches[1].clientX)/2)}},{passive:true})
scroller.addEventListener('touchmove',e=>{if(pinch&&e.touches.length===2){e.preventDefault();zoomTo(pinch.from+100*Math.log(Math.abs(e.touches[0].clientX-e.touches[1].clientX)/pinch.gap)/Math.log(most()),pinch.at)}},{passive:false})
scroller.addEventListener('touchend',()=>{pinch=null})
let painting=0
scroller.onscroll=()=>{painting||=requestAnimationFrame(()=>{painting=0;ruler();strips();hands(true)})}
new ResizeObserver(()=>{if(p){ruler();strips();hands(true)}}).observe(scroller)
function reveal(){ // Keep the playhead in sight while playing
  const x=here()*pps()-scroller.scrollLeft,w=scroller.clientWidth-$('ruler').offsetLeft
  if(x<0||x>w-20)scroller.scrollLeft=here()*pps()-w*.1
}

// ---------------------------------------------------------------- film strips and waveforms

// Facts about files come one at a time, so that a large library does not load the computer.
const media=new Map();let queue=Promise.resolve()
function factsOf(name){
  if(!media.has(name)){
    const row={};media.set(name,row)
    queue=queue.then(async()=>{
      try{
        row.facts=await api('/media/'+encodeURIComponent(name))
        if(row.facts.tiles){
          const im=new Image();im.src=`/media/${encodeURIComponent(name)}/strip?v=${row.facts.version}`
          await im.decode();row.image=im
        }
      }catch(e){row.failed=e.message}
      strips();card(name)
    })
  }
  return media.get(name)
}
const fileOf=id=>p.assets[id]?.path.split('/').pop()
const onCurve=(rows,t)=>{
  if(t<=rows[0][0])return rows[0][1]
  for(let i=1;i<rows.length;i++)if(t<=rows[i][0])return rows[i-1][1]+(rows[i][1]-rows[i-1][1])*easing((t-rows[i-1][0])/(rows[i][0]-rows[i-1][0]),rows[i][2])
  return rows.at(-1)[1]
}
function sourceAt(c,t){ // Seconds in the file at t seconds after the visible beginning
  let u=(c.offset+t)/c.span
  if(c.remap)u=onCurve(c.remap,u)
  if(c.reverse)u=1-u
  return c.in+clamp(u,0,1)*c.length
}
function strips(){
  if(!p)return
  const k=pps(),wide=scroller.clientWidth,from=scroller.scrollLeft/k-.2,to=(scroller.scrollLeft+wide)/k+.2,r=Math.min(1.5,devicePixelRatio||1)
  for(const el of tracks.querySelectorAll('.clip')){
    const c=p.clips[el.dataset.clip],cv=el.querySelector('canvas');if(!c||!cv)continue
    const a=Math.max(c.at,from),b=Math.min(c.at+c.dur,to);cv.hidden=b<=a
    if(cv.hidden)continue
    const {facts:d,image}=factsOf(fileOf(c.asset)),w=Math.max(1,(b-a)*k),h=el.clientHeight
    cv.style.left=(a-c.at)*k+'px';cv.style.width=w+'px';cv.width=Math.ceil(w*r);cv.height=Math.ceil(h*r)
    if(!d)continue
    const g=cv.getContext('2d'),sound=isSound(c.track);g.scale(r,r)
    if(image&&!sound){
      const tw=d.tile[0]*h/d.tile[1],first=Math.floor((a-c.at)*k/tw)
      for(let i=first;i*tw<(a-c.at)*k+w;i++){
        const t=clamp((i+.5)*tw/k,0,c.dur),n=d.still?0:Math.min(d.tiles-1,Math.floor(sourceAt(c,t)/d.duration*d.tiles))
        g.drawImage(image,n*d.tile[0],0,d.tile[0],d.tile[1],i*tw-(a-c.at)*k,0,tw,h)
      }
    }
    if(d.peaks&&!c.mute){
      const v=d.peaks.values,rate=d.peaks.rate,base=sound?h/2:h,tall=sound?h*.46:h*.32,gain=c.keys?.volume?1:c.volume??1
      if(!sound){g.fillStyle='#0b0e1180';g.fillRect(0,h-tall-1,w,tall+1)}
      g.fillStyle=sound?'#a9ecd0':'#9fd4f2'
      for(let x=0;x<w;x+=2){
        const t=a-c.at+x/k;let i=Math.floor(sourceAt(c,t)*rate),j=Math.floor(sourceAt(c,Math.min(c.dur,t+2/k))*rate),top=0
        if(j<i)[i,j]=[j,i]
        for(let n=i;n<=j;n++)top=Math.max(top,v[n]||0)
        const y=Math.min(1,top/255*gain)**.7*tall
        sound?g.fillRect(x,base-y,1.4,2*y+.6):g.fillRect(x,base-y,1.4,y)
      }
    }
    // Entrances, exits and fades as the ramps that they are
    g.fillStyle='#0b0e11a0';g.strokeStyle='#ffffffb0'
    const ramp=(len,end)=>{
      if(!len)return
      const x0=((end?c.dur-len:0)-(a-c.at))*k,x1=x0+len*k;g.beginPath()
      end?(g.moveTo(x0,0),g.lineTo(x1,0),g.lineTo(x1,h)):(g.moveTo(x1,0),g.lineTo(x0,0),g.lineTo(x0,h))
      g.fill();g.beginPath();g.moveTo(x0,end?0:h);g.lineTo(x1,end?h:0);g.stroke()
    }
    const atEnds=c.ends==='visible'
    if(atEnds||c.offset<1e-6)ramp(Math.max(c.fadein||0,sound?0:c.intro?.[1]||0),false)
    if(atEnds||c.span-c.offset-c.dur<1e-6)ramp(Math.max(c.fadeout||0,sound?0:c.outro?.[1]||0),true)
  }
}

// ---------------------------------------------------------------- dropping files

let carried=null // The library file that is being dragged
function aim(e){
  const under=rowAt(e.clientY),sound=carried?.sound,t=timeAt(e.clientX)
  let row=under&&(sound===undefined||isSound(under)===sound)&&!p.tracks[under].lock&&under!=='fx-all'?under:undefined
  if(sound===undefined&&under&&isSound(under))row=undefined
  const to=row??(sound?Object.keys(p.tracks).find(isSound):mainRow())
  if(closing(to))return {track:to,at:cutNear(null,to,t),insert:true}
  const long=carried?.seconds||0,near=pull(long?[t,t+long]:[t],magnets([]),e)
  return {track:to,at:Math.max(0,Math.round((t+(near?.by||0))*p.fps)/p.fps),insert:false}
}
const hasFiles=e=>[...e.dataTransfer?.types||[]].includes('Files')
scroller.ondragover=e=>{
  if(!p||!carried&&!hasFiles(e))return
  e.preventDefault();e.stopPropagation();e.dataTransfer.dropEffect='copy';edgeScroll(e.clientX)
  const s=aim(e),g=$('ghost'),r=[...tracks.children].find(r=>r.dataset.track===s.track);lit(s.track)
  if(s.insert||!r){g.hidden=true;return guide(s.at,s.insert)}
  guide(null);g.hidden=false;Object.assign(g.style,{left:100*s.at/span+'%',width:Math.max(6,(carried?.seconds||2)*pps())+'px',top:r.offsetTop+'px',height:r.offsetHeight+'px'})
}
const clear=()=>{$('ghost').hidden=true;guide(null);lit(null)}
scroller.ondragleave=e=>{if(!scroller.contains(e.relatedTarget))clear()}
scroller.ondrop=e=>{
  if(!p||!carried&&!hasFiles(e))return
  e.preventDefault();e.stopPropagation()
  const spot=aim(e),files=[...e.dataTransfer.files],name=carried?.name;clear();carried=null
  if(name)addFile(name,spot);else take(files,spot)
}
addEventListener('dragover',e=>{if(hasFiles(e)){e.preventDefault();e.dataTransfer.dropEffect='copy'}})
addEventListener('drop',e=>{if(hasFiles(e)){e.preventDefault();take([...e.dataTransfer.files])}})

// ---------------------------------------------------------------- tools and keys

$('split').onclick=()=>{
  // Without a choice, the shot under the playhead on the main row is cut
  const t=here(),in_=c=>c&&c.at<t-1e-6&&t<c.at+c.dur-1e-6,k=in_(p.clips[selected])?selected:Object.keys(p.clips).find(k=>p.clips[k].track===mainRow()&&in_(p.clips[k]))
  if(!k)return msg('Put the playhead inside a clip first')
  run([{command:'CLIP',args:['split',k,'AT','f:'+seek.value,'AS',unused(k.replace(/-\d+$/,''),p.clips)]}],revision)
}
$('remove').onclick=()=>{
  const all=chosen();if(!all.length)return msg('Choose a clip first')
  run(all.map(k=>({command:'CLIP',args:closing(p.clips[k].track)?['ripple',k,'all']:['delete',k]})),revision)
}
function trimHere(side){
  const c=p.clips[selected],t=here();if(!c)return msg('Choose a clip first')
  if(t<=c.at||t>=c.at+c.dur)return msg('Put the playhead inside the clip first')
  run([{command:'CLIP',args:['trim',selected,side?onGrid(c.at):'f:'+seek.value,side?'f:'+seek.value:onGrid(c.at+c.dur),...(closing(c.track)?['RIPPLE','all']:[])]}],revision)
}
function copies(ids,at){
  const taken={...p.clips},first=Math.min(...ids.map(k=>p.clips[k].at)),names=[]
  const cmds=ids.map(k=>{
    const c=p.clips[k],n=unused(k.replace(/-\d+$/,''),taken);taken[n]=1;names.push(n)
    return {command:'CLIP',args:['duplicate',k,'AS',n,...(closing(c.track)&&ids.length===1?[...(at===null?[]:['AT',onGrid(at)]),'INSERT','all']:['AT',onGrid(at===null?c.at+c.dur:at+c.at-first)])]}
  })
  run(cmds,revision).then(r=>{if(r)choose(names[0])})
}
let clipboard=[]
const nudge=n=>{const all=chosen();if(!all.length)return msg('Choose a clip first');run(all.map(k=>({command:'CLIP',args:['move',k,'AT',onGrid(Math.max(0,p.clips[k].at+n/p.fps))]})),revision)}
$('mark').onclick=()=>run([{command:'MARKER',args:[unused('mark',{mark:1,...p.markers}).replace('mark-','m')||'m1','AT','f:'+seek.value]}])
$('snap').onclick=()=>{keep({snap:kept.snap===false});toggles();msg(kept.snap?'Edges snap':'Edges move freely')}
$('ripple').onclick=()=>{keep({ripple:!kept.ripple});toggles();msg(kept.ripple?'The main row closes its gaps, and titles go along':'Clips stay where they are')}
function toggles(){$('snap').setAttribute('aria-pressed',String(kept.snap!==false));$('ripple').setAttribute('aria-pressed',String(!!kept.ripple))}
$('track').onchange=()=>{
  const type=$('track').value,letter={video:'V',text:'T',audio:'A'}[type];$('track').selectedIndex=0
  if(!type)return
  let n=1;while(p.tracks[letter+n])n++
  run([{command:'TRACK',args:['add',type,letter+n]}])
}
function cuts(d){
  const all=[0,lastFrame(),...Object.values(p.clips).flatMap(c=>[Math.round(c.at*p.fps),Math.round((c.at+c.dur)*p.fps)])].sort((a,b)=>a-b),n=+seek.value
  const t=d>0?all.find(x=>x>n):all.findLast(x=>x<n);if(t!==undefined)goTo(t/p.fps)
}
const KEYS=[
  ['Space','Play or pause'],['Left, Right','One frame back or on. With Shift one second'],['Up, Down','Previous or next cut'],['Home, End','Beginning or end'],
  ['S','Split at the playhead'],['Q, W','Cut off what is before or after the playhead'],['Delete','Delete the chosen clips'],[', .','Move the chosen clips by one frame. With Shift by ten'],
  ['Ctrl C, Ctrl V, Ctrl D','Copy, paste at the playhead, duplicate'],['Ctrl Z, Ctrl Shift Z','Undo and redo'],['N, R','Snap, Close gaps'],['M','Marker at the playhead'],
  ['T','Add text'],['E','Edit the clip'],['C','Curves'],['D','Very small timeline, steps of 0.01 seconds'],['+, −, F','Zoom in, zoom out, whole film'],['Shift and click','Choose several clips'],['Alt while dragging','Do not snap'],['Esc','Choose nothing']]
const key={
  ' ':()=>play(),arrowleft:e=>goTo(here()-(e.shiftKey?1:1/p.fps)),arrowright:e=>goTo(here()+(e.shiftKey?1:1/p.fps)),arrowup:()=>cuts(-1),arrowdown:()=>cuts(1),home:()=>goTo(0),end:()=>goTo(duration),
  s:()=>$('split').click(),delete:()=>$('remove').onclick(),backspace:()=>$('remove').onclick(),q:()=>trimHere(0),w:()=>trimHere(1),',':()=>nudge(-1),'.':()=>nudge(1),'<':()=>nudge(-10),'>':()=>nudge(10),
  n:()=>$('snap').click(),r:()=>$('ripple').click(),m:()=>$('mark').click(),t:()=>$('addText').click(),e:()=>$('edit').click(),c:()=>$('curve').click(),d:()=>$('fineOpen').click(),
  '+':()=>$('zoomIn').click(),'=':()=>$('zoomIn').click(),'-':()=>$('zoomOut').click(),f:()=>$('zoomFit').click(),escape:()=>choose(undefined),'?':()=>$('help').click()}
const withCtrl={z:e=>$(e.shiftKey?'redo':'undo').click(),y:()=>$('redo').click(),c:()=>{clipboard=chosen();msg(clipboard.length?'Copied. Paste puts it at the playhead':'Choose a clip first')},v:()=>{const all=clipboard.filter(k=>p.clips[k]);all.length?copies(all,here()):msg('Nothing to paste')},d:()=>chosen().length?copies(chosen(),null):msg('Choose a clip first'),a:()=>{const all=Object.keys(p.clips);selected=all[0];also.clear();all.slice(1).forEach(k=>also.add(k));draw()}}
document.addEventListener('keydown',e=>{
  if(!p||e.altKey||e.target.closest('input:not([type=range]):not([type=checkbox]),textarea,select,dialog,pre'))return
  if(e.target.closest('[role=tab],#graph,.wheel,#splitter,#zoom,.dial')&&/^(Arrow|Home|End)/.test(e.key))return
  if(e.target.closest('button:not(.clip),summary,a')&&[' ','Enter'].includes(e.key))return
  const k=e.key.toLowerCase(),act=e.ctrlKey||e.metaKey?withCtrl[k]:key[e.key]||key[k]
  if(!act||(k==='c'&&(e.ctrlKey||e.metaKey)&&String(getSelection())))return
  e.preventDefault();act(e)
})
$('help').onclick=()=>{const l=$('keyList');l.replaceChildren();for(const [k,v] of KEYS){node('dt',k,l);node('dd',v,l)}$('keys').showModal()}
$('keysClose').onclick=()=>$('keys').close()
