// The very small timeline: every single picture, the sound in thousandths of a second, and edges that
// move by 0.01 seconds. The engine measures the finished film, and this page only draws the answer.
const FINE={thumbs:54,ruler:20,wave:46,row:26} // Heights in pixels
let fine=null,fineAsked=null,fineBusy=false,edge=null,fineTimer=0
const fineOn=()=>!$('fine').hidden
const fineWide=()=>+$('fineWide').value
const ms=v=>(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(Math.abs(v)<10?1:0)+' ms'

async function showFine(on=$('fine').hidden){
  if(on&&!duration)return msg('Add a clip first')
  if(on&&!$('curves').hidden)await showCurves(false)
  $('fine').hidden=!on;$('fineOpen').setAttribute('aria-pressed',String(on))
  if(on){fine=null;edge=null;await lookClosely();$('fine').scrollIntoView({block:'nearest'})}
}
$('fineOpen').onclick=()=>showFine();$('fineClose').onclick=()=>showFine(false)
$('fineWide').onchange=()=>{keep({fineWide:$('fineWide').value});lookClosely()}
if(['0.5','1','2','4'].includes(kept.fineWide))$('fineWide').value=kept.fineWide

function fineSoon(){if(fineOn()){clearTimeout(fineTimer);fineTimer=setTimeout(lookClosely,220)}}
function fineMoved(){ // The playhead has moved. Only a new stretch needs new measurements
  if(!fineOn())return
  if(!fine||fine.revision!==revision||here()<fine.start+.12*(fine.end-fine.start)&&fine.start>0||here()>fine.end-.12*(fine.end-fine.start)&&fine.end<duration-1e-3)fineSoon()
  drawFine()
}
async function lookClosely(){ // One look at a time. Meanwhile only the newest wish counts
  const wide=Math.min(fineWide(),duration),a=clamp(here()-wide/2,0,Math.max(0,duration-wide))
  fineAsked=[+a.toFixed(4),+(a+wide).toFixed(4)]
  if(fineBusy)return
  fineBusy=true;$('fine').classList.add('looking')
  try{
    while(fineAsked){
      const [x,y]=fineAsked,now=revision;fineAsked=null
      const d=await ask(`INSPECT detail ${x} ${y} --thumbs`),pictures=await Promise.all(d.thumbs.map(src=>{const im=new Image();im.src=src;return im.decode().then(()=>im,()=>null)}))
      fine={...d,images:pictures,revision:now}
      if(edge&&!fine.edges.some(e=>e.clip===edge.clip&&e.what===edge.what))edge=null
      if(now!==revision)fineAsked??=[x,y] // Somebody has edited meanwhile
      drawFine();fineWords()
    }
  }catch(e){$('fineNote').textContent=e.message}finally{fineBusy=false;$('fine').classList.remove('looking')}
}

function fineRows(){ // Clips in this stretch, by row, in the order of the big timeline
  const out=[]
  for(const [id] of rowsInOrder()){
    const mine=Object.entries(p.clips).filter(([,c])=>c.track===id&&c.at<fine.end&&c.at+c.dur>fine.start)
    if(mine.length&&id!=='fx-all')out.push([id,mine])
  }
  return out.slice(0,5)
}
function drawFine(){
  if(!fine||!p||!fineOn())return
  const c=$('fineCanvas'),w=Math.max(200,$('fineView').clientWidth),rows=fineRows(),h=FINE.thumbs+FINE.ruler+FINE.wave+rows.length*FINE.row+4,r=Math.min(2,devicePixelRatio||1)
  $('fineView').style.height=h+'px';c.width=w*r;c.height=h*r;c.style.width=w+'px';c.style.height=h+'px'
  const g=c.getContext('2d'),k=w/(fine.end-fine.start),X=t=>(t-fine.start)*k,f=1/fine.fps;g.scale(r,r)
  g.font='11px "Segoe UI",system-ui,sans-serif'
  // Every picture, at its time
  const slot=f*k,every=Math.max(1,Math.ceil(9/slot)),marked=new Set(fine.edges.map(e=>e.picture))
  fine.pictures.forEach(([n,t,,,mark],i)=>{
    if(i%every&&!marked.has(n)&&!mark)return
    const im=fine.images[i],x=X(t),size=slot*every
    if(im){
      const show=Math.min(im.width,im.height*size/FINE.thumbs)
      g.drawImage(im,(im.width-show)/2,0,show,im.height,x,0,Math.max(1,size-(slot>4?1:0)),FINE.thumbs)
    }
    if(mark){g.fillStyle=mark==='repeat'?'#98a5b2':'#ff7b6b';g.fillRect(x,FINE.thumbs-4,Math.max(3,size-1),4)}
  })
  // A ruler of hundredths
  let y=FINE.thumbs
  const big=[.05,.1,.2,.5,1].find(s=>s*k>=58)||1
  for(let i=Math.ceil(fine.start*100-1e-6);i<=fine.end*100+1e-6;i++){
    const t=i/100,main=Math.abs(t/big-Math.round(t/big))<1e-6
    if(!main&&.01*k<3)continue
    g.fillStyle=main?'#98a5b2':'#4a5560';g.fillRect(X(t),y+(main?9:14),1,main?11:6)
    if(main)g.fillText(t.toFixed(2),X(t)+3,y+10)
  }
  y+=FINE.ruler
  // The sound, the beat and the hits
  if(fine.wave){
    const top=Math.max(40,...fine.wave),n=fine.wave.length;g.fillStyle='#a9ecd0'
    for(let x=0;x<w;x++){let v=0;for(let i=Math.floor(x/w*n);i<=Math.min(n-1,Math.floor((x+1)/w*n));i++)v=Math.max(v,fine.wave[i]);const q=v/top*FINE.wave*.46;g.fillRect(x,y+FINE.wave/2-q,1,2*q+.6)}
  }else{g.fillStyle='#98a5b2';g.fillText('No sound here',6,y+FINE.wave/2+4)}
  for(const [t,strength] of fine.hits||[]){g.fillStyle='#ffc857';g.fillRect(X(t),y+FINE.wave-4-14*strength,1.5,4+14*strength)}
  for(const t of fine.beats||[]){g.fillStyle='#81f2c3';g.fillRect(X(t)-.5,FINE.thumbs+8,1.5,h-FINE.thumbs-8)
    g.fillStyle='#0e1217';g.fillRect(X(t)+2,y,29,14);g.fillStyle='#81f2c3';g.fillText('beat',X(t)+5,y+11)}
  y+=FINE.wave
  for(const [row,mine] of rows){
    const kind=p.tracks[row].type,tone=kind==='audio'?'#28604a':kind==='text'?'#5b4580':'#2f3a46'
    for(const [id,q] of mine){
      const a=Math.max(0,X(q.at)),b=Math.min(w,X(q.at+q.dur));if(b-a<1)continue
      const chip=a>0&&fine.edges.some(e=>e.clip===id&&!/^(effect|time)/.test(e.what)) // A button lies over the beginning
      g.fillStyle=tone;g.beginPath();g.roundRect(a+.5,y+2,Math.max(1,b-a-1),FINE.row-4,3);g.fill()
      g.save();g.beginPath();g.rect(a,y,b-a,FINE.row);g.clip();g.fillStyle='#e7ecf0';g.fillText(q.text||q.formula?.tex||id,a+(chip?80:7),y+17);g.restore()
      if(edge?.clip===id){g.strokeStyle='#81f2c3';g.beginPath();g.roundRect(a+1,y+2.5,Math.max(1,b-a-2),FINE.row-5,3);g.stroke()}
    }
    y+=FINE.row
  }
  const at=X(here());if(at>=0&&at<=w){g.fillStyle='#ffffff';g.fillRect(at-.5,0,1.5,h)}
  fineEdges(X,w,rows)
}
function fineEdges(X,w,rows){ // The edges are buttons, so that they can also be reached with the keyboard
  const box=$('fineEdges'),old=new Map([...box.children].map(b=>[b.dataset.key,b])),seen=new Set()
  for(const e of fine.edges){
    const row=rows.findIndex(([,mine])=>mine.some(([k])=>k===e.clip));if(row<0||/^(effect|time)/.test(e.what))continue
    const key=e.clip+'|'+e.what,x=X(p.clips[e.clip]?.at??e.at);seen.add(key)
    let b=old.get(key)
    if(!b){b=document.createElement('button');b.type='button';b.className='edge';b.dataset.key=key;box.append(b)}
    b.style.left=x+'px';b.style.top=FINE.thumbs+FINE.ruler+FINE.wave+row*FINE.row+'px'
    b.textContent=e.beat_ms===undefined?'':ms(e.beat_ms);b.classList.toggle('flip',x>w-90);b.classList.toggle('good',e.beat_ms!==undefined&&Math.abs(e.beat_ms)<=500/fine.fps+.6)
    b.setAttribute('aria-pressed',String(edge?.clip===e.clip&&edge.what===e.what));b.title=`Beginning of ${e.clip} at ${e.at.toFixed(3)} s. Drag it, or use the buttons below`
    b.onclick=()=>{edge=e;drawFine();fineWords()}
    b.onpointerdown=d=>dragEdge(d,b,e)
  }
  for(const [key,b] of old)if(!seen.has(key))b.remove()
}
function dragEdge(d,b,e){
  if(d.button)return
  const k=$('fineView').clientWidth/(fine.end-fine.start),from=parseFloat(b.style.left);let by=0
  b.setPointerCapture(d.pointerId)
  b.onpointermove=m=>{by=Math.round((m.clientX-d.clientX)/k*100)/100;b.style.left=from+by*k+'px';msg(`${e.clip}: ${by>=0?'+':'−'}${Math.abs(by).toFixed(2)} s`)}
  b.onpointerup=b.onpointercancel=u=>{b.onpointermove=b.onpointerup=b.onpointercancel=null;edge=e;if(by&&u.type==='pointerup')nudgeEdge(by.toFixed(2));else drawFine();fineWords()}
}
function fineWords(){
  const d=fine;if(!d)return
  $('fineSpan').textContent=`${d.start.toFixed(2)} to ${d.end.toFixed(2)} s, one picture lasts ${d.picture_ms.toFixed(1)} ms`+(d.bpm?`, ${+d.bpm.toFixed(2)} beats a minute`:'')
  $('fineBeat').hidden=!!d.beats;$('fineAll').disabled=!d.beats
  const e=edge&&d.edges.find(x=>x.clip===edge.clip&&x.what===edge.what);if(e)edge=e
  for(const b of $('fineSteps').querySelectorAll('button'))b.disabled=!e
  $('fineSnap').disabled=!e||!d.beats
  const c=e&&p.clips[e.clip]
  $('fineEdge').textContent=e?`${c?.text||e.clip} begins at ${e.at.toFixed(3)} s`+(e.beat_ms===undefined?'':Math.abs(e.beat_ms)<1?', exactly on the beat':`, ${Math.abs(e.beat_ms).toFixed(0)} ms ${e.beat_ms>0?'after':'before'} the beat`):'Choose an edge to move it by very small steps'
  const box=$('fineNote');box.replaceChildren()
  for(const r of d.remarks.slice(0,4)){
    const line=node('div','',box,'line'),b=node('button',r.message,line,'quiet');b.onclick=()=>goTo(r.at)
    if(r.script)node('button','Do it',line,'small').onclick=()=>run(r.script,revision)
  }
}
async function nudgeEdge(by){
  if(!edge)return
  const r=await run([{command:'CLIP',args:['nudge',edge.clip,'start','BY',by]}],revision)
  if(!r)return drawFine()
  const w=r.warnings?.find(w=>w.code==='between_frames');if(w)msg(w.message)
}
for(const [id,by] of [['fineBack','-1f'],['fineLess','-10ms'],['fineMore','10ms'],['fineOn1','1f']])$(id).onclick=()=>nudgeEdge(by)
$('fineSnap').onclick=()=>edge&&run([{command:'SYNC',args:['fix',edge.clip,'WITHIN','0.5']}],revision).then(r=>{if(r)told(r)})
$('fineBeat').onclick=()=>run('SYNC beats',revision).then(r=>{if(r){const b=r.results[0];msg(`${b.bpm} beats a minute${b.steady?'':' on average'}, found in ${b.clip}`)}})
$('fineAll').onclick=()=>run('SYNC fix',revision).then(r=>{if(r)told(r)})
function told(r){const d=r.results.at(-1),n=d.moved?.length||0;msg(n?`${n} ${n>1?'edges':'edge'} moved. The largest distance to the beat is now ${d.after.largest_ms} ms`:'Everything that can move lies on the beat already'+(d.stay?.length?'. '+d.stay[0].reason:''))}
$('fineCanvas').onclick=e=>{const b=$('fineCanvas').getBoundingClientRect();goTo(fine.start+(e.clientX-b.left)/b.width*(fine.end-fine.start)-.5/p.fps)}
$('fine').addEventListener('keydown',e=>{
  if(!edge||e.target.matches('select,input')||!/^Arrow(Left|Right)$/.test(e.key))return
  e.preventDefault();e.stopPropagation();nudgeEdge((e.key==='ArrowLeft'?'-':'')+(e.shiftKey?'10ms':'1f'))
})
new ResizeObserver(()=>drawFine()).observe($('fineView'))
