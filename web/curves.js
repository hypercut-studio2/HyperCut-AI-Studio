// Motion curve editor. Edits stay local while dragging, then save as one undoable command.
const NAMES={x:'Position X',y:'Position Y (down)',scale:'Size',rotation:'Rotation',opacity:'Opacity',volume:'Volume',time:'Speed ramp',sx:'Stretch X',sy:'Stretch Y',pan:'Sound pan',blur:'Blur'}
const FEELS={linear:'Steady',gentle:'Gentle',soft:'Soft start and stop',dramatic:'Dramatic',snappy:'Snappy arrival',glide:'Long glide',launch:'Launch',late:'Waits, then shoots',whip:'Whip',linger:'Slow in the middle',overshoot:'Overshoot',settle:'Settle',anticipate:'Pull back first',swing:'Pull back and overshoot','ease-in':'Speed up','ease-out':'Slow down','ease-in-out':'Ease both ends',spring:'Spring',elastic:'Elastic',bounce:'Bounce','spring-in':'Trembles, then leaves','elastic-in':'Shakes loose','bounce-in':'Hops, then leaves',steps:'Six steps',hold:'Jump, no movement'}
const CUBICS={linear:[1/3,1/3,2/3,2/3],'ease-in':[1/3,0,2/3,1/3],'ease-out':[1/3,2/3,2/3,1],'ease-in-out':[1/3,0,2/3,1]}
let props={},presets={},rows=[],picked=-1,view=null,shape='',ball=0
const graph=$('graph'),clamp=(v,a,b)=>Math.min(b,Math.max(a,v))

// The same easing functions as engine/model.py. A test compares the two.
function controlsOf(name){
  name=presets[name]||name
  return name.startsWith('bezier(')?name.slice(7,-1).split(',').map(Number):CUBICS[name]
}
function easing(x,name){
  x=clamp(x,0,1);if(x===0||x===1||name==='linear')return x
  if(name==='hold')return 0
  if(name==='spring')return 1-Math.cos(x*12)*Math.exp(-6*x)
  if(name==='elastic')return 1-2**(-10*x)*Math.cos(21*x)
  if(['spring-in','elastic-in','bounce-in'].includes(name))return 1-easing(1-x,name.slice(0,-3))
  if(name==='steps')return Math.floor(6*x+1e-9)/6
  if(name==='bounce')for(const [b,o,h] of [[1,0,0],[2,1.5,.75],[2.5,2.25,.9375],[3,2.625,.984375]])if(x<b/2.75)return 7.5625*(x-o/2.75)**2+h
  const [a,b,c,d]=controlsOf(name),cubic=(t,u,v)=>3*t*(1-t)**2*u+3*t*t*(1-t)*v+t**3
  let lo=0,hi=1,t=.5
  for(let i=0;i<24;i++){t=(lo+hi)/2;cubic(t,a,c)<x?lo=t:hi=t}
  return cubic(t,b,d)
}
function valueAt(t){
  if(!rows.length)return base()
  if(t<=rows[0][0])return rows[0][1]
  for(let i=1;i<rows.length;i++)if(t<=rows[i][0]){
    const [s,a]=rows[i-1],[e,b,name]=rows[i]
    return a+(b-a)*easing((t-s)/(e-s),name)
  }
  return rows.at(-1)[1]
}
const target=()=>p?.clips[selected]
const base=()=>target()?.[$('prop').value]??props[$('prop').value]?.default??0
const open=()=>!$('curves').hidden
const number=v=>String(+v.toFixed(5))

function choices(c){
  const sound=c.kind==='clip'&&p.assets[c.asset].audio,moving=c.kind==='clip'&&!p.assets[c.asset].still&&!c.freeze
  const picture=p.tracks[c.track].type!=='audio',numeric=k=>typeof c.keys[k][0][1]==='number'
  const animated=[...Object.keys(c.keys).filter(numeric),...(c.remap?['time']:[])]
  const common=[...(picture?['x','y','scale','rotation','opacity']:[]),...(sound?['volume','pan']:[]),...(moving?['time']:[])]
  const more=picture?Object.entries(props).filter(([k,v])=>v.type==='number'&&v.default!=null&&(['transform','color','effect'].includes(v.group)||v.group==='type'&&c.kind==='text')).map(([k])=>k):[]
  const seen=new Set(),pick=list=>list.filter(k=>!seen.has(k)&&seen.add(k))
  return [['Moving now',pick(animated)],['Common',pick(common)],['More',pick(more)]]
}
function load(){
  clearTimeout(graph.wait)
  const c=target(),k=$('prop').value
  rows=!c?[]:k==='time'?(c.remap||[]).map(([u,v,e])=>[u*c.span-c.offset,v,e]):(c.keys[k]||[]).map(([t,v,e])=>[t-c.offset,v,e])
  if(picked>=rows.length)picked=rows.length-1
}
function drawCurves(){
  if(!open()||!p||view?.drag)return
  const c=target(),list=$('prop'),was=list.value
  $('curves').classList.toggle('idle',!c)
  $('curvename').textContent=c?(c.text||selected):'Choose a clip in the timeline'
  if(c){
    const groups=choices(c)
    list.replaceChildren(...groups.filter(g=>g[1].length).map(([title,keys])=>{
      const g=document.createElement('optgroup');g.label=title
      for(const k of keys)g.append(new Option(NAMES[k]||k,k))
      return g
    }))
    const all=groups.flatMap(g=>g[1])
    if(all.includes(was)&&shape===selected)list.value=was
    else picked=-1
    if(shape!==selected)shape=selected
  }
  load();view=null;paint()
}
function fit(){
  const c=target(),W=Math.max(280,graph.clientWidth),H=graph.clientHeight||230
  const first=Math.min(0,rows[0]?.[0]??0),last=Math.max(c.dur,rows.at(-1)?.[0]??0)
  let ys=rows.length?Array.from({length:161},(_,i)=>valueAt(first+(last-first)*i/160)):[base()]
  rows.forEach(r=>ys.push(r[1]))
  let lo=Math.min(...ys),hi=Math.max(...ys),gap=hi-lo
  if(gap<1e-6)gap=Math.max(.5,Math.abs(hi)*.5)
  lo-=gap*.22;hi+=gap*.22
  const L=44,R=14,T=12,B=24,A=L+14 // Keys at zero must not cover the axis labels.
  return{W,H,L,R,T,B,lo,hi,first,last,
    X:t=>A+(t-first)/(last-first)*(W-A-R),Y:v=>T+(hi-v)/(hi-lo)*(H-T-B),
    t:x=>first+(x-A)/(W-A-R)*(last-first),v:y=>hi-(y-T)/(H-T-B)*(hi-lo)}
}
function svg(type,attrs,parent=graph){
  const n=document.createElementNS('http://www.w3.org/2000/svg',type)
  for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v)
  parent.append(n);return n
}
function ticks(a,b,n){
  const raw=(b-a)/n,mag=10**Math.floor(Math.log10(raw)),step=[1,2,5,10].find(s=>s*mag>=raw)*mag,out=[]
  for(let v=Math.ceil(a/step)*step;v<=b+1e-9;v+=step)out.push(+v.toFixed(6))
  return out
}
function handle(i,side){
  // side 1 leaves key i, side 2 arrives at key i.
  const j=side===1?i+1:i,seg=rows[j],from=rows[j-1]
  const c=seg&&from&&controlsOf(seg[2]);if(!c)return null
  const [x,y]=side===1?c:c.slice(2)
  return{j,side,t:from[0]+x*(seg[0]-from[0]),v:from[1]+y*(seg[1]-from[1])}
}
function paint(){
  graph.replaceChildren()
  const c=target();for(const id of ['keytime','keyvalue','feel','dropkey','smooth','clearkeys'])$(id).disabled=!c||!rows.length
  $('addkey').disabled=!c;if(!c)return
  const drag=view?.drag;view=drag?view:fit()
  const {W,H,L,R,T,B,X,Y,lo,hi,first,last}=view
  graph.setAttribute('viewBox',`0 0 ${W} ${H}`)
  for(const v of ticks(lo,hi,4)){svg('line',{x1:L,x2:W-R,y1:Y(v),y2:Y(v),class:'rule'});svg('text',{x:L-7,y:Y(v)+4,'text-anchor':'end'}).textContent=v}
  for(const t of ticks(first,last,W/90)){svg('line',{x1:X(t),x2:X(t),y1:T,y2:H-B,class:'rule'});svg('text',{x:X(t),y:H-7,'text-anchor':'middle'}).textContent=t+'s'}
  for(const [a,b] of [[first,0],[c.dur,last]])if(b>a)svg('rect',{x:X(a),y:T,width:X(b)-X(a),height:H-T-B,class:'outside'})
  const n=Math.ceil((W-L-R)/2),pts=Array.from({length:n+1},(_,i)=>{const t=first+(last-first)*i/n;return[t,valueAt(t)]})
  if(rows.length>1){
    const speed=pts.slice(1).map(([t,v],i)=>[t,Math.abs(v-pts[i][1])]),top=Math.max(...speed.map(s=>s[1]),1e-12)
    svg('path',{class:'speed',d:'M'+X(first)+' '+(H-B)+speed.map(([t,s])=>'L'+X(t).toFixed(1)+' '+(H-B-s/top*(H-T-B)*.28).toFixed(1)).join('')+'L'+X(last)+' '+(H-B)+'Z'})
  }
  svg('path',{class:'curve'+(rows.length?'':' flat'),d:'M'+pts.map(([t,v])=>X(t).toFixed(1)+' '+Y(v).toFixed(1)).join('L')})
  svg('line',{id:'curvehead',y1:T,y2:H-B,class:'head'});head()
  if(picked>=0)for(const side of [2,1]){
    const h=handle(picked,side);if(!h)continue
    svg('line',{x1:X(rows[picked][0]),y1:Y(rows[picked][1]),x2:X(h.t),y2:Y(h.v),class:'arm'})
    const dot=svg('circle',{cx:X(h.t),cy:Y(h.v),r:6,class:'grip','data-grip':side});svg('title',{},dot).textContent='Drag to bend the curve'
  }
  rows.forEach((r,i)=>{
    const g=svg('g',{class:'point'+(i===picked?' on':''),'data-key':i,transform:`translate(${X(r[0])} ${Y(r[1])})`})
    svg('circle',{r:15,class:'hit'},g);svg('rect',{x:-6,y:-6,width:12,height:12,transform:'rotate(45)'},g)
  })
  const key=rows[picked];$('keytime').disabled=$('keyvalue').disabled=$('dropkey').disabled=!key
  $('keytime').value=key?number(key[0]):'';$('keyvalue').value=key?number(key[1]):''
  $('smooth').disabled=rows.length<2
  const seg=rows[Math.max(1,picked)],feel=$('feel');feel.disabled=!seg
  feel.value=seg?(seg[2] in FEELS?seg[2]:'custom'):''
  $('curvehint').textContent=!rows.length?'Nothing moves yet. Move the playhead and press Add key. Then do it again at another time, and drag one of the dots.'
    :rows.length===1?'One key so far. Move the playhead and add another to create movement.'
    :picked<0?'Click a dot to select it. Drag it sideways to change when, up or down to change how much.'
    :'Drag the round handles to bend the curve. Steep means fast. Flat means slow. The amber area shows the speed.'
}
function head(){
  const line=$('curvehead'),c=target();if(!line||!c||!view)return
  const x=view.X(clamp(+seek.value/p.fps-c.at,view.first,view.last));line.setAttribute('x1',x);line.setAttribute('x2',x)
}
// Every change replaces the whole curve in one command, so Undo steps back once.
async function commit(command='replace',extra){
  const id=selected+'.'+$('prop').value
  const args=[command,id,...(extra??rows.flatMap(([t,v,e],i)=>[...(i?['->']:[]),'AT',String(+t.toFixed(9)),'VALUE',String(+v.toFixed(9)),'EASE',e]))]
  await run([{command:'KEYFRAME',args}],revision)
  view=null;load();paint()
}
const step=()=>1/p.fps,snap=t=>Math.round(t*p.fps)/p.fps
function place(i,t,v){
  const c=target(),spec=props[$('prop').value]||{},[a,b]=$('prop').value==='time'?[0,1]:spec.limits||($('prop').value==='opacity'?[0,1]:[-1e9,1e9])
  const from=rows[i-1]?rows[i-1][0]+step():Math.min(0,rows[i][0]),to=rows[i+1]?rows[i+1][0]-step():Math.max(c.dur,rows[i][0])
  rows[i]=[clamp(t,from,Math.max(from,to)),clamp(v,a,b),rows[i][2]]
}
graph.onpointerdown=e=>{
  const grip=e.target.dataset?.grip,g=e.target.closest('[data-key]');if(e.button||!view)return
  graph.focus()
  if(!grip&&!g){if(picked>=0){picked=-1;paint()}return}
  if(p.tracks[target().track].lock)return msg('This track is locked')
  if(g)picked=+g.dataset.key
  const h=grip&&handle(picked,+grip),start=JSON.stringify(rows),origin=[e.clientX,e.clientY],held=rows[picked],round=10**Math.floor(Math.log10((view.hi-view.lo)/200))
  const box=graph.getBoundingClientRect(),sx=view.W/box.width,sy=view.H/box.height
  let moved=false
  graph.setPointerCapture(e.pointerId);busy++;view.drag=true;paint()
  graph.onpointermove=m=>{
    if(!moved&&Math.hypot(m.clientX-origin[0],m.clientY-origin[1])<3)return
    moved=true
    const t=view.t((m.clientX-box.left)*sx),v=view.v((m.clientY-box.top)*sy)
    if(h){
      const [t0,v0]=rows[h.j-1],[t1,v1,name]=rows[h.j],cs=[...controlsOf(name)],at=(h.side-1)*2
      cs[at]=clamp((t-t0)/(t1-t0),0,1)
      if(v1!==v0)cs[at+1]=clamp((v-v0)/(v1-v0),-4,5)
      // Keep the far handle valid as well, so time never runs backwards.
      cs[2-at]=clamp(cs[2-at],0,1)
      rows[h.j]=[t1,v1,'bezier('+cs.map(n=>+n.toFixed(4)).join(',')+')']
    }else place(picked,m.altKey?t:snap(t),m.shiftKey?held[1]:Math.round(v/round)*round)
    paint()
    msg($('prop').selectedOptions[0].text+' · '+number(rows[picked][1])+' at '+rows[picked][0].toFixed(3)+' s')
  }
  const end=save=>{
    graph.onpointermove=graph.onpointerup=graph.onpointercancel=null;busy--;view=null
    if(!save){rows=JSON.parse(start);paint()}
    else if(moved&&JSON.stringify(rows)!==start)commit()
    else paint()
  }
  graph.onpointerup=()=>end(true);graph.onpointercancel=()=>end(false)
}
async function addKey(t,v){
  const c=target();if(!c)return
  t=clamp(t,0,c.dur)
  const near=rows.findIndex(r=>Math.abs(r[0]-t)<step()/2)
  if(near>=0){picked=near;paint();return msg('A key is already there. It is now selected.')}
  if(v===undefined)await commit('insert',['AT',String(+t.toFixed(9))])
  else{rows.push([t,v,'linear']);rows.sort((a,b)=>a[0]-b[0]);await commit()}
  picked=rows.findIndex(r=>Math.abs(r[0]-t)<step()/2);paint()
}
async function dropKey(){
  if(picked<0)return
  rows.splice(picked,1);if(rows.length)await commit();else await commit('clear',[])
}
graph.ondblclick=e=>{
  if(!view||e.target.closest('[data-key]')||e.target.dataset?.grip)return
  const box=graph.getBoundingClientRect()
  addKey(snap(view.t((e.clientX-box.left)*view.W/box.width)),+view.v((e.clientY-box.top)*view.H/box.height).toFixed(3)).catch(x=>msg(x.message))
}
graph.onkeydown=e=>{
  const nudge=view?(view.hi-view.lo)/100:0,k=e.key,r=rows[picked]
  if(k==='Tab'||e.ctrlKey||e.metaKey)return
  if(k==='['||k===']'){if(!rows.length)return;picked=clamp(picked+(k===']'?1:-1),0,rows.length-1);paint()}
  else if(r&&(k==='Delete'||k==='Backspace'))dropKey()
  else if(r&&k.startsWith('Arrow')){place(picked,r[0]+(k==='ArrowRight')*step()-(k==='ArrowLeft')*step(),r[1]+(k==='ArrowUp')*nudge-(k==='ArrowDown')*nudge);clearTimeout(graph.wait);paint();graph.wait=setTimeout(commit,350)}
  else return
  e.preventDefault();e.stopPropagation()
}
$('addkey').onclick=()=>addKey(+seek.value/p.fps-target().at)
$('dropkey').onclick=dropKey
$('smooth').onclick=()=>commit('smooth',[])
$('clearkeys').onclick=()=>commit('clear',[])
for(const id of ['keytime','keyvalue'])$(id).onchange=()=>{const t=+$('keytime').value,v=+$('keyvalue').value;if(rows[picked]&&isFinite(t)&&isFinite(v)){place(picked,t,v);commit()}}
$('feel').onchange=()=>{const i=Math.max(1,picked),v=$('feel').value;if(rows[i]&&v!=='custom'){rows[i][2]=v;commit()}}
$('prop').onchange=()=>{picked=-1;load();view=null;paint()}
// What can be changed, with its usual range. The panels need it as well.
let learning=null
const known=()=>learning??=(async()=>{
  props=(await api('/capabilities?topic=properties')).properties
  presets=(await api('/capabilities?topic=enums')).curve_preset
  for(const [k,v] of Object.entries(FEELS))$('feel').add(new Option(v,k))
  $('feel').add(new Option('Custom','custom'))
})().catch(e=>{learning=null;throw e})
async function showCurves(on=$('curves').hidden){
  if(on&&fineOn())showFine(false)
  $('curves').hidden=!on;$('curve').setAttribute('aria-pressed',String(on))
  if(!on)return
  try{await known()}catch(e){return tell(e)}
  drawCurves();$('curves').scrollIntoView({block:'nearest'})
  if(!ball&&!matchMedia('(prefers-reduced-motion: reduce)').matches)ball=requestAnimationFrame(roll)
}
// A dot that moves exactly as the curve says, at real speed.
function roll(now){
  ball=open()?requestAnimationFrame(roll):0
  const dot=$('ball');dot.hidden=!target()||rows.length<2;if(dot.hidden||!view)return
  const a=rows[0][0],b=rows.at(-1)[0],t=Math.min(b,a+(now/1000)%(b-a+.6)),lo=view.lo,hi=view.hi
  dot.style.left=100*clamp((valueAt(t)-lo)/(hi-lo),0,1)+'%'
}
$('curve').onclick=()=>showCurves();$('curveclose').onclick=()=>showCurves(false)
new ResizeObserver(()=>{if(open()&&!view?.drag){view=null;paint()}}).observe(graph)
