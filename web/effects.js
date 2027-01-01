// Ready-made effects. One click adds one. It shows at once and can be taken off again.
const FXNAMES={look:'Colour looks',beat:'On the beat',time:'Play with time',motion:'Movement',trail:'Trails',inside:'For cut-outs',subject:'Subject and background',opening:'Openings and endings',repair:'Repair',glitch:'Glitch and TV',light:'Light',particles:'Weather and particles',film:'Film and art'}
let fxAll=null,fxGroup='',fxInto=''
const pace_=()=>2**+$('fxSpeed').value
function fxPlaces(){ // Where in the picture: everywhere, or inside or behind an exact cut-out
  const w=$('fxWhere').value,s=$('fxInto'),c=p.clips[w],able=c?.kind==='clip'&&!isSound(c.track)
  $('fxInside').hidden=!able;s.replaceChildren(new Option('Everything',''));if(!able)return
  const have=cutsOf(w),named=v=>have.some(a=>a.name===v)
  for(const a of have){s.add(new Option('Inside '+a.name,'in '+a.name));if(!['whites','irises','pupils','eyes'].includes(a.what))s.add(new Option('Behind '+a.name,'out '+a.name))}
  for(const [v,t] of [['in whites','In the white of the eyes'],['in irises','In the irises'],['in eyes','In the eyes'],['in person','On the person'],['out person','Behind the person']])if(!named(v.split(' ')[1]))s.add(new Option(t,v))
  s.value=[...s.options].some(o=>o.value===fxInto)?fxInto:'';fxInto=s.value
}
async function fxAdd(where,e){
  const more=['AMOUNT',$('fxAmount').value,...(pace_()!==1?['SPEED',String(pace_())]:[]),...(e.group==='beat'&&music()?['HITS','beat']:[])],[side,what]=fxInto.split(' ')
  if(!side||where==='all')return fxDo(['add',where,e.name,...more])
  $('fxTarget').textContent='Following the outline. This takes a moment, see the bar at the top'
  const name=await cutReady(where,what);if(!name)return void($('fxTarget').textContent=$('status').textContent)
  return fxDo(['add',where,e.name,side.toUpperCase(),name,...more])
}
const music=()=>Object.values(p.clips).some(c=>isSound(c.track)&&!c.mute&&p.assets[c.asset]?.audio)
$('effects').onclick=async()=>{
  if(!duration)return msg('Add a clip first')
  try{
    msg('Trying every effect on your picture…')
    const r=await execute('FX list --thumbs --at f:'+Math.min(+seek.value,lastFrame()));if(r.status!=='ok')throw Error(r.error)
    fxAll=[...r.results[0].effects,...(await ask('TIME list')).plays.map(t=>({...t,group:'time'}))];msg('Pick an effect')
    const where=$('fxWhere');where.replaceChildren()
    node('option','The whole picture',where).value='all'
    const clip=p.clips[selected]
    if(clip&&selected!=='fx-all'&&p.tracks[clip.track].type!=='audio'){node('option','Only '+selected,where).value=selected;where.value=selected}
    const groups=$('fxGroups');groups.replaceChildren()
    for(const g of ['',...Object.keys(FXNAMES)]){
      const b=node('button',FXNAMES[g]||'All',groups)
      b.setAttribute('aria-pressed',String(g===fxGroup))
      b.onclick=()=>{fxGroup=g;for(const x of groups.children)x.setAttribute('aria-pressed',String(x===b));drawFx()}
    }
    if(fxInto&&clip)where.value=selected
    where.onchange=()=>{fxPlaces();drawFx()};$('fxInto').onchange=()=>{fxInto=$('fxInto').value;if(fxInto.startsWith('in ')&&!fxGroup){fxGroup='inside';for(const x of groups.children)x.setAttribute('aria-pressed',String(x.textContent===FXNAMES.inside))}drawFx()};fxPlaces()
    $('fxSpeed').oninput=()=>{$('fxPace').value=+pace_().toFixed(2)};$('fxSpeed').oninput();$('fxSearch').oninput=drawFx;$('fxClose').onclick=()=>$('fxDialog').close()
    drawFx();$('fxDialog').showModal()
  }catch(e){tell(e)}
}
function fxStack(){const w=$('fxWhere').value;return p.clips[w==='all'?'fx-all':w]?.fx||[]}
async function fxDo(args,command='FX'){
  const r=await run([{command,args}],revision)
  $('fxTarget').textContent=r?r.warnings?.find(w=>w.code==='on_the_beat')?.message||'':$('status').textContent
  drawFx()
}
function drawing_(curve,parent){ // How a play bends time: the picture that is shown, from left to right
  const s=svg('svg',{viewBox:'0 0 160 90','aria-hidden':'true',class:'bent'},parent);svg('path',{d:'M12 78 148 12',class:'plain'},s)
  svg('path',{d:'M'+curve.map((v,i)=>(12+136*i/(curve.length-1)).toFixed(1)+' '+(78-66*v).toFixed(1)).join('L')},s)
}
function drawFx(){
  const list=$('fxList'),on=$('fxOn'),where=$('fxWhere').value,word=$('fxSearch').value.trim().toLowerCase(),stack=fxStack()
  on.replaceChildren();list.replaceChildren()
  for(const e of stack){
    const b=node('button',e.name.replaceAll('-',' ')+' ×',on);b.title='Take '+e.name+' off'
    b.onclick=()=>fxDo(['remove',where,e.name])
  }
  const bent=p.clips[where]?.plays||[]
  for(const e of bent){const b=node('button',e.name.replaceAll('-',' ')+' ×',on);b.title='Take '+e.name+' off';b.onclick=()=>fxDo(['off',where,e.name],'TIME')}
  const first=e=>word&&!e.name.includes(word)
  for(const e of [...fxAll].sort((a,b)=>first(a)-first(b))){
    if(fxGroup&&e.group!==fxGroup||word&&!(e.name+' '+e.about+' '+e.group).toLowerCase().includes(word))continue
    const b=node('button','',list,'fx '+e.group)
    if(e.curve)drawing_(e.curve,b);else{const im=node('img','',b);im.src=e.picture;im.alt=''}
    node('b',e.name.replaceAll('-',' '),b);node('small',e.about,b)
    b.setAttribute('aria-pressed',String((e.curve?bent:stack).some(s=>s.name===e.name)))
    b.onclick=()=>{
      if(!e.curve)return fxAdd(where,e)
      const c=p.clips[where];if(where==='all'||!c){$('fxTarget').textContent='Choose one clip under “Put on” first';return}
      const at=here()-c.at,long=e.settings.includes('AMOUNT')?['AMOUNT',$('fxAmount').value]:[] // At the playhead, when it is over the clip
      fxDo(['add',where,e.name,...(at>.12&&at<c.dur-.15&&!['velocity','boomerang','reverse','ramp-up','ramp-down','stop-motion'].includes(e.name)?['AT',at.toFixed(3)]:[]),...long],'TIME')
    }
  }
  if(!list.childElementCount)list.textContent='No effect fits. Try another word.'
}

// How one shot changes into the next. The pictures show the middle on your own shots.
$('transitions').onclick=async()=>{
  if(!duration)return msg('Add a clip first')
  const row=c=>c&&c.track,shots=Object.keys(p.clips).filter(k=>!isSound(p.clips[k].track)&&k!=='fx-all').sort((a,b)=>p.clips[a].at-p.clips[b].at)
  let k=shots.includes(selected)?selected:null
  if(!k){ // Without a choice, the cut nearest to the playhead on the main row
    const main=shots.filter(j=>p.clips[j].track===mainRow());k=main.slice(1).sort((a,b)=>Math.abs(p.clips[a].at-here())-Math.abs(p.clips[b].at-here()))[0]||main[0]||shots[0]
  }
  const c=p.clips[k],near=.6/p.fps,mine=shots.filter(j=>j!==k&&row(p.clips[j])===c.track)
  const before=mine.find(j=>p.clips[j].at<c.at&&p.clips[j].at+p.clips[j].dur>=c.at-near&&p.clips[j].at+p.clips[j].dur<c.at+c.dur),after=mine.find(j=>p.clips[j].at>c.at&&p.clips[j].at<=c.at+c.dur+near)
  const list=$('swapList'),where=$('swapWhere');where.replaceChildren()
  if(before)where.add(new Option(`Between ${before} and ${k}`,'before'))
  if(after)where.add(new Option(`Between ${k} and ${after}`,'after'))
  where.add(new Option('Beginning of '+k,'in'));where.add(new Option('End of '+k,'out'))
  const pair=()=>({before:[before,k],after:[k,after]})[where.value]
  const go=async args=>{
    $('swapNote').textContent=''
    const r=await run([{command:'TRANSITION',args}],revision);if(!r){$('swapNote').textContent=$('status').textContent;return}
    $('swapNote').textContent=r.warnings[0]?.message||'Done'
    const cut=pair()?p.clips[pair()[1]].at:where.value==='in'?p.clips[k].at:p.clips[k].at+p.clips[k].dur-.2
    goTo(cut+Math.min(.3,+$('swapTime').value/2));show()
  }
  const show=()=>{const at=pair(),x=at?p.clips[at[1]]?.intro:p.clips[k][where.value==='in'?'intro':'outro'];for(const b of list.children)b.setAttribute('aria-pressed',String(!!x&&(b.dataset.name===x[0]||at&&x[0]==='fade'&&b.dataset.name==='dissolve')))}
  const drawn={} // Pictures by the shot that comes in
  const draw=async()=>{
    const into=pair()?.[1]||k
    busy++;msg('Trying every transition on your shots…')
    try{
      drawn[into]??=(await ask([{command:'TRANSITION',args:['list',into,'--thumbs']}])).transitions.filter(t=>!t.same_as)
      list.replaceChildren()
      for(const t of drawn[into]){
        if(pair()?t.name==='fade':t.name==='dissolve')continue // The same thing under two names
        const b=node('button','',list,'fx'),im=node('img','',b);im.src=t.picture;im.alt='';b.dataset.name=t.name
        node('b',t.name.replace('-',' '),b);node('small',t.about,b)
        b.onclick=()=>go([...(pair()?['between',...pair()]:[k,where.value]),t.name,String(+$('swapTime').value||.5)])
      }
      show();msg('Choose a transition')
      return true
    }catch(e){tell(e)}finally{busy--}
  }
  where.onchange=draw;$('swapNote').textContent=''
  if(await draw())$('swapDialog').showModal()
  $('swapOff').onclick=()=>go(pair()?['between',...pair(),'off']:[k,where.value,'off'])
}
$('swapClose').onclick=()=>$('swapDialog').close()
