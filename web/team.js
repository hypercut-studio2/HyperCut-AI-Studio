// The team: helpers that work at the same time, each with a cursor that can be watched.
// The board of the engine says what they do. This page only shows it and passes on orders.
const SEATS={shots:'Shots',titles:'Titles',sound:'Sound',effects:'Effects',cutout:'Cutout',precision:'Precision',check:'Check'}
const seatOf=by=>{const k=/\((\w+)\)$/.exec(by||'')?.[1]||by;return SEATS[k]||k==='guest'?k:null}
const editor=by=>by==='you'||!by?'You or another window':SEATS[by]||by.replace(/ \((\w+)\)$/,(m,k)=>SEATS[k]?', '+SEATS[k]:'')

let board=null,talk=[],showing=false,watching=false,chosenFiles=null
const later={},spots={},coming=new Map(),accepted=new Set()
const teamOn=()=>!!board?.working
const active=s=>s.app?!['away','stopped','free'].includes(s.state):teamOn()&&!['free','done','failed','stopped'].includes(s.state)
const teamLive=()=>!!board&&(teamOn()||board.seats.some(s=>s.app&&active(s)))

// ---------------------------------------------------------------- listening to the board

async function watch(){ // Stays on the line while somebody works. Otherwise poll() looks now and then
  if(watching)return
  watching=true
  try{
    do{heardFrom(await api(`/team?after=${board?.n||0}&seq=${board?.seq??-1}&wait=${teamLive()?4:0}`));await wait(40)}while(teamLive())
  }catch{/* poll() reports a lost connection */}finally{watching=false}
}
function heardFrom(b){
  const was=board,fresh=b.run?.id!==was?.run?.id;board=b
  talk=(fresh?[]:talk).concat(b.notes).slice(-80)
  for(const m of b.moves){
    if(!was){spots[m.seat]=m;continue} // What happened before this page was opened is not played again
    ;(later[m.seat]??=[]).push(m)
    if(m.edit&&m.seat!=='guest')for(const k of m.clips||[])if(!p?.clips[k])coming.set(k,Date.now())
  }
  if(Math.max(0,...b.moves.map(m=>m.r||0))>revision)sync()
  if(was?.working&&!b.working)finished(b)
  for(const n of b.notes)if(was&&n.to==='you'&&b.working)msg((n.by==='guest'?'AI app':SEATS[n.by]||'')+': '+n.text)
  replay();crewShow();hands()
}

// The engine is quicker than the eye. The cursors visit every place, one after the other.
let stepping=null
function replay(){
  const longest=Math.max(0,...Object.values(later).map(q=>q.length))
  if(!longest||stepping)return
  stepping=setTimeout(()=>{
    stepping=null
    for(const k in later){
      const m=later[k].shift();if(!m)continue
      spots[k]=m
      if(m.edit){
        for(const c of m.clips||[]){coming.delete(c);land(c)}
        if(showing&&m.seat!=='check'&&m.at?.time!==undefined&&!holding&&video.hidden&&!making)goTo(Math.min(duration,m.at.time+.4))
        tapped(k)
      }
    }
    hands();replay()
  },longest>12?70:longest>5?130:230)
}
function land(k){const el=tracks.querySelector(`[data-clip="${CSS.escape(k)}"]`);if(el){el.classList.remove('coming');el.classList.add('landed')}}
function dressed(){ // After every drawing of the timeline
  for(const [k,t] of coming)if(Date.now()-t>6000){coming.delete(k);land(k)}
  for(const r of tracks.children){
    const c=board?.claims.find(c=>c.rows.includes(r.dataset.track))
    if(c){const d=node('i','',r.querySelector('.head'),'held');d.dataset.seat=c.seat;d.title=(SEATS[c.seat]||'An AI app')+' works here';r.querySelector('.head').prepend(d)}
  }
  hands(true)
}

// ---------------------------------------------------------------- the cursors

const POINTER='M1.5 1.2v14.6l4.1-3.7 2.7 6 2.8-1.2-2.7-5.9h5.6z'
function hand(k){
  let h=document.querySelector(`.hand[data-seat="${k}"]`)
  if(!h){
    h=node('div','',document.body,'hand still');h.dataset.seat=k;h.setAttribute('aria-hidden','true')
    svg('path',{d:POINTER},svg('svg',{viewBox:'0 0 16 20'},h));node('span','',h)
  }
  return h
}
function tapped(k){const h=document.querySelector(`.hand[data-seat="${k}"]`);if(h){h.classList.remove('tap');void h.offsetWidth;h.classList.add('tap')}}
const shownIn=(el,box)=>{ // The place of an element, held inside the area that shows it
  if(!el?.offsetParent)return null
  const r=el.getBoundingClientRect(),b=(box||document.documentElement).getBoundingClientRect(),low=box?b.bottom:innerHeight
  return {x:clamp(r.left+Math.min(26,r.width/2),b.left+4,b.right-14),y:clamp(r.top+r.height/2,Math.max(0,b.top)+4,low-14)}
}
const HOME={shots:()=>({row:mainRow()}),titles:()=>({row:Object.keys(p.tracks).find(k=>p.tracks[k].type==='text')}),sound:()=>({row:Object.keys(p.tracks).find(isSound)}),effects:()=>({row:mainRow()}),cutout:()=>({row:mainRow()}),precision:()=>({part:'exact'}),check:()=>({part:'check'})}
function spot(k,at){
  if(p)at??=HOME[k]?.()
  if(at&&p){
    const clip=at.clip&&tracks.querySelector(`[data-clip="${CSS.escape(at.clip)}"]`),asset=at.asset&&document.querySelector(`.asset[data-file="${CSS.escape(at.asset)}"]`)
    const place=asset?shownIn(asset,$('bin')):at.part?shownIn($({goals:'goals',check:'check',sound:'tab-sound',exact:'fineOpen'}[at.part]||'check')):null
    if(place)return place
    if((clip||at.row||at.time!==undefined)&&scroller.offsetParent){
      const b=scroller.getBoundingClientRect(),left=b.left+$('ruler').offsetLeft,row=clip?.closest('.row')||[...tracks.children].find(r=>r.dataset.track===at.row)||tracks.lastElementChild,r=(clip||row)?.getBoundingClientRect()
      const x=clip?r.left+Math.min(16,r.width/2):$('ruler').getBoundingClientRect().left+(at.time||0)*pps()
      if(r)return {x:clamp(x,left+2,b.right-12),y:clamp(r.top+r.height*.45,b.top+26,b.bottom-12)}
    }
  }
  return shownIn(document.querySelector(`.seat[data-seat="${k}"] svg`),$('side')) // Without a place it waits beside its name
}
function hands(now){ // now: something scrolled or was drawn again, so they jump along instead of gliding
  if(!board)return
  const there={}
  for(const s of board.seats){
    const k=s.seat,on=active(s),place=on&&spot(k,spots[k]?.at??s.at);let h=document.querySelector(`.hand[data-seat="${k}"]`)
    if(!place){h?.classList.add('gone');if(h&&!on)later[k]=[];continue}
    h=hand(k);const near=Math.round(place.x/40)+'|'+Math.round(place.y/22),n=there[near]=(there[near]||0)+1 // Two at one place stand side by side
    const quiet=['waiting','ready','done'].includes(s.state),said=s.state==='paused'?'paused':quiet?'':(spots[k]?.doing||s.doing)
    h.classList.toggle('still',!!now||h.classList.contains('gone'));h.classList.remove('gone');h.classList.toggle('quiet',quiet||s.state==='paused')
    h.lastChild.textContent=(s.app?s.who:s.name)+(said?': '+(/^[A-Z]+ /.test(said)?plain(said):said[0].toLowerCase()+said.slice(1)):'')
    h.classList.toggle('left',place.x>innerWidth-230)
    h.style.transform=`translate(${Math.round(place.x)}px,${Math.round(place.y+(n-1)*19)}px)`
    if(h.classList.contains('still')){void h.offsetWidth;h.classList.remove('still')}
  }
  for(const i of document.querySelectorAll('.pips i')){const s=board.seats.find(s=>s.seat===i.dataset.seat);i.classList.toggle('on',!!s&&active(s)&&!['waiting','paused'].includes(s.state))}
}
addEventListener('scroll',()=>hands(true),{capture:true,passive:true});addEventListener('resize',()=>hands(true))

// ---------------------------------------------------------------- the panel

let crewBox=null
const some=(n,one,many)=>n?n+' '+(n>1?many:one):''
const listed=a=>{a=a.filter(Boolean);return a.length>1?a.slice(0,-1).join(', ')+' and '+a.at(-1):a[0]||''}
function crew(box){ // Built once. It moves with the panel and keeps what somebody is typing
  const had=crewBox?.contains(document.activeElement)&&document.activeElement
  if(!crewBox){
    crewBox=document.createElement('section');crewBox.className='crew'
    const t=heading(crewBox,'Team');node('small','',t).id='crewState'
    const form=node('form','',crewBox),l=node('label','What should the film be like?',form),i=node('textarea','',l);i.id='wish';i.rows=2;i.maxLength=400;i.placeholder='30 seconds, calm, title "Our summer", or: fast, fire in the eyes';i.value=kept.wish||''
    i.oninput=()=>keep({wish:i.value});i.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}}
    const f=node('div','',form,'line');node('small','',f).id='crewFiles';const c=node('button','Choose',f,'small');c.type='button';c.id='crewChoose';c.setAttribute('aria-expanded','false')
    c.onclick=()=>{const o=$('crewList');o.hidden=!o.hidden;c.setAttribute('aria-expanded',String(!o.hidden))}
    node('div','',form).id='crewList';form.lastChild.hidden=true
    const g=node('div','',form,'line');const go=node('button','Start the team',g,'primary');go.id='crewGo'
    const w=node('button','Pause',g);w.type='button';w.id='crewPause';w.onclick=()=>order(board.seats.some(s=>s.state==='paused')?'resume':'pause')
    const x=node('button','Stop',g);x.type='button';x.id='crewStop';x.onclick=()=>order('stop')
    const tick=node('label','',g,'tick'),o=node('input','',tick);o.type='checkbox';o.id='crewFollow';o.checked=kept.follow!==false;tick.append('Show the work in the picture');o.onchange=()=>{keep({follow:o.checked});showing=o.checked}
    form.onsubmit=e=>{e.preventDefault();begin()}
    node('p','',crewBox,'outcome').id='crewSum'
    node('div','',crewBox,'seats').id='crewSeats'
    node('div','',crewBox,'talk').id='crewTalk'
    const d=node('details','',crewBox),s=node('summary','What they are, and how your AI app can join',d),z=node('div','',d)
    d.open=false
    node('small','The seven helpers follow fixed rules and measurements on this computer. Nothing is sent anywhere, and nothing costs money. They do not understand a story as you do. What you made or changed yourself, they never move, cut or remove.',z)
    node('small','Your own AI app, such as Claude or Codex, can take a seat instead, once it is linked to HyperCut. Tell it: “Join the HyperCut team as Titles.” It then has a cursor with its name here, and you can pause or stop it like the others.',z)
    void s
  }
  box.append(crewBox);if(had)had.focus({preventScroll:true})
  crewShow();crewFiles()
}
async function crewFiles(){ // Which files the team may use. A tick that somebody set stays
  let rows;try{rows=(await ask('TEAM files')).files}catch{return}
  chosenFiles=new Map(rows.map(r=>[r.name,{...r,use:chosenFiles?.get(r.name)?.set?chosenFiles.get(r.name).use:r.use,set:chosenFiles?.get(r.name)?.set}]))
  const box=$('crewList');if(!box)return
  box.replaceChildren()
  const text=()=>{const n=k=>[...chosenFiles.values()].filter(r=>r.use&&r.kind===k).length,all=listed([some(n('film'),'film','films'),some(n('picture'),'picture','pictures'),some(n('sound'),'sound','sounds')]);$('crewFiles').textContent=all?'With '+all:chosenFiles.size?'No file is chosen':'Import films, pictures or music first';$('crewChoose').hidden=!chosenFiles.size}
  for(const r of chosenFiles.values()){const l=node('label','',box,'tick'),i=node('input','',l);i.type='checkbox';i.checked=r.use;l.append(r.name);i.onchange=()=>{r.use=i.checked;r.set=true;text()}}
  text()
}
const JOBS_={shots:'Finds and cuts the best moments',titles:'Writes titles and captions',sound:'Music, voices and loudness',effects:'Colours, and effects on the music',cutout:'Cuts out eyes and people, and works inside',precision:'Exactly on the beat, picture by picture',check:'Measures, and asks for corrections'}
const STATES={thinking:'',editing:'',waiting:'',paused:'Paused. ',away:'Has not been heard of for a while. ',ready:'',done:'',failed:'',stopped:'',free:''}
function crewShow(){
  if(!crewBox||!board)return
  const on=teamOn(),run_=board.run,held=board.seats.some(s=>s.state==='paused'&&(on||s.app)),off=new Set(kept.resting||[]),live=teamLive()
  $('crewGo').hidden=on;$('crewPause').hidden=$('crewStop').hidden=!live;$('crewPause').textContent=held?'Go on':'Pause';$('wish').parentNode.hidden=$('crewFiles').parentNode.hidden=on;if(on)$('crewList').hidden=true
  $('crewState').textContent=on?held?'Paused':'At work':'';$('askTeam').classList.toggle('away',on)
  const sum=$('crewSum'),left=Object.values(p?.clips||{}).some(c=>SEATS[c.by])
  sum.hidden=on||!run_||run_.state==='done'&&!left;sum.replaceChildren()
  if(run_&&!on){
    node('b',run_.state==='done'?`${run_.complete===false?'Finished, but something is missing.':run_.summary?.open?.length?'Finished, with an open point.':'Finished'+` in ${Math.round(run_.took)} seconds.`} `:run_.state==='stopped'?'Stopped. ':'Ended early. ',sum)
    sum.append(run_.state==='done'?(run_.summary?.text||'')+'.':run_.why||(run_.state==='interrupted'?'The program was closed in the middle.':'What was made so far is still there.'))
    if(run_.understood)node('small',run_.understood,sum)
    if(run_.failed)node('small',listed(run_.failed.map(k=>SEATS[k]))+' could not finish. The messages below say why',sum)
    for(const t of run_.summary?.open||[])node('small','Still open: '+t,sum)
  }else if(on)$('crewSum').hidden=true
  const box=$('crewSeats'),rows=board.seats
  if(box.children.length!==rows.length){
    box.replaceChildren()
    for(const s of rows){
      const d=node('div','',box,'seat');d.dataset.seat=s.seat;svg('path',{d:POINTER},svg('svg',{viewBox:'0 0 16 20','aria-hidden':'true'},d))
      const t=node('div','',d);node('b','',t);node('small','',t);const m=node('div','',t,'meter');node('i','',m)
      node('div','',d,'acts')
    }
  }
  rows.forEach((s,i)=>{
    const d=box.children[i],[name,text]=d.children[1].children,acts=d.children[2],busy_=active(s),part_=!off.has(s.seat)
    name.textContent=s.name+(s.app&&s.seat!=='guest'?', '+s.who:'')
    text.textContent=busy_||s.app?STATES[s.state]+(/^[A-Z]+ /.test(s.doing)?plain(s.doing):s.doing):on?s.doing||'Does not take part':s.state==='failed'?'Could not go on. Look at the messages below':part_?JOBS_[s.seat]||s.job:'Rests'
    d.classList.toggle('rests',!busy_&&!s.app&&!part_&&!on);d.classList.toggle('paused',s.state==='paused')
    const m=d.querySelector('.meter');m.style.visibility=busy_&&s.of>1?'visible':'hidden';m.firstChild.style.width=(s.of?100*s.step/s.of:0)+'%'
    const mine=Object.values(p?.clips||{}).some(c=>c.by===s.seat||seatOf(c.by)===s.seat),key=[busy_,s.app,s.state,part_,on,mine,s.shut].join()
    if(acts.dataset.key===key)return
    acts.dataset.key=key;acts.replaceChildren()
    if(busy_){iconButton(s.state==='paused'?'play':'pause',(s.state==='paused'?'Let go on: ':'Pause ')+s.name,acts,()=>order(s.state==='paused'?'resume':'pause',s.seat));iconButton('stop','Stop '+s.name,acts,()=>order('stop',s.seat))}
    else if(s.shut)node('button','Open the seat',acts,'small').onclick=()=>order('open',s.seat)
    else if(!on){
      if(mine)iconButton('undo','Take back what '+s.name+' made',acts,()=>run('UNDO by '+s.seat).then(r=>{const k=r?.results[0]?.kept;if(k?.length)msg('Taken back. '+listed(k)+' stayed, because you had changed '+(k.length>1?'them':'it'))}))
      if(!s.app){const b=node('input','',acts);b.type='checkbox';b.checked=part_;b.title=s.name+' takes part';b.setAttribute('aria-label',s.name+' takes part');b.onchange=()=>{b.checked?off.delete(s.seat):off.add(s.seat);keep({resting:[...off]});crewShow()}}
    }
  })
  const list=$('crewTalk'),rest=talk.filter(n=>!list.querySelector(`[data-n="${n.n}"]`))
  if(!talk.length||list.dataset.run!==String(run_?.id)){list.replaceChildren();list.dataset.run=run_?.id;rest.splice(0,rest.length,...talk)}
  for(const n of rest){ // The newest message stands on top
    const go=n.time!==undefined||n.clip||n.asset,b=document.createElement(go?'button':'div');b.className='says';b.dataset.n=n.n;b.dataset.seat=n.by;list.prepend(b)
    node('b',(n.by==='you'?'You':n.by==='guest'?'AI app':SEATS[n.by]||n.by)+(n.to&&n.to!=='you'?' to '+(SEATS[n.to]||n.to):''),b);node('span',n.text,b)
    if(go){b.type='button';b.onclick=()=>{if(p.clips[n.clip]){selected=n.clip;also.clear();draw()}if(n.time!==undefined||p.clips[n.clip])goTo(n.time??p.clips[n.clip].at)}}
    if(n.script){
      const line=node('div','',list,'offer');b.after(line);line.dataset.n=n.n
      const d=node('button','Do it',line,'small');d.title=n.script;d.disabled=accepted.has(n.n)
      d.onclick=async()=>{d.disabled=true;if(await run(n.script)){accepted.add(n.n);d.textContent='Done'}else d.disabled=false}
      node('small',listed(n.script.split('\n').map(plain)),line)
    }
  }
}

// ---------------------------------------------------------------- orders

async function begin(){
  if(!chosenFiles?.size)await crewFiles() // Somebody was quicker than the list
  const wish=$('wish').value.trim(),seats=Object.keys(SEATS).filter(k=>!(kept.resting||[]).includes(k)&&!board?.seats.find(s=>s.seat===k&&s.app)),use=[...chosenFiles?.values()||[]].filter(r=>r.use).map(r=>r.name)
  if(!seats.length)return msg('Let at least one helper take part')
  if(!use.length&&!duration)return msg('Import films, pictures or music first')
  busy++;$('crewGo').disabled=true
  try{
    video.pause();const r=await execute([{command:'TEAM',args:['start',...(wish?[wish]:[]),'seats',seats.join(),'files',JSON.stringify(use)]}])
    if(r.status!=='ok')throw new Refused(r)
    showing=kept.follow!==false;coming.clear();for(const k in later)later[k]=[];msg(r.results[0].understood)
  }catch(e){tell(e)}finally{busy--;$('crewGo').disabled=false}
  watch()
}
async function order(what,seat){
  const r=await execute([{command:'TEAM',args:[what,...[seat||[]].flat()]}]).catch(tell)
  if(r&&r.status!=='ok')tell(new Refused(r))
  msg({pause:'Paused. Nobody changes anything until you let them go on',resume:'They go on',stop:'Stopped. What was made so far is still there',open:'The seat is open again'}[what]);watch()
}
async function stopTeam(){await order('stop',board.run.seats);for(let i=0;i<60&&teamOn();i++){await wait(100);if(!watching)watch()}}
async function finished(b){
  const done=b.run?.state==='done'
  for(let i=0;i<40&&Object.values(later).some(q=>q.length);i++)await wait(100)
  coming.clear();await sync();built='';panels()
  if(!done)return msg(b.run?.why||(b.run?.state==='stopped'?'The team has stopped':'The team ended early. The messages say why'))
  msg('The team has finished. '+(b.run.summary?.text||'')+'. Press Play')
  if(!showing||!duration||!video.hidden)return
  const c=Object.values(p.clips).filter(c=>c.kind==='text'||c.kind==='clip'&&!isSound(c.track)).sort((x,y)=>(y.kind==='text')-(x.kind==='text')||x.at-y.at)[0]
  if(c)goTo(c.at+c.dur/2) // A film may begin black, so its title is shown until somebody plays it
  rewind=true
  if(duration>WHOLE||making||busy)return
  ahead=true;const ready=await make(0,true);ahead=false // So that Play begins at once
  if(ready&&wished)play()
  wished=false
}
$('team').onclick=$('askTeam').onclick=()=>{tab('plan',true);if(!teamOn())$('wish')?.focus({preventScroll:true})}
for(const el of [seek,$('ruler'),tracks,stage])el.addEventListener('pointerdown',()=>{showing=false},true) // Whoever takes over the playhead keeps it
