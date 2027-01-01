// The panels on the right. A panel is built once for a clip and then only its values change,
// so that nobody loses the field they are typing in.
let syncs=[],built=''
const PANEL={}
function panels(){
  const t=document.body.dataset.tab,box=$('panel-'+t);if(!box||!PANEL[t]||!p)return
  const c=p.clips[selected],now=[t,...(t==='plan'&&teamOn()?['team']:t==='plan'||t==='film'?[revision]:t==='sound'?[selected,Object.keys(p.tracks),Object.keys(p.clips).length]:[selected,c?.kind,c?.asset,also.size,t==='look'?forAll:0])].join('|')
  if(now!==built){
    const f=document.activeElement
    if(built.startsWith(t+'|')&&box.contains(f)&&f.matches('input:not([type=range]),textarea')&&f.value&&(t==='plan'||t==='film'))return
    built=now;syncs=[];for(const k in PANEL)$('panel-'+k).replaceChildren() // No two fields may share a name
    PANEL[t](box,c)
  }
  for(const s of syncs)s()
}
function part(box,name,title){ // A part that can be folded. It stays the way it was left
  const d=node('details','',box),s=node('summary',title,d),folded=kept.folded||{}
  d.open=!folded[name];d.ontoggle=()=>keep({folded:{...kept.folded,[name]:!d.open}})
  return Object.assign(node('div','',d),{summary:s})
}
const labelled=(box,text,el)=>{const row=node('div','',box,'dial plain'),l=node('label',text,row);row.append(el);if(!el.id)el.id='f'+Math.random().toString(36).slice(2,8);l.htmlFor=el.id;return el}
function picker(box,text,choices,get,save){ // choices are [value, words]
  const s=document.createElement('select');for(const [v,w] of choices)s.add(new Option(w,v))
  labelled(box,text,s);s.onchange=()=>save(s.value)
  syncs.push(()=>{const v=String(get()??'');if(![...s.options].some(o=>o.value===v))s.add(new Option(v,v));s.value=v})
  return s
}
function choice(box,text,choices,get,save){ // Two or three buttons, one of them pressed
  const g=document.createElement('div');g.className='choice';g.setAttribute('role','group');g.setAttribute('aria-label',text)
  const row=node('div','',box,'dial plain');node('label',text,row);row.append(g)
  for(const [v,w] of choices){const b=node('button',w,g);b.onclick=()=>save(v);syncs.push(()=>b.setAttribute('aria-pressed',String(get()===v)))}
}
function numberField(box,text,get,save,{min,step=.1,id}={}){
  const n=document.createElement('input');n.type='number';n.step=step;if(min!==undefined)n.min=min;if(id)n.id=id
  labelled(box,text,n);n.onchange=()=>{if(n.value!==''&&n.validity.valid)save(+n.value);else n.value=tidy(get())}
  syncs.push(()=>{if(!n.typing)n.value=tidy(get())})
  return n
}
// A field that somebody is typing in keeps what is typed. All others show what is saved.
document.addEventListener('input',e=>{if(e.target.matches('.side input:not([type=range]),.side textarea'))e.target.typing=true},true)
for(const kind of ['change','focusout'])document.addEventListener(kind,e=>{e.target.typing=false},true)
const tidy=v=>v===undefined||v===null?'':String(+(+v).toFixed(3))

// Values that can move. The slider shows the value at the playhead.
const valueNow=(c,k)=>{const rows=c.keys?.[k];return rows?.length&&typeof rows[0][1]==='number'?onCurve(rows,here()-c.at+c.offset):c[k]??props[k]?.default??0}
const inside=c=>here()>=c.at-1e-6&&here()<=c.at+c.dur+1e-6
const keyHere=(c,k)=>c.keys?.[k]?.find(r=>Math.abs(r[0]-c.offset-(here()-c.at))<.5/p.fps)
function change(values,ids=chosen()){ // {property: value} for every chosen clip, as one step
  const cmds=[]
  for(const id of ids){
    const c=p.clips[id],still=[]
    for(const [k,v] of Object.entries(values)){
      if(!c.keys?.[k]?.length)still.push(k,String(v))
      else if(!inside(c))return Promise.resolve(msg('This moves. Put the playhead over the clip to change it there'))
      else{const near=keyHere(c,k)||c.keys[k].find(r=>r[0]-c.offset>here()-c.at);cmds.push({command:'KEYFRAME',args:['set',id+'.'+k,'AT',String(+(keyHere(c,k)?keyHere(c,k)[0]-c.offset:here()-c.at).toFixed(9)),'VALUE',String(v),'EASE',near?.[2]||'gentle']})}
    }
    if(still.length)cmds.push({command:'SET',args:[id,...still]})
  }
  return cmds.length?run(cmds,revision):Promise.resolve()
}
function dial(box,k,label,{min,max,step=1,times=1,get,save,about,still}={}){
  const row=node('div','',box,'dial'),l=node('label',label,row),s=node('input','',row),n=node('input','',row),c=()=>p.clips[selected]
  const range=props[k]?.recommended_range||[0,1];min??=range[0]*times;max??=range[1]*times
  get??=()=>valueNow(c(),k);save??=v=>change({[k]:v})
  l.htmlFor=n.id=k;l.title=(about||props[k]?.description||'')+'. Double-click to reset'
  Object.assign(s,{type:'range',min,max,step});s.setAttribute('aria-label',label);n.type='number';n.step=step
  s.oninput=()=>{n.value=s.value}
  const put=v=>{if(Number.isFinite(v)&&Math.abs(v/times-get())>1e-9)save(+(v/times).toFixed(6))}
  s.onchange=()=>put(+s.value);n.onchange=()=>put(n.valueAsNumber);l.ondblclick=()=>put((props[k]?.default??0)*times)
  syncs.push(()=>{const v=+(get()*times).toFixed(4);if(!n.typing)n.value=tidy(v);if(!s.matches(':active'))s.value=v})
  if(still)return row
  const b=iconButton('key','',row,()=>{
    const x=c(),at=['AT',String(+(here()-x.at).toFixed(9))]
    if(!inside(x))return msg('Put the playhead over the clip first')
    run([{command:'KEYFRAME',args:[keyHere(x,k)?x.keys[k].length>1?'remove':'clear':'insert',selected+'.'+k,...(keyHere(x,k)&&x.keys[k].length<2?[]:at)]}],revision)
  },'dot')
  syncs.push(()=>{
    const moves=!!c()?.keys?.[k]?.length,at=c()&&keyHere(c(),k),words=at?'Remove the key at the playhead':moves?label+' moves. Add a key at the playhead':'Let '+label.toLowerCase()+' move: set a key at the playhead'
    b.setAttribute('aria-pressed',String(moves));b.classList.toggle('here',!!at);b.title=words;b.setAttribute('aria-label',words)
  })
  return row
}
function colour(box,k,label,{off,first='#ffffff',alpha=''}={}){ // A colour that can also be switched off
  const c=()=>p.clips[selected],stored=k==='glowtext'?'glowcolor':k,line=document.createElement('div');line.className='line'
  const i=node('input','',line);i.type='color';i.setAttribute('aria-label',label);labelled(box,label,line)
  i.onchange=()=>change({[k]:i.value+(c()[stored]?.length===9?c()[stored].slice(7):alpha)})
  const b=off?node('button','',line,'small'):null;if(b)b.onclick=()=>c()[stored]?change({[k]:off}):change({[k]:first+alpha})
  syncs.push(()=>{const v=c()[stored];i.value=(v||first).slice(0,7);i.disabled=!!off&&!v;if(b)b.textContent=v?'Turn off':'Turn on'})
}
const heading=(box,text)=>{const t=node('div','',box,'title');node('h2',text,t).title=text;return t}
const nothing=(box,text)=>node('p',text,box,'nothing')

// ---------------------------------------------------------------- clip

const TEXTSTYLES={wave:'Wave',typewriter:'Typewriter',slide:'Slide in',kinetic:'Kinetic',bounce:'Bounce',pop:'Pop',glitch:'Glitch',spin3d:'Spin',fade:'Fade in',rise:'Rise',elastic:'Elastic'}
PANEL.clip=(box,c)=>{
  if(!c){
    nothing(box,'Choose a clip in the timeline or on the picture to change its size, words, speed or sound.')
    const b=part(box,'canvas','Background')
    choice(b,'Behind clips',[['blur','Blurred film'],['plain','Colour']],()=>p.backdrop?.[0]==='blur'?'blur':'plain',v=>run(v==='blur'?'PROJECT background blur 24':'PROJECT background #000000'))
    const line=document.createElement('div'),i=node('input','',line);i.type='color';i.setAttribute('aria-label','Background colour');labelled(b,'Colour',line)
    i.onchange=()=>run('PROJECT background '+i.value);syncs.push(()=>{i.value=p.background.slice(0,7);i.disabled=!!p.backdrop})
    return
  }
  const a=p.assets[c.asset],sound=isSound(c.track),live=()=>p.clips[selected],top=heading(box,also.size?chosen().length+' clips':c.text||selected)
  iconButton('trash','Delete',top,()=>$('remove').onclick())
  if(c.kind==='text')words(part(box,'words','Words'),live)
  const t=part(box,'time','Time')
  numberField(t,'Start (s)',()=>live().at,v=>run([{command:'CLIP',args:['move',selected,'AT',String(Math.max(0,v))]}],revision),{min:0})
  numberField(t,'Length (s)',()=>live().dur,v=>run([{command:'CLIP',args:['trim',selected,onGrid(live().at),String(live().at+v),...(closing(c.track)?['RIPPLE','all']:[])]}],revision),{min:.02})
  if(c.kind==='clip'&&!a.still){
    numberField(t,'Speed (×)',()=>live().remap?null:live().length/live().span,v=>run([{command:'SPEED',args:['set',selected,String(v),...(a.audio?['PRESERVE','on']:[]),...(closing(c.track)?['RIPPLE','all']:[])]}],revision),{min:.1,step:.05})
    if(!sound)picker(t,'Speed ramp',[['','None'],['hero','Slow in the middle'],['montage','Fast, slow, fast'],['bullet','Bullet time'],['jump','Jump'],['flash-in','Flash in'],['flash-out','Flash out'],['rush','Slow, fast, slow'],['double','Slow twice'],['wave','Waves']],()=>live().remap?'own':'',v=>run([v?{command:'SPEED',args:['curve',selected,'PRESET',v,'HYPERFRAME','off']}:{command:'KEYFRAME',args:['clear',selected+'.time']}],revision)).add(new Option('As drawn in Curves','own'))
  }
  if(!sound&&!a?.still&&!['shape','adjust','waveform'].includes(c.kind)){
    if(!plays)ask('TIME list').then(r=>{plays=r.plays;built='';panels()}).catch(()=>{})
    picker(t,'Play with time',[['','Normal'],...(plays||[]).map(x=>[x.name,x.about])],()=>live().plays?.[0]?.name||'',v=>run([v?{command:'TIME',args:['add',selected,v]}:{command:'TIME',args:['off',selected]}],revision))
  }
  if(c.formula)formula_(part(box,'formula','Formula'),live)
  if(!sound&&a?.still&&!c.cutout){
    const b=part(box,'popout','Let the subject step out'),line=node('div','',b,'line')
    for(const [v,w,about] of [['sticker','Sticker','White edge and shadow'],['shadow','Shadow','Soft shadow on its own background'],['glow','Glow','Light around the subject']]){const x=node('button',w,line,'small');x.title=about;x.onclick=()=>run([{command:'POPOUT',args:[selected,'STYLE',v]}],revision)}
    node('small','Finds the main subject of the photo and puts it in front of its own background. Best with one clear subject.',b)
  }
  if(!sound&&c.kind==='clip'&&a.width)cutPanel(part(box,'cutting','Cut out exactly'),live)
  if(!sound){
    const b=part(box,'place','Size and place')
    if(c.kind==='clip'){
      choice(b,'Picture',[[false,'Show all'],[true,'Fill the canvas']],()=>!!live().cover,v=>change({cover:v?'on':'off'}))
      const s=picker(b,'Crop',[['','As recorded'],...['16:9','9:16','4:5','1:1','21:9'].map(r=>[r,r])],()=>live().crop?'own':'',v=>run([v?{command:'CROP',args:[selected,v]}:{command:'SET',args:[selected,'CROP','off']}],revision));s.id='aspect'
      s.add(new Option('Cropped','own'))
    }
    if(c.kind==='clip'&&!a.still)picker(b,'Steady',[['','As recorded'],['smooth','Take the shaking out'],['still','Like on a tripod']],()=>live().steady?.mode||'',async v=>{
      msg(v?'Measuring how the camera moves…':'');busy++
      try{const r=await run([{command:'STABILIZE',args:v?[selected,'MODE',v]:[selected,'off']}],revision);if(r&&v)msg(r.warnings.find(w=>w.code==='steadied')?.message||'Steady')}finally{busy--}
    })
    dial(b,'scale','Size',{min:0,max:300,times:100})
    dial(b,'x','Across',{min:0,max:100,step:.5,times:100});dial(b,'y','Down',{min:0,max:100,step:.5,times:100})
    dial(b,'rotation','Turn',{min:-180,max:180});dial(b,'opacity','Opacity',{min:0,max:100,times:100})
    const m=node('div','',b,'line')
    for(const [f,w] of [['fliph','Mirror'],['flipv','Upside down']]){const x=node('button',w,m,'small');x.onclick=()=>change({[f]:live()[f]?'off':'on'});syncs.push(()=>x.setAttribute('aria-pressed',String(!!live()[f])))}
    node('button','Back to normal',m,'small').onclick=()=>{
      const moving=['scale','x','y','rotation','opacity'].filter(k=>live().keys[k]?.length)
      run([...moving.map(k=>({command:'KEYFRAME',args:['clear',selected+'.'+k]})),{command:'SET',args:[selected,'scale','1','x','.5','y','.5','rotation','0','opacity','1']}],revision)
    }
    const e=part(box,'ends','Entrance and exit')
    for(const [side,field,label] of [['in','intro','Comes in'],['out','outro','Goes out']]){
      const line=document.createElement('div');line.className='line'
      const s=node('select','',line),n=node('input','',line);s.setAttribute('aria-label',label);n.type='number';n.min=.05;n.step=.05;n.setAttribute('aria-label',label+', seconds')
      s.add(new Option('Cut',''));for(const k of ['fade','slide','push','pop','zoom','zoom-out','whip','wipe','spin','bounce','flip','pendulum','shake','black','white','glitch','distort','luma','burn','leak'])s.add(new Option(k[0].toUpperCase()+k.slice(1).replace('-',' '),k))
      labelled(e,label,line);s.onchange=n.onchange=()=>run([{command:'TRANSITION',args:s.value?[selected,side,s.value,String(+n.value||.4)]:[selected,side,'off']}],revision)
      syncs.push(()=>{const v=live()[field];if(v&&![...s.options].some(o=>o.value===v[0]))s.add(new Option(v[0],v[0]));s.value=v?.[0]||'';if(!n.typing)n.value=tidy(v?.[1]??.4);n.disabled=!v})
    }
    node('button','See all transitions',e,'small').onclick=()=>$('transitions').click()
  }
  if(a?.audio||c.sequence)voice(part(box,'sound','Sound'),live,a)
  if(!sound){
    const m=part(box,'blend','Mixing with what is behind')
    picker(m,'Blend',['normal','multiply','screen','overlay','softlight','hardlight','darken','lighten','dodge','burn','difference','exclusion','hue','saturation','color','luminosity'].map(k=>[k,k[0].toUpperCase()+k.slice(1)]),()=>live().blend||'normal',v=>change({blend:v}))
    if(c.kind==='clip')picker(m,'Cut out',[['','Off'],['#00ff00','Green screen'],['#0000ff','Blue screen'],['person','The main subject']],()=>live().cutout?'person':live().chroma||'',v=>v==='person'?change({cutout:'on'}):v?change({chroma:v,cutout:'off'}):change({cutout:'off',chroma:'off'}))
  }
  const more=part(box,'more','More'),line=node('div','',more,'line'),act=(name,title,go,id)=>{const b=node('button',name,line,'small');b.title=title;b.onclick=go;if(id)b.id=id}
  act('Duplicate','Put a copy after it',()=>copies(chosen(),null))
  if(c.kind==='clip'&&a.audio)act('Transcript','Cut by choosing spoken words',()=>speech(),'speech')
  if(c.kind==='clip'&&!a.still){
    act('Reverse','Play it backwards',()=>run([{command:'CLIP',args:['reverse',selected]}],revision))
    if(!sound)act('Freeze','Hold the picture at the playhead',()=>inside(live())?run([{command:'CLIP',args:['freeze',selected,'AT','f:'+seek.value]}],revision):msg('Put the playhead over the clip first'))
    if(a.audio&&!sound)act('Take sound out','Put the sound on a row of its own',()=>run([{command:'CLIP',args:['extract',selected,'AS',unused(selected+'-sound',p.clips)]}],revision))
    if(!sound)act('Follow a face','Move the crop with a face',()=>run([{command:'REFRAME',args:[selected]}],revision))
    if(a.audio&&!sound)act('Second camera','Switch the picture to another recording of the same moment',()=>cameras(),'syncCam')
  }
  if(c.scene)act('Layers','Move single parts of this scene',()=>layers(),'layerEdit')
  if(c.template)act('Change the design','Edit its words and colours',()=>$('designs').click())
  if(!sound){act('Copy look','Remember colours, effects and size',()=>{look=selected;msg('Copied the look of '+selected)});act('Paste look','Give this clip the remembered look',()=>look&&p.clips[look]&&look!==selected?run([{command:'CLIP',args:['attributes',look,'TO',selected]}],revision):msg('Copy the look of another clip first'))}
}
let look=null,plays=null
function formula_(b,live){
  const f=()=>live()?.formula||{},t=document.createElement('textarea');t.id='tex';t.rows=2;t.spellcheck=false;labelled(b,'Text',t)
  t.onchange=()=>run([{command:'FORMULA',args:['set',selected,t.value]}],revision);syncs.push(()=>{if(!t.typing)t.value=f().tex||''})
  numberField(b,'Size',()=>f().size,v=>run([{command:'FORMULA',args:['set',selected,'SIZE',String(v)]}],revision),{min:8,step:2})
  numberField(b,'Writes itself in (s)',()=>f().write?.time||0,v=>run([{command:'FORMULA',args:['set',selected,'WRITE',String(v)]}],revision),{min:0,step:.1})
  const line=document.createElement('div'),i=node('input','',line);i.type='color';i.setAttribute('aria-label','Colour of the formula');labelled(b,'Colour',line)
  i.onchange=()=>run([{command:'FORMULA',args:['set',selected,'COLOR',i.value]}],revision);syncs.push(()=>{const v=f().fill;i.value=/^#[0-9a-f]{6}/i.test(v||'')?v.slice(0,7):'#ffffff'})
  node('small','Powers with ^, indices with _, then \\frac{a}{b}, \\sqrt{x}, \\int_0^\\infty, \\sum_{n=1}^{N}, \\pi, \\theta and many more.',b)
}
function words(b,live){
  const t=document.createElement('textarea');t.id='words';t.rows=2;labelled(b,'Text',t)
  t.onchange=()=>{if(t.value&&t.value!==live().text)change({text:t.value},[selected])}
  syncs.push(()=>{if(!t.typing)t.value=live().text})
  const f=node('div','',b,'fontbox');f.id='wordfont';fontBox(f,'',live().font||'')
  const i=f.querySelector('input'),use=()=>{if(i.value.trim())change({font:i.value.trim()})}
  i.addEventListener('change',use);f.addEventListener('click',e=>{if(e.target.closest('.fontlist button'))use()})
  syncs.push(()=>{i.placeholder=live().font?'Now '+live().font:'Name or look, such as bold condensed'})
  dial(b,'size','Letter size',{min:8,max:Math.round(p.height/2)});dial(b,'tracking','Spacing',{min:-10,max:60});dial(b,'leading','Line height',{min:.7,max:2.5,step:.02})
  choice(b,'Lines',[['left','Left'],['center','Middle'],['right','Right']],()=>live().align||'center',v=>change({align:v}))
  colour(b,'color','Colour');colour(b,'gradient','Second colour',{off:'off',first:'#81f2c3'});colour(b,'box','Box',{off:'off',first:'#0b0e11',alpha:'b8'})
  const line=document.createElement('div');line.className='line'
  const ink=node('input','',line),wide=node('input','',line);ink.type='color';ink.setAttribute('aria-label','Outline colour');wide.type='number';wide.min=0;wide.step=1;wide.setAttribute('aria-label','Outline width');labelled(b,'Outline',line)
  ink.onchange=wide.onchange=()=>change({strokes:+wide.value>0?JSON.stringify([[ink.value,+wide.value]]):'off'})
  syncs.push(()=>{const [q,w]=live().strokes?.[0]||['#000000',0];ink.value=q.slice(0,7);if(!wide.typing)wide.value=w})
  picker(b,'Letters move',[['','Still'],...Object.entries(TEXTSTYLES)],()=>live().style||'',v=>change({style:v||'off'}))
}

// ---------------------------------------------------------------- colour

let forAll=false
const TONES=[['exposure','Light',.05],['contrast','Contrast',1],['highlights','Bright parts',1],['shadows','Dark parts',1],['whites','White',1],['blacks','Black',1],['temperature','Warmth',1],['tint','Tint',1],['saturation','Colour',1],['vibrance','Soft colour',1],['fade','Faded',1]]
const FINISH=[['sharpen','Sharpness',.05,0,2],['clarity','Clarity',.05,0,2],['vignette','Dark corners',.05,0,1.5],['grain','Grain',.005,0,.12],['blur','Blur',1,0,60],['glow','Glow',1,0,60]]
PANEL.look=(box,c)=>{
  if(c&&isSound(c.track))c=null
  if(!duration)return nothing(box,'Add a film first. Then this panel changes its colours.')
  const top=heading(box,forAll||!c?'The whole film':selected),g=node('div','',top,'choice')
  for(const [v,w] of [[false,'Clip'],[true,'Whole film']]){const b=node('button',w,g);b.disabled=!v&&!c;b.setAttribute('aria-pressed',String((forAll||!c)===v));b.onclick=()=>{forAll=v;built='';panels()}}
  const all=forAll||!c,id=all?'fx-all':selected,live=()=>p.clips[id]||{keys:{}}
  const save=values=>all?run([{command:'ADJUST',args:['all',...Object.entries(values).flatMap(([k,v])=>[k,String(v)])]}],revision):change(values)
  const quick=node('div','',box,'line'),fixed=node('button','Correct automatically',quick,'small');fixed.id='autoColour';fixed.title='Measures the picture and changes only what is needed'
  fixed.onclick=()=>run([{command:'COLOR',args:['auto',all?'all':selected]}],revision).then(r=>{
    if(!r)return
    const rows=r.results[0].clips,found=[...new Set(rows.flatMap(x=>x.found))];msg(found.length?'Corrected: '+listed(found.slice(0,4)):'The colours are fine as they are')
  })
  if(!all&&c.kind==='clip'){
    const grey=node('button','White balance',quick,'small');grey.title='Click on something that is white or grey in reality';grey.onclick=whiteBalance
    const others=Object.keys(p.clips).filter(k=>k!==selected&&p.clips[k].kind==='clip'&&!isSound(p.clips[k].track))
    if(others.length){const s=node('select','',quick);s.setAttribute('aria-label','Make it look like another shot');s.add(new Option('Make it look like…',''));for(const k of others)s.add(new Option(k,k));s.onchange=()=>s.value&&run([{command:'COLOR',args:['match',selected,'TO',s.value]}],revision)}
  }
  const row=(b,[k,label,step,min,max])=>dial(b,k,label,{step,min,max,get:()=>all?live()[k]??0:valueNow(live(),k),save:v=>save({[k]:v}),still:all})
  const t=part(box,'tones','Light and colour');for(const r of TONES)row(t,r)
  if(!kept.folded||!('scopes' in kept.folded))keep({folded:{...kept.folded,scopes:true}}) // Closed until somebody wants it, because it takes time
  scopes(part(box,'scopes','Measuring screens'))
  const w=node('div','',part(box,'wheels','Colour balance'),'wheels')
  ;['Dark parts','Middle','Bright parts'].forEach((label,i)=>wheel(w,label,i,live,save))
  const l=part(box,'lut','Look file')
  picker(l,'File',[['','None'],...(files.luts||[]).map(f=>[f.name,f.name])],()=>live().lut||'',v=>save({lut:v||'off'}))
  if(!files.luts?.length)node('small','Import a .cube file to use a look from another program.',l)
  dial(l,'intensity','Strength',{min:0,max:100,times:100,get:()=>live().intensity??1,save:v=>save({intensity:v}),still:true})
  const f=part(box,'finish','Finish');for(const r of FINISH)row(f,r)
  const m=node('div','',box,'line')
  node('button','Ready-made looks',m,'small').onclick=()=>{fxGroup='look';$('effects').click()}
  node('button','Reset',m,'small').onclick=()=>save({...Object.fromEntries([...TONES,...FINISH].filter(([k])=>live()[k]!==undefined).map(([k])=>[k,0])),wheels:'off',lut:'off'})
  if(!all&&c.kind==='clip'){
    const others=Object.keys(p.clips).filter(k=>k!==selected&&p.clips[k].kind==='clip'&&!isSound(p.clips[k].track))
    if(others.length)node('button','Use on all shots',m,'small').onclick=()=>{
      const v=[...TONES,...FINISH].map(([k])=>[k,live()[k]??0]).flat();if(live().wheels)v.push('wheels',JSON.stringify(live().wheels));if(live().lut)v.push('lut',live().lut,'intensity',live().intensity??1)
      run(others.map(k=>({command:'SET',args:[k,...v.map(String)]})),revision)
    }
  }
}
const ANGLES=[90,210,330].map(a=>a*Math.PI/180) // Red, green and blue on the wheel
function wheel(box,label,i,live,save){
  const w=node('div','',box),d=node('div','',w,'wheel'),dot=node('i','',d),s=node('input','',w),usual=i?1:0,reach=i?.45:.14
  node('small',label,w);d.tabIndex=0;d.setAttribute('role','group');s.type='range';s.min=-1;s.max=1;s.step=.02;s.setAttribute('aria-label',label+', brightness')
  const get=()=>{const v=(live().wheels||[[0,0,0],[1,1,1],[1,1,1]])[i].map(x=>(x-usual)/reach),m=(v[0]+v[1]+v[2])/3;return{m,x:2/3*v.reduce((q,z,n)=>q+(z-m)*Math.cos(ANGLES[n]),0),y:2/3*v.reduce((q,z,n)=>q+(z-m)*Math.sin(ANGLES[n]),0)}}
  const put=({m,x,y})=>{const all=structuredClone(live().wheels||[[0,0,0],[1,1,1],[1,1,1]]);all[i]=ANGLES.map(a=>+(usual+reach*(m+x*Math.cos(a)+y*Math.sin(a))).toFixed(4));save({wheels:JSON.stringify(all)})}
  const show=v=>{dot.style.left=50+42*v.x+'%';dot.style.top=50-42*v.y+'%';d.setAttribute('aria-label',`${label}: arrow keys move the colour, 0 resets it. Now ${Math.round(Math.hypot(v.x,v.y)*100)}% strong`)}
  syncs.push(()=>{const v=get();show(v);if(!s.matches(':active'))s.value=v.m})
  s.onchange=()=>put({...get(),m:+s.value})
  d.onpointerdown=e=>{
    d.setPointerCapture(e.pointerId);let v=get()
    const at=m=>{const b=d.getBoundingClientRect();let x=((m.clientX-b.left)/b.width-.5)/.42,y=-((m.clientY-b.top)/b.height-.5)/.42;const n=Math.max(1,Math.hypot(x,y));v={...v,x:x/n,y:y/n};if(Math.hypot(v.x,v.y)<.06)v.x=v.y=0;show(v)}
    at(e);d.onpointermove=at;d.onpointerup=()=>{d.onpointermove=null;put(v)};d.onpointercancel=()=>{d.onpointermove=null;show(get())}
  }
  d.ondblclick=()=>put({...get(),x:0,y:0})
  d.onkeydown=e=>{const v=get(),m={ArrowLeft:[-.06,0],ArrowRight:[.06,0],ArrowUp:[0,.06],ArrowDown:[0,-.06]}[e.key];if(m){e.preventDefault();e.stopPropagation();put({...v,x:clamp(v.x+m[0],-1,1),y:clamp(v.y+m[1],-1,1)})}else if(e.key==='0')put({...v,x:0,y:0})}
}

// ---------------------------------------------------------------- sound

const VOICES=[['','As recorded'],['clean','Clean'],['warm','Warm'],['bright','Bright'],['phone','Telephone']]
function voice(b,live,a){
  dial(b,'volume','Volume',{min:0,max:200,times:100});dial(b,'pan','Left, right',{min:-100,max:100,times:100})
  numberField(b,'Fade in (s)',()=>live().fadein||0,v=>change({fadein:v}),{min:0});numberField(b,'Fade out (s)',()=>live().fadeout||0,v=>change({fadeout:v}),{min:0})
  if(a){
    picker(b,'Voice',VOICES,()=>live().dsp?.voice||'',v=>run([{command:'AUDIO',args:['dsp',selected,'voice',v||'off']}],revision))
    picker(b,'Less noise',[['','Off'],['8','A little'],['14','More'],['22','Strong']],()=>live().dsp?.denoise||'',v=>run([{command:'AUDIO',args:['dsp',selected,'denoise',v||'off']}],revision))
  }
  const others=()=>Object.keys(p.clips).filter(k=>k!==selected&&p.assets[p.clips[k].asset]?.audio)
  if(others().length)picker(b,'Quieter under',[['','Nothing'],...others().map(k=>[k,k])],()=>live().duck?.[0]||'',v=>run([{command:'AUDIO',args:v?['duck',selected,'UNDER',v,'-14dB']:['duck',selected,'off']}],revision))
  const m=node('div','',b,'line'),x=node('button','Silent',m,'small');x.onclick=()=>change({mute:live().mute?'off':'on'});syncs.push(()=>x.setAttribute('aria-pressed',String(!!live().mute)))
}
let levels=null // The last measurement, and the revision it belongs to
PANEL.sound=(box,c)=>{
  const heard=Object.keys(p.tracks).filter(k=>Object.values(p.clips).some(c=>c.track===k&&(c.sequence||p.assets[c.asset]?.audio)))
  if(!heard.length)return nothing(box,'Nothing here makes a sound yet. Import music or a film with sound.')
  heading(box,'Mixer')
  for(const k of heard){
    const tr=()=>p.tracks[k]||{},r=node('div','',box,'strip-row');node('b',k,r)
    for(const [f,w,t] of [['mute','Silent','Silence this row'],['solo','Only this','Hear only this row, also in the export']]){const b=node('button',w,r,'small');b.title=t;b.onclick=()=>run([{command:'TRACK',args:[f,k,tr()[f]?'off':'on']}]);syncs.push(()=>b.setAttribute('aria-pressed',String(!!tr()[f])))}
    for(const [f,w,min,max,usual] of [['volume','Volume',0,200,1],['pan','Side',-100,100,0]]){
      const d=node('div','',r,'dial');node('label',w,d);const s=node('input','',d),n=node('input','',d);Object.assign(s,{type:'range',min,max,step:1});n.type='number';n.step=1
      s.setAttribute('aria-label',`${w} of ${k}`);n.setAttribute('aria-label',`${w} of ${k} in percent`);const put=v=>run([{command:'TRACK',args:[f,k,String(v/100)]}])
      s.oninput=()=>{n.value=s.value};s.onchange=()=>put(+s.value);n.onchange=()=>Number.isFinite(n.valueAsNumber)&&put(n.valueAsNumber)
      syncs.push(()=>{const v=Math.round((tr()[f]??usual)*100);if(!s.matches(':active'))s.value=v;if(!n.typing)n.value=v})
    }
    const m=node('div','',r,'meter'),i=node('i','',m);syncs.push(()=>{const x=levels?.data.tracks[k];i.style.width=x?.peak_db!=null?clamp((x.peak_db+48)/48*100,0,100)+'%':'0';i.className=x?.peak_db>0?'hot':'';m.title=x?`Peak ${x.peak_db} dB, loudness ${x.lufs??'too short to tell'} LUFS`:'Not measured';m.style.opacity=levels?.revision===revision?1:.35})
  }
  const m=part(box,'master','The whole film')
  picker(m,'Loudness',[['','As mixed'],['-14','For the web, −14'],['-16','For podcasts, −16'],['-23','For television, −23']],()=>p.master?String(p.master.lufs):'',v=>run(v?'AUDIO master LUFS '+v+' PEAK -1':'AUDIO master off'))
  const line=node('div','',m,'line'),b=node('button','Measure',line,'small'),out=node('small','',line)
  b.onclick=async()=>{b.disabled=true;busy++;msg('Listening to the whole film…');try{levels={data:await ask('INSPECT loudness'),revision};msg('Measured')}catch(e){tell(e)}finally{busy--;b.disabled=false;panels()}}
  syncs.push(()=>{const x=levels?.data.mix;out.textContent=!x?'Shows how loud the film is':`${x.lufs??'?'} LUFS, highest peak ${x.peak_db??'?'} dB${levels.revision===revision?'':' (before the last change)'}`})
  if(c&&(p.assets[c.asset]?.audio||c.sequence))voice(part(box,'sound',''+selected),()=>p.clips[selected]||{},p.assets[c.asset])
  else nothing(box,'Choose a clip with sound to clean its voice, fade it, or lower it under speech.')
}
