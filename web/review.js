// Editing by speech, a second camera, scene layers, finding shots, and goals.
async function speech(){
  if(!selected)return msg('Choose a clip with speech first')
  const id=selected, rev=revision, mode=$('speechMode'), field=$('speechRange')
  const cmd=(action,args=[])=>[{command:'TRANSCRIPT',args:[action,id,...args]}]
  const button=$('speechApply'), review=$('speechReview')
  let generation=0
  const audio=$('hearCut'), chosen=new Set()
  const reset=()=>{audio.pause();audio.hidden=true;generation++;button.disabled=true;review.textContent=''}
  reset()
  mode.value='delete';field.value='';field.hidden=false
  field.oninput=reset
  try{
    msg('Looking for spoken words locally...')
    const result=await execute(cmd('list'),rev)
    if(result.status!=='ok')throw Error(result.error)
    const words=$('speechWords')
    words.replaceChildren()
    const suggestions=result.results[0].fillers
    function drawWords(){
      words.replaceChildren()
      field.hidden=['select','fillers'].includes(mode.value)
      for(const w of result.results[0].words){
        const filler=suggestions.includes(w.id)
        if(mode.value==='fillers'&&!filler)continue
        const b=node('button','',words,filler?'filler':'')
        node('span',w.id+' '+w.text,b)
        b.title=w.start.toFixed(2)+'s, sentence '+w.sentence
        b.setAttribute('aria-pressed',String(chosen.has(w.id)))
        b.onclick=()=>{
          reset()
          if(mode.value!=='fillers')mode.value='select'
          if(chosen.has(w.id))chosen.delete(w.id);else chosen.add(w.id)
          drawWords()
        }
      }
      if(mode.value==='fillers'&&!words.childElementCount)words.textContent='No suggested fillers'
    }
    mode.onchange=()=>{reset();chosen.clear();field.value='';drawWords()}
    drawWords()
    $('speechPanel').onclose=reset
    if(!words.childElementCount)return msg('No words detected')
    $('speechPanel').showModal()
    msg('Review word times before cutting')
    $('speechCheck').onclick=async()=>{
      reset()
      if(field.hidden&&!chosen.size){review.textContent='Select the words to remove first';return}
      const stamp=generation,script=field.hidden?cmd('select',[...chosen].map(String)):cmd(mode.value,field.value.trim().split(/\s+/).filter(Boolean))
      try{
        const r=await api('/exec',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({script,expect_revision:rev,dry_run:true})})
        if(stamp!==generation)return
        if(r.status!=='ok')throw Error(r.error)
        const cuts=r.results[0].cuts
        review.textContent=cuts.length?'Remove from every track (seconds) '+cuts.map(([a,b])=>a.toFixed(3)+' to '+b.toFixed(3)).join(', '):'No matching cuts'
        cuts.forEach((cut,i)=>{
          node('button','Hear cut '+(i+1),review).onclick=async()=>{
            try{
              const heard=await execute([{command:'TRANSCRIPT',args:['hear',String(i+1),...script[0].args]}],rev)
              if(stamp!==generation)return
              if(heard.status!=='ok')throw Error(heard.error)
              audio.src=heard.results[0].audio;audio.hidden=false;await audio.play()
            }catch(e){node('span',e.message,review)}
          }
        })
        button.disabled=!cuts.length
        button.onclick=()=>{$('speechPanel').close();run(script,rev)}
      }catch(e){review.textContent=e.message}
    }
  }catch(e){tell(e)}
}

function cameras(){
  const ids=Object.keys(p.assets).filter(id=>p.assets[id].audio&&p.assets[id].width&&id!==p.clips[selected]?.asset),list=$('cameraName'),rev=revision
  if(!ids.length)return msg('Import the other recording first. It needs sound to be lined up')
  list.replaceChildren();for(const id of ids)list.add(new Option(id,id))
  $('cameraGo').onclick=()=>run([{command:'MULTICAM',args:[selected,list.value,'AT','f:'+seek.value,'SYNC']}],rev)
  $('cameraDialog').showModal()
}

function layers(){
  const clip=p.clips[selected], scene=clip?.scene, doc=p.scenes?.[scene], rev=revision
  if(!doc)return msg('Choose a scene in the timeline first')
  if(Object.values(p.clips).some(c=>c.scene===scene&&p.tracks[c.track].lock))
    return msg('Unlock all tracks using this scene first')
  const list=$('layerName'), fields={x:$('layerX'),y:$('layerY'),in:$('layerIn'),out:$('layerOut')}
  const entries=[]
  list.replaceChildren()
  function collect(rows,path){
    rows.forEach((row,i)=>{
      const key=path+'.'+i
      node('option',row.id||key,list).value=String(entries.length)
      entries.push({row,key})
      collect(row.children||[],key+'.children')
    })
  }
  collect(doc.layers||[],'layers')
  if(!entries.length)return msg('This scene has no layers')
  list.onchange=()=>{
    const {row,key}=entries[+list.value]
    const original={x:0,y:0,in:0,out:doc.duration||clip.dur,...row}
    $('layerWarning').textContent=''
    for(const [prop,input] of Object.entries(fields)){
      input.disabled=typeof original[prop]!=='number'
      input.value=input.disabled?'':original[prop]
    }
    $('layerSave').onclick=async()=>{
      const edits=[]
      for(const [prop,input] of Object.entries(fields)){
        if(input.disabled)continue
        const v=input.valueAsNumber
        if(!Number.isFinite(v)||!input.validity.valid||fields.out.valueAsNumber<=fields.in.valueAsNumber){
          $('layerWarning').textContent='Enter numbers and set the end after the start.'
          return
        }
        if(v!==original[prop])edits.push({command:'SCENE',args:['set',scene,key+'.'+prop,String(v)]})
      }
      $('layerPanel').close()
      if(edits.length)await run(edits,rev)
    }
  }
  list.onchange()
  $('layerPanel').showModal()
}

// Describe a shot in plain words and place it on the timeline.
$('seek4').onsubmit=async e=>{
  e.preventDefault()
  const words=$('wanted').value.trim(),box=$('found');if(!words)return box.replaceChildren()
  const button=$('seek4').querySelector('button');button.disabled=true
  msg('Looking through your footage. The first time takes longer.')
  try{
    const r=await execute([{command:'FIND',args:[words,'IN','all','--limit','6','--thumbs']}])
    if(r.status!=='ok')throw Error(r.error.replace(/^\w+Error: /,''))
    const found=r.results[0];box.replaceChildren()
    // The closest picture always exists. Show weak ones only when there is nothing better.
    if(!found.weak_only)found.results=found.results.filter(m=>m.match!=='weak')
    node('small',found.note,box)
    for(const m of found.results){
      const shot=node('button','',box,'match '+m.match),still=p.assets[m.asset].still
      const im=node('img','',shot);im.src=m.picture;im.alt=''
      node('span',m.asset+(still?'':', '+m.start.toFixed(1)+' to '+m.end.toFixed(1)+' s'),shot)
      shot.title='Add this shot at the end of the main row'
      shot.onclick=()=>{
        const row=mainRow(),at=Math.max(0,...Object.values(p.clips).filter(c=>c.track===row).map(c=>c.at+c.dur))
        run([{command:'CLIP',args:['add',m.asset,'ON',row,'AT',String(at),...(still?[]:['IN',String(m.start),'OUT',String(m.end)]),'AS',unused(m.asset,p.clips)]}])
      }
    }
    msg(found.weak_only?'Nothing matches well. Try other words.':found.results.length+(found.results.length>1?' shots':' shot')+' found. Click to add.')
  }catch(err){tell(err)}finally{button.disabled=false}
}

$('goals').onclick=()=>{
  const original=p.brief||{},rev=revision,form=$('goalForm'),dialog=$('goalDialog')
  const time=$('goalTime'),size=$('goalSize'),words=$('goalText'),note=$('goalError')
  time.value=typeof original.duration==='number'?original.duration:''
  time.placeholder=typeof original.duration==='object'?'Keep existing range':'Any'
  size.value=original.size||''
  words.value=(original.text||[]).map(r=>r.text).join('\n')
  const initial=[time.value,size.value,words.value]
  note.textContent=''
  $('goalClose').onclick=()=>dialog.close()
  async function save(script){
    const result=await run(script,rev)
    if(!result){note.textContent='Could not save. Close and reopen Goals to review current values.';return false}
    dialog.close()
    return true
  }
  form.onsubmit=async e=>{
    e.preventDefault()
    const b={...original}
    if(time.value!==initial[0]){
      if(time.value)b.duration=Number(time.value)
      else delete b.duration
    }
    if(size.value)b.size=size.value
    else delete b.size
    if(words.value!==initial[2]){
      const rows=words.value.split('\n').map(s=>s.trim()).filter(Boolean)
      if(rows.length)b.text=rows.map(text=>({text}))
      else delete b.text
    }
    await save([{command:'BRIEF',args:Object.keys(b).length?['set',JSON.stringify(b)]:['clear']}])
  }
  $('socialApply').onclick=async()=>{
    if(await save('SOCIAL '+$('socialChoice').value)&&duration)await check()
  }
  dialog.showModal()
}
