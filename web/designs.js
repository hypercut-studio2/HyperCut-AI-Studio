// Ready-made designs with fields, and choosing a font by describing it.
function fontBox(box,value,now){
  box.replaceChildren()
  const label=node('label','Font',box),input=node('input','',label),find=node('button','Find fonts',box),list=node('div','',box,'fontlist')
  input.value=value;input.placeholder=now?'Now '+now:'Name or look, such as bold condensed'
  find.type='button'
  const search=async()=>{
    find.disabled=true;list.textContent='Looking through your fonts. The first time takes longer.'
    try{
      const r=await execute([{command:'FONTS',args:[input.value.trim(),'--limit','12','--thumbs']}])
      if(r.status!=='ok')throw Error(r.error)
      const found=r.results[0];list.replaceChildren()
      if(!found.results.length)list.textContent='No font fits. Try other words.'
      for(const f of found.results){
        const b=node('button','',list),im=node('img','',b)
        b.type='button';b.title=f.name+' · '+f.licence;im.src=f.picture;im.alt=f.name
        b.onclick=()=>{
          input.value=f.name+(f.weights.length>1&&/bold/i.test(input.value)&&f.weights.includes(700)?' Bold':'')
          for(const x of list.children)x.setAttribute('aria-pressed',String(x===b))
        }
      }
    }catch(e){list.textContent=e.message}finally{find.disabled=false}
  }
  find.onclick=search
  input.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();search()}}
}
// A formula is set like a design, although the engine draws it from its text.
const FORMULA={name:'formula',about:'Powers, fractions, roots, sums and integrals. It can write itself.',duration:4,fields:{
  formula:{default:'e^{i\\pi} + 1 = 0',about:'^ power, _ index, \\frac{a}{b}, \\sqrt{x}, \\int_0^\\infty, \\sum_{n=1}^{N}, \\theta'},colour:{type:'color',default:'#ffffff'},writes_itself_in:{type:'number',default:1.2,about:'Seconds. 0 shows it at once'}}}
// Moving graphs. The numbers are written as people write them: a name and a number in each line.
const CHART={name:'graph',about:'Columns, bars, lines and shares that draw themselves, with numbers that count up.',duration:4,fields:{
  kind:{type:'choice',options:{column:'Columns',bar:'Lying bars',line:'Line',area:'Filled line',pie:'Pie',donut:'Ring',number:'One large number',progress:'Progress ring'},default:'column'},
  numbers:{type:'lines',default:'Mon 3\nTue 5\nWed 8',about:'One line for each: a name and a number. Or the name of a CSV file in your media'},
  title:{default:''},unit:{default:'',about:'Stands behind each number, such as % or km'},stands_out:{default:'',about:'A name that keeps its colour while the others turn grey'},colour:{type:'color',default:'#36c5b0'}}}
function chartData(text){
  const t=text.trim();if(/\.csv$/i.test(t))return t
  const rows=t.split(/\n|;/).map(l=>l.trim()).filter(Boolean).map(l=>{const m=/^(.*?)[\s:=]*(-?[\d][\d.,\u00a0 ]*)\s*%?$/.exec(l);if(!m)throw Error(`“${l}” needs a name and a number`);let n=m[2].replace(/[\s\u00a0]/g,'');n=/,\d{1,2}$/.test(n)&&!n.includes('.')?n.replace(',','.'):n.replaceAll(',','');return [m[1].trim(),+n]})
  return JSON.stringify(rows)
}
$('designs').onclick=async()=>{
  const dialog=$('designDialog'),pick=$('designName'),box=$('designFields'),note=$('designError'),rev=revision
  try{
    const r=await execute('TEMPLATE list');if(r.status!=='ok')throw Error(r.error)
    const {templates:all,brands}=r.results[0];all.push(CHART,FORMULA)
    const old=p.clips[selected]?.template,look=brands[old?.brand]||{}
    pick.replaceChildren();note.textContent=''
    for(const t of all)node('option',t.name.replaceAll('-',' '),pick).value=t.name
    let inputs={}
    const draw=()=>{
      const t=all.find(x=>x.name===pick.value),given=old?.name===t.name?old.values:{}
      box.replaceChildren();inputs={};$('designAbout').textContent=t.about
      if(!old)$('designTime').value=t.duration
      for(const [k,f] of Object.entries(t.fields)){
        const now=given[k]??look[f.brand]??f.default??''
        if(f.type==='font'){const d=node('div','',box,'fontbox');fontBox(d,now,'');inputs[k]=d.querySelector('input')}
        else{
          const label=node('label',{accent:'Main colour',paper:'Background colour'}[k]||k[0].toUpperCase()+k.slice(1).replaceAll('_',' '),box)
          const i=inputs[k]=node(['image','choice'].includes(f.type)?'select':f.type==='lines'?'textarea':'input','',label)
          if(f.type==='choice')for(const [v,w] of Object.entries(f.options))i.add(new Option(w,v))
          else if(f.type==='lines')i.rows=5
          else if(f.type==='image'){
            node('option','None',i).value=''
            for(const id of Object.keys(p.assets).filter(id=>p.assets[id].width))node('option',id,i).value=id
          }else{i.type={color:'color',number:'number'}[f.type]||'text';if(f.type==='number')i.step='any'} // Otherwise 1.2 cannot be sent
          i.value=now
          if(f.about)node('small',f.about,label)
        }
        inputs[k].name=k;inputs[k].start=inputs[k].value
      }
    }
    pick.disabled=!!old
    if(old){pick.value=old.name;$('designTime').value=p.clips[selected].dur}
    $('designTime').disabled=!!old
    $('designSave').textContent=old?'Update this design':'Add at the playhead'
    pick.onchange=draw;draw()
    $('designClose').onclick=()=>dialog.close()
    $('designForm').onsubmit=async e=>{
      e.preventDefault();note.textContent=''
      const t=all.find(x=>x.name===pick.value),values={}
      for(const [k,i] of Object.entries(inputs))
        if(i.value!==i.start||(!old&&i.value!==(t.fields[k].default??'')))values[k]=t.fields[k].type==='number'?Number(i.value):i.value
      let data;try{data=t===CHART&&chartData(inputs.numbers.value)}catch(x){note.textContent=x.message;return}
      const get=k=>inputs[k].value.trim(),script=old?[{command:'TEMPLATE',args:['fill',selected,JSON.stringify(values)]}]:
        t===CHART?[{command:'CHART',args:['add',get('kind'),data,'ON','T1','AT','f:'+seek.value,'DUR',$('designTime').value,'AS',unused('graph',p.clips),'COLOR',get('colour'),...[['TITLE','title'],['UNIT','unit'],['HIGHLIGHT','stands_out']].flatMap(([w,k])=>get(k)?[w,k==='unit'&&/^\w/.test(get(k))?' '+get(k):get(k)]:[])]}]:
        t===FORMULA?[{command:'FORMULA',args:['add',get('formula'),'ON','T1','AT','f:'+seek.value,'DUR',$('designTime').value,'AS',unused('formula',p.clips),'COLOR',get('colour'),'WRITE',get('writes_itself_in')||'0']}]:
        [{command:'TEMPLATE',args:['add',t.name,'ON','T1','AT','f:'+seek.value,'DUR',$('designTime').value,'AS',unused(t.name,p.clips),'WITH',JSON.stringify(values)]}]
      const r=await run(script,rev)
      if(r)dialog.close();else note.textContent=$('status').textContent
    }
    dialog.showModal()
  }catch(e){tell(e)}
}
