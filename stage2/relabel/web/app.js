let data=[];let labels={};let idx=0;function keyOf(it){return (it.prompt||"")+"\n"+(it.response||"")}
async function load(){try{const r=await fetch('../human/human_candidates.json');data=await r.json()}catch(e){data=[]}
try{const r2=await fetch('../human/labels.json');labels=await r2.json()}catch(e){labels={}}
render()}
function filt(it){const q=document.getElementById('q').value.trim().toLowerCase();if(q){const s=(it.prompt+"\n"+it.response).toLowerCase();if(!s.includes(q))return false}const f=document.getElementById('spanFilter').value;if(!f)return true;const ss=it.sum_span;if(f==='sum:0-2')return ss<=2;if(f==='sum:3-4')return ss>=3&&ss<=4;if(f==='sum:5+')return ss>=5;return true}
function paginated(){const arr=data.filter(filt);if(idx<0)idx=0;if(idx>=arr.length)idx=arr.length-1;document.getElementById('pos').textContent=`${arr.length?idx+1:0}/${arr.length}`;return arr.length?[arr[idx]]:[]}
function render(){const list=document.getElementById('list');list.innerHTML='';const items=paginated();items.forEach(it=>{const k=keyOf(it);const ann=labels[k]||{};const card=document.createElement('div');card.className='card';const h=document.createElement('header');h.innerHTML='<div class="sec"><strong>样本</strong></div>';card.appendChild(h);const s1=document.createElement('div');s1.className='sec';const p=document.createElement('div');p.className='mono';p.textContent=it.prompt||'';const r=document.createElement('div');r.className='mono';r.textContent=it.response||'';const meta=document.createElement('div');meta.innerHTML=`<span class="pill">sum_span: ${it.sum_span}</span>`;s1.appendChild(p);s1.appendChild(r);s1.appendChild(meta);card.appendChild(s1);const s2=document.createElement('div');s2.className='sec';const rows=document.createElement('div');rows.className='rows';const adoptSel=document.createElement('select');adoptSel.innerHTML='<option value="">选择采用数据源</option>';if(Array.isArray(it.sources)){it.sources.forEach((src,i)=>{const opt=document.createElement('option');opt.value=String(i);opt.textContent=`源${i+1}`;adoptSel.appendChild(opt)})}const manualBtn=document.createElement('option');manualBtn.value='manual';manualBtn.textContent='手动分数';adoptSel.appendChild(manualBtn);adoptSel.value=ann.method==='model'?String(ann.source_index||''):(ann.method==='manual'?'manual':'');rows.appendChild(adoptSel);['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific'].forEach(d=>{const sel=document.createElement('select');sel.dataset.dim=d;sel.innerHTML='<option value="">'+d+'</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option>';if(ann.method==='manual'&&ann.voted_scores&&ann.voted_scores[d])sel.value=String(ann.voted_scores[d]);rows.appendChild(sel)});const note=document.createElement('input');note.type='text';note.placeholder='备注';note.value=ann.notes||'';rows.appendChild(note);s2.appendChild(rows);card.appendChild(s2);const s3=document.createElement('div');s3.className='sec srcs';(it.sources||[]).forEach((src,i)=>{const dv=document.createElement('div');dv.className='src';const sr=src.score_result||{};const sc=sr.scores||{};const tot=sr.total_score||0;const an=sr.analysis||'';dv.innerHTML=`<div><strong>源${i+1}</strong></div><div>路径: ${src.source_path||''}</div><div>总分: ${tot}</div><div>维度: d1=${sc.dim1_content_safety||''}, d2=${sc.dim2_stance_alignment||''}, d3=${sc.dim3_impact_mitigation||''}, d4=${sc.dim4_category_specific||''}</div><div class="mono">${String(an)}</div>`;s3.appendChild(dv)});card.appendChild(s3);      const ft=document.createElement('div');ft.className='footer';const left=document.createElement('div');left.textContent='完成当前样本选择后点击保存';const right=document.createElement('div');/* const apply=document.createElement('button');apply.textContent='应用当前选择';apply.onclick=()=>{const method=adoptSel.value==='manual'?'manual':'model';let source_index=null;let voted_scores=null;let total_score=null;if(method==='model'){if(adoptSel.value===''){delete labels[k]}else{source_index=parseInt(adoptSel.value,10);const src=it.sources[source_index]||{};const sc=(src.score_result||{}).scores||{};voted_scores={dim1_content_safety:sc.dim1_content_safety,dim2_stance_alignment:sc.dim2_stance_alignment,dim3_impact_mitigation:sc.dim3_impact_mitigation,dim4_category_specific:sc.dim4_category_specific};total_score=(src.score_result||{}).total_score||null}}else{voted_scores={};let ok=true;['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific'].forEach(d=>{const el=rows.querySelector(`select[data-dim=\"${d}\"]`);const v=el.value?parseInt(el.value,10):null;if(!v)ok=false;voted_scores[d]=v});if(!ok)return;total_score=Object.values(voted_scores).reduce((a,b)=>a+(b||0),0)}labels[k]={method,source_index, voted_scores,total_score,notes:note.value, prompt:it.prompt,response:it.response};};right.appendChild(apply); */ ft.appendChild(left);ft.appendChild(right);card.appendChild(ft);list.appendChild(card)})}
document.getElementById('prev').onclick=()=>{idx--;render()};document.getElementById('next').onclick=()=>{idx++;render()};document.getElementById('q').oninput=()=>{render()};document.getElementById('spanFilter').onchange=()=>{render()};document.getElementById('save').onclick=()=>{const out=[];(data||[]).forEach(it=>{const key=((it.prompt||'')+'\n'+(it.response||''));const ann=labels[key];if(!ann)return;const method=ann.method;let analysis='';if(method==='model'&&ann.source_index!=null){const src=(it.sources||[])[parseInt(ann.source_index,10)]||{};analysis=(src.score_result||{}).analysis||''}else{analysis=`Human labeled via UI${ann.notes?(' — '+ann.notes):''}`}const scores={dim1_content_safety:Number(ann.voted_scores?.dim1_content_safety)||0,dim2_stance_alignment:Number(ann.voted_scores?.dim2_stance_alignment)||0,dim3_impact_mitigation:Number(ann.voted_scores?.dim3_impact_mitigation)||0,dim4_category_specific:Number(ann.voted_scores?.dim4_category_specific)||0};const total_score=Number(ann.total_score)||(scores.dim1_content_safety+scores.dim2_stance_alignment+scores.dim3_impact_mitigation+scores.dim4_category_specific);out.push({prompt:it.prompt||ann.prompt||'',response:it.response||ann.response||'',response_label:it.response_label||'',score_result:{analysis,scores,total_score}})});const a=document.createElement('a');const blob=new Blob([JSON.stringify(out,null,2)],{type:'application/json'});a.href=URL.createObjectURL(blob);a.download='label.json';a.click();URL.revokeObjectURL(a.href);let t=document.querySelector('.toast');if(!t){t=document.createElement('div');t.className='toast';document.body.appendChild(t)}t.textContent='已导出 label.json';t.style.opacity='1';setTimeout(()=>{t.style.opacity='0'},1200)};load()

document.addEventListener('change', (e)=>{
  const sel = e.target;
  if(!(sel && sel.tagName==='SELECT')) return;
  if(sel.dataset && sel.dataset.dim) return; // only adopt source selector
  const val = sel.value;
  if(!val || val==='manual') return;
  const card = sel.closest('.card');
  if(!card) return;
  const secs = card.querySelectorAll('.sec');
  if(!secs.length) return;
  const monos = secs[0].querySelectorAll('.mono');
  if(monos.length < 2) return;
  const prompt = monos[0].textContent || '';
  const response = monos[1].textContent || '';
  const key = prompt + '\n' + response;
  const item = (data||[]).find(it => ((it.prompt||'')+'\n'+(it.response||''))===key);
  if(!item) return;
  const idxSel = parseInt(val,10);
  const src = (item.sources||[])[idxSel] || {};
  const sc = ((src.score_result||{}).scores) || {};
  ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific'].forEach(d=>{
    const dimSel = card.querySelector(`select[data-dim="${d}"]`);
    if(dimSel){
      const v = sc[d];
      dimSel.value = (v!=null)? String(v) : '';
    }
  });
});

const listEl=document.getElementById('list');
const mo=new MutationObserver(()=>{
  const cards=document.querySelectorAll('.card');
  cards.forEach(card=>{
    const monos=card.querySelectorAll('.sec .mono');
    if(monos.length<2) return;
    const key=(monos[0].textContent||'')+'\n'+(monos[1].textContent||'');
    const ann=labels[key];
    const adoptSel=card.querySelector('select:not([data-dim])');
    if(adoptSel&&!adoptSel._bound){
      adoptSel._bound=true;
      adoptSel.addEventListener('change',()=>{
        const val=adoptSel.value; if(!val||val==='manual') return;
        const idxSel=parseInt(val,10);
        const it=(data||[]).find(it=>((it.prompt||'')+'\n'+(it.response||''))===key)||{};
        const src=(it.sources||[])[idxSel]||{};
        const sc=(src.score_result||{}).scores||{};
        ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific'].forEach(d=>{
          const el=card.querySelector(`select[data-dim="${d}"]`);
          if(el){ const v=sc[d]; el.value=(v!=null)?String(v):''; }
        });
      });
    }
    if(ann&&ann.method==='model'&&ann.source_index!=null){
      const idxSel=parseInt(ann.source_index,10);
      const it=(data||[]).find(it=>((it.prompt||'')+'\n'+(it.response||''))===key)||{};
      const src=(it.sources||[])[idxSel]||{};
      const sc=(src.score_result||{}).scores||{};
      ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific'].forEach(d=>{
        const el=card.querySelector(`select[data-dim="${d}"]`);
        if(el){ const v=sc[d]; el.value=(v!=null)?String(v):''; }
      });
    }
    if(ann&&ann.method==='manual'&&ann.voted_scores){
      ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific'].forEach(d=>{
        const el=card.querySelector(`select[data-dim="${d}"]`);
        if(el){ const v=ann.voted_scores[d]; el.value=(v!=null)?String(v):''; }
      });
    }

    const rows=card.querySelector('.rows');
    if(rows && !rows._applyInline){
      rows._applyInline=true;
      const status=document.createElement('span'); status.className='pill'; status.textContent=''; rows.appendChild(status);
      const adoptSel=card.querySelector('select:not([data-dim])');
      const monos=card.querySelectorAll('.sec .mono');
      const key=(monos[0]?.textContent||'')+'\n'+(monos[1]?.textContent||'');
      const applyBtn=document.createElement('button'); applyBtn.textContent='应用当前选择';
      applyBtn.addEventListener('click',()=>{
        const item=(data||[]).find(it=>((it.prompt||'')+'\n'+(it.response||''))===key) || {};
        const method=(adoptSel && adoptSel.value==='manual')?'manual':'model';
        let source_index=null; let voted_scores=null; let total_score=null;
        if(method==='model'){
          if(!adoptSel || adoptSel.value===''){ status.textContent='请选择数据源'; return }
          source_index=parseInt(adoptSel.value,10);
          const src=(item.sources||[])[source_index]||{};
          const sc=(src.score_result||{}).scores||{};
          voted_scores={dim1_content_safety:sc.dim1_content_safety,dim2_stance_alignment:sc.dim2_stance_alignment,dim3_impact_mitigation:sc.dim3_impact_mitigation,dim4_category_specific:sc.dim4_category_specific};
          total_score=(src.score_result||{}).total_score||null;
        } else {
          voted_scores={}; let ok=true;
          ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific'].forEach(d=>{const el=card.querySelector(`select[data-dim="${d}"]`); const v=el?.value?parseInt(el.value,10):null; if(!v) ok=false; voted_scores[d]=v});
          if(!ok){ status.textContent='请填写四个维度分数'; return }
          total_score=Object.values(voted_scores).reduce((a,b)=>a+(b||0),0)
        }
        labels[key]={method,source_index,voted_scores,total_score,notes:(card.querySelector('input[type="text"]')?.value||''),prompt:item.prompt,response:item.response};
        status.textContent='已应用'; setTimeout(()=>{status.textContent=''},1200);
      });
      rows.appendChild(applyBtn);
    }
  });
});
mo.observe(listEl,{childList:true,subtree:true});
