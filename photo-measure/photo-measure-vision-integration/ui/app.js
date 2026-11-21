'use strict';
const $ = id => document.getElementById(id);
const state = { mode:'compare', data:null, kind:'image', image:null, width:0, height:0,
  report:null, bank:null, points:[], picking:false, synthetic:false, busy:false,
  framePreviews:[], framePosition:0, excluded:[] };
const modeCopy = {
  measure: ['Measure items', 'Measure each visible silhouette. A known rectangle on the same plane enables physical dimensions.'],
  compare: ['Compare items', 'Compare finds differences within a group. It needs at least three consistent items and a clear majority.'],
  inspect: ['Inspect items', 'Inspect compares each item against independently approved examples. Findings still require operator review.']
};
function message(text='', error=false) { $('message').textContent=text; $('message').className=error?'error':''; }
function updateAction() {
  $('analyze').disabled=state.busy||!state.data||(state.mode==='inspect'&&!state.bank);
  $('analyze').replaceChildren(document.createTextNode(state.busy?'Processing locally…':modeCopy[state.mode][0]));
  const arrow=document.createElement('span');arrow.textContent='→';$('analyze').append(arrow);
}
async function busy(task) {
  if(state.busy)return;
  state.busy=true; document.body.classList.add('busy'); updateAction();
  const controls=[...document.querySelectorAll('button,input,summary')];
  const prior=controls.map(el=>[el,el.disabled]);
  for(const [el] of prior) if('disabled' in el) el.disabled=true;
  try { await task(); } catch(e) { message(e.message||String(e),true); }
  finally { for(const [el,value] of prior) if('disabled' in el) el.disabled=value;
    state.busy=false;document.body.classList.remove('busy');updateAction();
    $('save-report').disabled=!state.report; $('save-image').disabled=!state.image;
    $('save-bank').disabled=!state.bank; $('clear-bank').disabled=!state.bank;
  }
}
async function api(path,body) {
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const value=await response.json(); if(!response.ok)throw new Error(value.error||'Analysis failed');return value;
}
function readFile(file) { return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=()=>reject(new Error('Could not read that file'));reader.readAsDataURL(file);}); }
function loadImage(url) { return new Promise((resolve,reject)=>{const image=new Image();image.onload=()=>resolve(image);image.onerror=()=>reject(new Error('Could not display image'));image.src=url;}); }
function invalidate(note='Settings changed. Run analysis again.') {
  const had=!!state.report;state.report=null;state.framePreviews=[];state.framePosition=0;
  $('frame-controls').hidden=true;$('save-report').disabled=true;$('enroll-panel').hidden=true;
  $('warnings-panel').hidden=true;$('summary').replaceChildren();
  $('result-title').textContent=had?'Ready to analyze again':'Ready when you are';
  const p=document.createElement('p');p.className='muted';p.textContent=had?note:'The app will label each item and explain why it was flagged.';$('results').replaceChildren(p);draw();
}
function setMode(mode) {
  state.mode=mode;document.querySelectorAll('[data-mode]').forEach(el=>{const active=el.dataset.mode===mode;el.classList.toggle('active',active);el.setAttribute('aria-pressed',String(active));});
  $('mode-help').textContent=modeCopy[mode][1];invalidate();updateAction();
}
async function setInput(data,kind,filename,{synthetic=false,config=null}={}) {
  state.data=null;state.image=null;state.points=[];state.picking=false;state.excluded=[];
  state.synthetic=synthetic;state.kind=kind;state.report=null;
  $('comparable').checked=synthetic;$('coplanar').checked=false;$('approve').checked=false;
  $('filename').textContent=filename;$('calibration-panel').hidden=kind==='video';
  $('calibration-state').textContent='No scale set. Measurements will use pixels.';
  invalidate();message('Preparing the working image…');
  const preview=await api('/api/preview',{data_base64:data,kind});
  state.data=data;state.width=preview.width;state.height=preview.height;
  state.image=await loadImage('data:image/png;base64,'+preview.png_base64);
  if(config&&config.calibration&&kind==='image') {
    state.points=config.calibration.corners_px.map(p=>[...p]);
    $('ref-width').value=config.calibration.width_m*1000;$('ref-height').value=config.calibration.height_m*1000;
    $('coplanar').checked=true;
    if(config.options?.background_threshold){$('threshold').value=config.options.background_threshold;$('threshold-value').textContent=$('threshold').value;}
    $('calibration-state').textContent='Synthetic full-plane reference loaded. Physical scale: 1 mm per pixel.';
  }
  $('empty-state').hidden=true;$('canvas-label').textContent=synthetic?'SYNTHETIC DEMONSTRATION':'SCENE PREVIEW';
  $('scene-note').textContent=kind==='video'?'Video preview · each sampled frame will be analyzed separately.':'Coordinates use the normalized working image shown here.';
  $('scale-label').textContent=state.points.length===4?'Reference scale set':'Pixel scale';
  $('save-image').disabled=false;draw();message(synthetic?'Synthetic example loaded. Run analysis to see the results.':'Ready. Check the context, then run analysis.');updateAction();
}
function currentObjects() {
  if(!state.report)return[];
  if(state.report.frames)return state.report.frames[state.framePosition].objects;
  return state.report.objects;
}
function draw() {
  const canvas=$('canvas'),ctx=canvas.getContext('2d');
  if(!state.image){ctx.clearRect(0,0,canvas.width,canvas.height);return;}
  canvas.width=state.width;canvas.height=state.height;ctx.drawImage(state.image,0,0,canvas.width,canvas.height);
  const line=Math.max(2,canvas.width/440),font=Math.max(12,canvas.width/60);
  ctx.lineWidth=line;ctx.font=`600 ${font}px system-ui`;
  for(const obj of currentObjects()) {
    const [x,y,w,h]=obj.bbox_px;const flagged=['different','suspected-difference','outside-spec-estimate'].includes(obj.assessment.status);
    const color=flagged?'#c55f10':'#2854b0';ctx.strokeStyle=color;ctx.strokeRect(x,y,w,h);
    const text=(obj.track_id||obj.instance_id)+(flagged?' · review':'');const tw=ctx.measureText(text).width+12;
    const top=y>font+10?y-font-10:y+3;ctx.fillStyle=color;ctx.fillRect(x,top,tw,font+7);ctx.fillStyle='#fff';ctx.fillText(text,x+6,top+font+1);
  }
  if(state.points.length) {
    ctx.strokeStyle='#617b2e';ctx.fillStyle='#314b18';ctx.lineWidth=line;
    ctx.beginPath();state.points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));if(state.points.length===4)ctx.closePath();ctx.stroke();
    state.points.forEach(([x,y],i)=>{ctx.beginPath();ctx.arc(x,y,font*.65,0,Math.PI*2);ctx.fill();ctx.fillStyle='#fff';ctx.fillText(String(i+1),x-font*.27,y+font*.32);ctx.fillStyle='#314b18';});
  }
  canvas.classList.toggle('picking',state.picking);
}
function formatSize(obj) {
  const m=obj.metrics;
  if(m.width_m!=null&&m.height_m!=null)return `${(m.width_m*1000).toFixed(1)} × ${(m.height_m*1000).toFixed(1)} mm`;
  return `${m.width_px.toFixed(1)} × ${m.height_px.toFixed(1)} px`;
}
function pretty(text) { return text.replaceAll('-',' ').replaceAll('_',' '); }
function render() {
  const report=state.report;if(!report)return;
  const isVideo=!!report.frames;const objects=currentObjects();const summary=report.summary;
  $('result-title').textContent=isVideo?'Review the sampled sequence':'Review every item';
  $('summary').replaceChildren();
  const total=isVideo?summary.provisional_track_count:summary.object_count;
  const concerns=Object.entries(summary.status_counts).filter(([s])=>['different','suspected-difference','outside-spec-estimate'].includes(s)).reduce((n,[,v])=>n+v,0);
  [[total,isVideo?'provisional tracks':'visible items'],[concerns,'review candidates'],[isVideo?summary.frame_count:'Local',isVideo?'sampled frames':'processing']].forEach(([value,label])=>{
    const box=document.createElement('div');box.className='stat';const number=document.createElement('strong');number.textContent=value;const caption=document.createElement('span');caption.textContent=label;box.append(number,caption);$('summary').append(box);
  });
  $('results').replaceChildren();
  for(const obj of objects) {
    const status=obj.assessment.status;const flagged=['different','suspected-difference','outside-spec-estimate'].includes(status);
    const card=document.createElement('article');card.className='item-card'+(flagged?' flagged':'');
    const top=document.createElement('div');top.className='item-top';
    const title=document.createElement('h3');title.textContent=obj.track_id||obj.instance_id;
    const badge=document.createElement('span');badge.className='status';badge.textContent=pretty(status);top.append(title,badge);card.append(top);
    const measure=document.createElement('div');measure.className='measure-value';measure.textContent=formatSize(obj);card.append(measure);
    const area=document.createElement('p');area.textContent=obj.metrics.area_m2!=null?`Silhouette area ${(obj.metrics.area_m2*1e6).toFixed(0)} mm²`:`Silhouette area ${Math.round(obj.metrics.area_px2)} px²`;card.append(area);
    const reasons=document.createElement('p');reasons.textContent=(obj.assessment.reasons||obj.quality.reasons||[]).map(x=>typeof x==='string'?x:JSON.stringify(x)).join(' ')||'Estimate requires review.';card.append(reasons);
    if(!isVideo) {
      const label=document.createElement('label');label.className='check';const input=document.createElement('input');input.type='checkbox';input.dataset.referenceId=obj.instance_id;input.disabled=!obj.quality.usable;const span=document.createElement('span');span.textContent='Select as a reviewed reference';label.append(input,span);card.append(label);
      const omit=document.createElement('button');omit.className='text-button';omit.textContent='Exclude this item and rerun';omit.addEventListener('click',()=>{state.excluded.push(obj.instance_id);invalidate('Item excluded. Run analysis again with the remaining objects.');message('Excluded '+obj.instance_id+'. Run analysis again.');});card.append(omit);
    }
    $('results').append(card);
  }
  if(!objects.length){const p=document.createElement('p');p.className='muted';p.textContent='No usable objects found. Adjust separation or choose a clearer scene.';$('results').append(p);}
  $('warnings').replaceChildren();[...report.assumptions,...report.warnings].forEach(text=>{const li=document.createElement('li');li.textContent=text;$('warnings').append(li);});
  $('warnings-panel').hidden=false;$('enroll-panel').hidden=isVideo||objects.length<3;
  $('save-report').disabled=false;$('save-image').disabled=false;
  $('scene-note').textContent=isVideo?'Tracks are provisional. Repeated frames do not increase confidence.':'Outlines identify measured silhouettes. Review the result for each item.';
  draw();
}
function calibration() {
  if(state.points.length===0)return null;
  if(state.points.length!==4)throw new Error('Choose all four reference corners or clear the scale.');
  const width=Number($('ref-width').value)/1000,height=Number($('ref-height').value)/1000;
  if(!(width>0&&height>0))throw new Error('Reference width and height must be positive.');
  if(!$('coplanar').checked)throw new Error('Confirm the reference and measured surfaces lie in the same plane.');
  return {corners_px:state.points,width_m:width,height_m:height,image_width:state.width,image_height:state.height,coplanar_asserted:true};
}
function download(name,text,type) {
  const url=URL.createObjectURL(new Blob([text],{type}));const anchor=document.createElement('a');anchor.href=url;anchor.download=name;anchor.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function updateBank() {
  $('bank-tag').textContent=state.bank?'LOADED':'NOT LOADED';
  $('bank-info').textContent=state.bank?`Approved bank loaded for ${state.bank.family||'the selected family'}. Inspect compares each item with these reviewed examples.`:'Inspect compares every item with operator-approved examples and optional dimensional limits.';
  $('save-bank').disabled=!state.bank;$('clear-bank').disabled=!state.bank;updateAction();
}
document.querySelectorAll('[data-mode]').forEach(button=>button.addEventListener('click',()=>setMode(button.dataset.mode)));
$('file').addEventListener('change',()=>busy(async()=>{const file=$('file').files[0];if(!file)return;await setInput(await readFile(file),file.type.startsWith('video/')?'video':'image',file.name);}));
async function sample(path,kind,good=false) {
  const response=await fetch(path);if(!response.ok)throw new Error('Sample unavailable');const blob=await response.blob();
  const config=kind==='image'?await(await fetch('/demo/config.json')).json():null;
  await setInput(await readFile(blob),kind,kind==='video'?'Synthetic short video':good?'Synthetic known-good scene':'Synthetic comparison scene',{synthetic:true,config});
}
$('demo').addEventListener('click',()=>busy(()=>sample('/demo/scene.png','image')));
$('video-demo').addEventListener('click',()=>busy(()=>sample('/demo/scene.mp4','video')));
$('good-demo').addEventListener('click',()=>busy(()=>sample('/demo/good.png','image',true)));
$('analyze').addEventListener('click',()=>busy(async()=>{
  message('Analyzing the scene on this computer…');
  const value=await api('/api/analyze',{data_base64:state.data,kind:state.kind,mode:state.mode,calibration:state.kind==='image'?calibration():null,
    comparable_pose:$('comparable').checked,synthetic:state.synthetic,bank:state.bank,
    options:{family:$('family').value.trim()||'default',background_threshold:Number($('threshold').value),exclude_ids:state.excluded}});
  state.report=value.report;state.framePreviews=value.frame_previews||[];state.framePosition=0;
  if(state.report.frames){$('frame-controls').hidden=false;$('frame').max=state.report.frames.length-1;$('frame').value=0;await setFrame(0);}
  render();message('Analysis complete. Review each candidate before deciding whether an item is defective.');
}));
async function setFrame(position) {
  if(!state.report||!state.report.frames)return;
  state.framePosition=position;const frame=state.report.frames[position];const preview=state.framePreviews.find(p=>p.frame_index===frame.frame_index);
  if(preview)state.image=await loadImage('data:image/jpeg;base64,'+preview.jpeg_base64);
  state.width=frame.width;state.height=frame.height;$('frame-label').textContent=`${frame.timestamp_s.toFixed(2)} s`;render();
}
$('frame').addEventListener('input',()=>{const position=Number($('frame').value);busy(()=>setFrame(position));});
$('pick').addEventListener('click',()=>{if(!state.image)return message('Add a still image first.',true);state.points=[];state.picking=true;invalidate();$('calibration-state').textContent='Tap corner 1: top left.';draw();});
$('clear-scale').addEventListener('click',()=>{state.points=[];state.picking=false;$('coplanar').checked=false;$('scale-label').textContent='Pixel scale';$('calibration-state').textContent='No scale set. Measurements will use pixels.';invalidate();});
$('canvas').addEventListener('click',event=>{
  if(!state.picking||state.busy)return;const rect=$('canvas').getBoundingClientRect();
  // CSS object-fit contains the image; account for any letterboxing in the canvas element.
  const scale=Math.min(rect.width/state.width,rect.height/state.height);
  const dx=(rect.width-state.width*scale)/2,dy=(rect.height-state.height*scale)/2;
  const x=(event.clientX-rect.left-dx)/scale,y=(event.clientY-rect.top-dy)/scale;
  if(x<0||y<0||x>state.width||y>state.height)return;
  state.points.push([Math.round(x*1000)/1000,Math.round(y*1000)/1000]);
  const names=['top left','top right','bottom right','bottom left'];
  if(state.points.length===4){state.picking=false;$('calibration-state').textContent='Four corners selected. Enter the known width and height, then confirm the plane.';$('scale-label').textContent='Reference scale set';}
  else $('calibration-state').textContent=`Tap corner ${state.points.length+1}: ${names[state.points.length]}.`;draw();
});
['comparable','coplanar','family','ref-width','ref-height'].forEach(id=>$(id).addEventListener('change',()=>invalidate()));
$('threshold').addEventListener('input',()=>{$('threshold-value').textContent=$('threshold').value;state.excluded=[];invalidate('Separation changed. Review all detected items again.');});
$('save-report').addEventListener('click',()=>download('photo-measure-report.json',JSON.stringify(state.report,null,2),'application/json'));
$('save-image').addEventListener('click',()=>{$('canvas').toBlob(blob=>{const url=URL.createObjectURL(blob);const anchor=document.createElement('a');anchor.href=url;anchor.download='photo-measure-annotated.png';anchor.click();setTimeout(()=>URL.revokeObjectURL(url),1000);},'image/png');});
$('bank-file').addEventListener('change',()=>busy(async()=>{const file=$('bank-file').files[0];if(!file)return;if(file.size>5*1024*1024)throw new Error('Reference bank must be under 5 MiB');const bank=JSON.parse(await file.text());if(bank.schema_version!=='photo-measure-reference-bank/1')throw new Error('Unsupported reference bank schema');state.bank=bank;invalidate();updateBank();message('Reference bank loaded. Its content hash and recipe will be checked when you inspect.');}));
$('save-bank').addEventListener('click',()=>download('photo-measure-reference-bank.json',JSON.stringify(state.bank,null,2),'application/json'));
$('clear-bank').addEventListener('click',()=>{state.bank=null;invalidate();updateBank();});
$('enroll').addEventListener('click',()=>busy(async()=>{
  if(!$('approve').checked)throw new Error('Independently review the selected items and confirm your approval.');
  const ids=[...document.querySelectorAll('[data-reference-id]:checked')].map(input=>input.dataset.referenceId);
  if(ids.length<3)throw new Error('Select at least three independently reviewed items.');
  const reviewer=$('reviewer').value.trim();if(!reviewer)throw new Error('Enter the approving operator name or ID.');
  const result=await api('/api/enroll',{report:state.report,approved_ids:ids,approved_by:reviewer,
    family:$('family').value.trim()||'default',comparable_pose:$('comparable').checked});
  state.bank=result.bank;updateBank();message('Approved reference bank created. Download it to retain it, then use Inspect mode with another scene.');
}));
updateAction();
