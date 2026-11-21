/* Photo Measure: client-only, dependency-free, planar measurement prototype. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const G = window.PhotoGeometry;
  const units = {mm: .001, cm: .01, m: 1, in: .0254, ft: .3048};
  const state = {width: 1000, height: 680, corners: [], calibration: null, mode: 'measure', start: null, measurements: [], zoom: 1, pan: false, drag: null, demo: true, title: 'Practice image · illustration', loaded: false, loadId: 0, refUnit: 'cm', calibrationError: '', measureKind:'length', areaPoints:[], areas:[]};
  const svg = $('overlay'), photo = $('photo'), viewport = $('viewport'), stage = $('imageStage');
  const NS = 'http://www.w3.org/2000/svg';
  const fmt = n => new Intl.NumberFormat(undefined, {maximumSignificantDigits: 3}).format(n);
  const distanceText = m => `≈ ${fmt(m / units[$('outputUnit').value])} ${$('outputUnit').value}`;
  const shape = (tag, attrs = {}, text) => { const el = document.createElementNS(NS, tag); for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, String(v)); if (text !== undefined) el.textContent = text; svg.appendChild(el); return el; };
  function notice(message) { $('notice').textContent = message; $('notice').hidden = !message; }
  function dimensions() { return {width: Number($('refWidth').value) * units[$('refUnit').value], height: Number($('refHeight').value) * units[$('refUnit').value]}; }
  function areaValue(points){if(!state.calibration)throw Error('Set a valid reference first.');const mapped=points.map(p=>G.mapPoint(state.calibration,p));return window.MeasurementCore.roomFromPoints(mapped.map(p=>({x:p.x,y:0,z:p.y}))).floorAreaM2;}
  const areaText=value=>`≈ ${fmt(value/units[$('outputUnit').value]**2)} ${$('outputUnit').value}²`;
  function postResults(){if(window.parent===window)return;let results=[];try{if(state.calibration){results=state.measurements.map(m=>({...m,...G.measure(state.calibration,m.a,m.b)})).map(m=>({a:m.a,b:m.b,lengthM:m.length,extrapolated:m.extrapolated}));for(const points of state.areas)results.push({points,areaM2:areaValue(points),extrapolated:points.some(p=>G.measure(state.calibration,points[0],p).extrapolated)});}}catch{results=[];}const d=dimensions();window.parent.postMessage({type:'photo-measure.planar-results',payload:{results,synthetic:state.demo,width:state.width,height:state.height,referenceCorners:state.corners.map(p=>({...p})),referenceWidthM:d.width,referenceHeightM:d.height}},location.protocol==='file:'?'*':location.origin);}
  function recalibrate() {
    state.calibration = null; state.calibrationError = '';
    if (state.corners.length !== 4) return;
    try { const d = dimensions(); state.calibration = G.calibrateRectangle(state.corners, d.width, d.height); }
    catch (error) { state.calibrationError = error.message; }
  }
  function layout() {
    if (!state.loaded) return;
    const available = viewport.clientWidth;
    const fit = Math.min(available / state.width, 540 / state.height);
    stage.style.width = `${state.width * fit * state.zoom}px`;
    stage.style.height = `${state.height * fit * state.zoom}px`;
    viewport.style.height = `${Math.min(state.height * fit, 540)}px`;
    renderOverlay();
  }
  function tagAt(x, y, text, color = '#102c35') {
    const s = state.width / Math.max(stage.getBoundingClientRect().width, 1);
    const width = Math.max(30, text.length * 7.1 + 17) * s, height = 26 * s;
    const xx = Math.max(width / 2 + 2 * s, Math.min(state.width - width / 2 - 2 * s, x));
    const yy = Math.max(height + 3 * s, Math.min(state.height - 3 * s, y));
    shape('rect', {x:xx-width/2,y:yy-height,width,height,rx:5*s,fill:color});
    shape('text',{x:xx,y:yy-8*s,'text-anchor':'middle',fill:'#fff','font-size':12*s,'font-family':'system-ui,sans-serif','font-weight':600,'pointer-events':'none'},text);
  }
  function handle(point, role, index, color, label) {
    const s = state.width / Math.max(stage.getBoundingClientRect().width, 1);
    shape('circle',{cx:point.x,cy:point.y,r:7*s,fill:'#fff',stroke:color,'stroke-width':2.5*s});
    if (label) tagAt(point.x, point.y-13*s, label, color);
    shape('circle',{cx:point.x,cy:point.y,r:17*s,fill:'transparent','data-role':role,'data-index':index,style:'cursor:move'});
  }
  function renderOverlay() {
    if (!state.loaded) return;
    svg.replaceChildren(); svg.setAttribute('viewBox',`0 0 ${state.width} ${state.height}`);
    const s = state.width / Math.max(stage.getBoundingClientRect().width,1);
    if (state.corners.length > 1) shape(state.corners.length===4?'polygon':'polyline',{points:state.corners.map(p=>`${p.x},${p.y}`).join(' '),fill:state.corners.length===4?'#00bc9030':'none',stroke:'#007662','stroke-width':2.5*s,'stroke-dasharray':`${7*s} ${4*s}`,'pointer-events':'none'});
    for (const [i,p] of state.corners.entries()) handle(p,'corner',i,'#007662',String(i+1));
    for (const [i,m] of state.measurements.entries()) {
      shape('line',{x1:m.a.x,y1:m.a.y,x2:m.b.x,y2:m.b.y,stroke:'#e17b18','stroke-width':3*s,'pointer-events':'none'});
      let text='Set reference';
      try { if(state.calibration) text=distanceText(G.measure(state.calibration,m.a,m.b).length); } catch { text='Adjust points'; }
      tagAt((m.a.x+m.b.x)/2,(m.a.y+m.b.y)/2-12*s,text);
      handle(m.a,'a',i,'#b75c0d'); handle(m.b,'b',i,'#b75c0d');
    }
    for(const points of [...state.areas,state.areaPoints]){if(!points.length)continue;const complete=points!==state.areaPoints;shape(complete?'polygon':'polyline',{points:points.map(p=>`${p.x},${p.y}`).join(' '),fill:complete?'#178bb82c':'none',stroke:'#176586','stroke-width':2.5*s,'pointer-events':'none'});points.forEach(p=>shape('circle',{cx:p.x,cy:p.y,r:4*s,fill:'#fff',stroke:'#176586','stroke-width':2*s,'pointer-events':'none'}));if(complete){let label='Adjust outline';try{label=areaText(areaValue(points));}catch{}tagAt(points.reduce((a,p)=>a+p.x,0)/points.length,points.reduce((a,p)=>a+p.y,0)/points.length,label);}}
    if (state.start) handle(state.start,'start',0,'#b75c0d','Start');
    svg.classList.toggle('pan-mode',state.pan);
  }
  function renderResults() {
    const list=$('measurements'); list.replaceChildren();
    if (!state.measurements.length&&!state.areas.length) { const p=document.createElement('p');p.className='empty-result';p.textContent=state.calibration?'Tap two points on the photo to measure a length or gap.':'Set the reference rectangle, then choose two points to measure.';list.appendChild(p); }
    state.measurements.forEach((m,i)=>{
      const row=document.createElement('div');row.className='measurement';
      const info=document.createElement('div');const name=document.createElement('p');name.className='name';name.textContent=`Measurement ${i+1}${state.demo?' · practice':''}`;info.appendChild(name);
      const value=document.createElement('div');value.className='value';let infoText='';
      try {if (!state.calibration) throw Error('Set a valid reference.');const result=G.measure(state.calibration,m.a,m.b);value.textContent=`≈ ${fmt(result.length/units[$('outputUnit').value])}`;const unit=document.createElement('small');unit.textContent=$('outputUnit').value;value.appendChild(unit);if(result.extrapolated)infoText='Outside reference · placement matters more';}
      catch (error) {value.textContent='—';infoText=error.message;}
      info.appendChild(value);if(infoText){const context=document.createElement('div');context.className='context';context.textContent=infoText;info.appendChild(context);}
      const remove=document.createElement('button');remove.className='remove-button';remove.textContent='×';remove.setAttribute('aria-label',`Remove measurement ${i+1}`);remove.addEventListener('click',()=>{state.measurements.splice(i,1);render();});row.append(info,remove);list.appendChild(row);
    });
    state.areas.forEach((points,i)=>{const row=document.createElement('div');row.className='measurement';const info=document.createElement('div'),name=document.createElement('p'),value=document.createElement('div');name.className='name';name.textContent=`Area ${i+1}${state.demo?' · practice':''}`;value.className='value';try{value.textContent=areaText(areaValue(points));}catch(error){value.textContent='—';value.title=error.message;}info.append(name,value);const remove=document.createElement('button');remove.className='remove-button';remove.textContent='×';remove.setAttribute('aria-label',`Remove area ${i+1}`);remove.addEventListener('click',()=>{state.areas.splice(i,1);render();});row.append(info,remove);list.appendChild(row);});
  }
  function render() {
    let instruction='Tap two points on the surface.', step='Measure';
    if(state.mode==='reference'){step='Reference';instruction=state.corners.length<4?`Tap corner ${state.corners.length+1} of 4. ${state.corners.length===1?'Corner 1 to 2 is the width.':'Continue around the rectangle.'}`:'Adjust the corners or dimensions to make a valid rectangle.';}
    else if(state.measureKind==='area'){step='Area';instruction=`Tap corners around the outline (${state.areaPoints.length} placed), then finish the area.`;}
    else if(state.start)instruction='Tap the other end of this length or gap.';
    if(state.pan){step='Move';instruction='Drag to move the zoomed image. Tap “Move image” again to place points.';}
    $('instruction').textContent=instruction;$('stepLabel').textContent=step;
    $('calibrationBadge').textContent=state.calibration?'Reference ready':`${state.corners.length}/4 corners`;
    $('calibrationBadge').classList.toggle('pending',!state.calibration);
    const measurementsValid=!!state.calibration&&(state.measurements.length+state.areas.length)>0&&state.measurements.every(m=>{try{G.measure(state.calibration,m.a,m.b);return true;}catch{return false;}})&&state.areas.every(p=>{try{areaValue(p);return true;}catch{return false;}});
    $('measureButton').disabled=!state.calibration;$('exportButton').disabled=!measurementsValid;
    $('exportButton').title=measurementsValid?'Save the photo with all measurements':'Set a valid reference and adjust any invalid measurements before saving';
    $('undoButton').disabled=!state.start&&!state.measurements.length&&!state.corners.length&&!state.areaPoints.length&&!state.areas.length;
    $('areaButton').disabled=!state.calibration;$('finishArea').hidden=state.measureKind!=='area';$('finishArea').disabled=state.areaPoints.length<3;
    $('panButton').setAttribute('aria-pressed',String(state.pan));
    $('photoTitle').textContent=state.title;renderOverlay();renderResults();postResults();
  }
  function addPoint(p) {
    if(!state.loaded)return;state.pan=false;notice('');
    if(state.mode==='reference'){
      if(state.corners.length===4){notice('Drag a corner to adjust it, or mark the reference again.');return;}
      state.corners.push(p);recalibrate();
      if(state.calibration){state.mode='measure';notice('Reference set. Select two points on this same surface.');}
      else if(state.calibrationError)notice(state.calibrationError+' Drag a corner to fix it, or undo the last point.');
    }else{
      if(!state.calibration){notice('Mark a valid reference rectangle first.');return;}
      try {G.mapPoint(state.calibration,p);}catch(error){notice(error.message);return;}
      if(state.measureKind==='area'){if(state.areaPoints.length>=1000){notice('Limit the outline to 1000 points.');return;}state.areaPoints.push(p);render();return;}
      if(!state.start)state.start=p;
      else if(Math.hypot(state.start.x-p.x,state.start.y-p.y)<5){notice('Choose two distinct endpoints. Zoom in if needed.');return;}
      else{try{G.measure(state.calibration,state.start,p);state.measurements.push({a:{...state.start},b:p});state.start=null;}catch(error){notice(error.message);}}
    }render();
  }
  function pointFromEvent(event){const b=svg.getBoundingClientRect();return{x:Math.max(0,Math.min(state.width,(event.clientX-b.left)/b.width*state.width)),y:Math.max(0,Math.min(state.height,(event.clientY-b.top)/b.height*state.height))};}
  svg.addEventListener('pointerdown',event=>{
    if(!state.loaded||event.button!==0)return;
    svg.setPointerCapture(event.pointerId);
    const role=event.target.getAttribute('data-role');
    state.drag={role:state.pan?'pan':role||'tap',index:Number(event.target.getAttribute('data-index')),x:event.clientX,y:event.clientY,left:viewport.scrollLeft,top:viewport.scrollTop,moved:false};
  });
  svg.addEventListener('pointermove',event=>{
    const d=state.drag;if(!d)return;
    if(Math.hypot(event.clientX-d.x,event.clientY-d.y)>4)d.moved=true;
    if(d.role==='pan'){viewport.scrollLeft=d.left-(event.clientX-d.x);viewport.scrollTop=d.top-(event.clientY-d.y);return;}
    if(d.role==='tap'||!d.moved)return;
    const p=pointFromEvent(event);
    if(d.role==='corner'){state.corners[d.index]=p;recalibrate();if(state.calibration)state.mode='measure';}
    else if(d.role==='start')state.start=p;
    else if(state.measurements[d.index])state.measurements[d.index][d.role]=p;
    render();
  });
  svg.addEventListener('pointerup',event=>{const d=state.drag;state.drag=null;if(!d)return;if(!d.moved&&(d.role==='tap'||(state.mode==='measure'&&d.role!=='pan'&&d.role!=='start')))addPoint(pointFromEvent(event));else{if(state.calibrationError)notice(state.calibrationError);else notice('');render();}});
  svg.addEventListener('pointercancel',()=>{state.drag=null;render();});
  $('addCoordinate').addEventListener('click',()=>{const x=Number($('coordX').value),y=Number($('coordY').value);if(!Number.isFinite(x)||!Number.isFinite(y)||x<0||x>100||y<0||y>100){notice('Enter coordinates from 0 to 100 percent.');return;}addPoint({x:x/100*state.width,y:y/100*state.height});});
  $('referenceButton').addEventListener('click',()=>{state.mode='reference';state.corners=[];state.measurements=[];state.areas=[];state.areaPoints=[];state.measureKind='length';state.start=null;state.calibration=null;state.pan=false;notice('Select the rectangle’s corners in order. The first edge is its width.');render();});
  $('measureButton').addEventListener('click',()=>{state.mode='measure';state.measureKind='length';state.areaPoints=[];state.start=null;state.pan=false;notice('');render();});
  $('areaButton').addEventListener('click',()=>{state.mode='measure';state.measureKind='area';state.areaPoints=[];state.start=null;state.pan=false;notice('Mark the outline in order. Select at least three corners, then finish.');render();});
  $('finishArea').addEventListener('click',()=>{try{areaValue(state.areaPoints);state.areas.push(state.areaPoints.map(p=>({...p})));state.areaPoints=[];state.measureKind='length';notice('Area measured on the reference plane.');render();}catch(error){notice(error.message+' Undo a point or start the outline again.');}});
  $('undoButton').addEventListener('click',()=>{if(state.areaPoints.length)state.areaPoints.pop();else if(state.start)state.start=null;else if(state.mode==='reference'&&state.corners.length){state.corners.pop();recalibrate();}else if(state.areas.length)state.areas.pop();else if(state.measurements.length)state.measurements.pop();else if(state.corners.length){state.corners.pop();state.mode='reference';recalibrate();}notice('');render();});
  $('panButton').addEventListener('click',()=>{state.pan=!state.pan;render();});
  $('zoom').addEventListener('change',()=>{state.zoom=Number($('zoom').value);layout();});
  $('outputUnit').addEventListener('change',render);
  function updateDimensions(){recalibrate();if(state.calibration&&state.corners.length===4)state.mode='measure';notice(state.calibrationError);render();}
  for(const id of ['refWidth','refHeight'])$(id).addEventListener('input',()=>{$('preset').value='custom';updateDimensions();});
  $('refUnit').addEventListener('change',()=>{const next=$('refUnit').value;for(const id of ['refWidth','refHeight'])$(id).value=Number((Number($(id).value)*units[state.refUnit]/units[next]).toPrecision(10));state.refUnit=next;updateDimensions();});
  $('preset').addEventListener('change',()=>{const preset=$('preset').value;if(preset==='letter'){$('refWidth').value=8.5;$('refHeight').value=11;$('refUnit').value='in';}else if(preset==='a4'){$('refWidth').value=21;$('refHeight').value=29.7;$('refUnit').value='cm';}state.refUnit=$('refUnit').value;updateDimensions();});
  async function setPhoto(src,title,isDemo=false){
    const loadId=++state.loadId;const img=new Image();img.src=src;await img.decode();if(loadId!==state.loadId)return false;
    if(!img.naturalWidth||!img.naturalHeight)throw Error('This image has no readable dimensions.');
    const scale=Math.min(1,3000/Math.max(img.naturalWidth,img.naturalHeight));
    const canvas=document.createElement('canvas');canvas.width=Math.round(img.naturalWidth*scale);canvas.height=Math.round(img.naturalHeight*scale);
    const ctx=canvas.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0,canvas.width,canvas.height);
    photo.src=canvas.toDataURL('image/jpeg',.94);await photo.decode();if(loadId!==state.loadId)return false;
    state.width=canvas.width;state.height=canvas.height;state.title=title;state.demo=isDemo;state.loaded=true;state.corners=[];state.calibration=null;state.measurements=[];state.areas=[];state.areaPoints=[];state.measureKind='length';state.start=null;state.mode='reference';state.zoom=1;state.pan=false;state.calibrationError='';$('zoom').value='1';viewport.scrollLeft=0;viewport.scrollTop=0;
    photo.alt=isDemo?'Illustrated flat surface with a 20 by 15 centimeter reference rectangle and a flat panel':'Your selected photo with measurement overlays';
    notice(isDemo?'':'Enter your reference rectangle’s actual width and height, then tap its four corners.');layout();render();return true;
  }
  async function loadFile(event){
    const file=event.target.files[0];if(!file)return;
    if(file.size>40*1024*1024){notice('Please choose an image under 40 MB.');event.target.value='';return;}
    const url=URL.createObjectURL(file);
    try{await setPhoto(url,file.name,false);}catch{notice('This browser could not read the image. Try a JPEG, PNG, or WebP photo.');}
    finally{URL.revokeObjectURL(url);event.target.value='';}
  }
  $('fileInput').addEventListener('change',loadFile);$('cameraInput').addEventListener('change',loadFile);
  // Android's native shell uses the system photo picker; do not promise a still-camera intent.
  try{if(window.parent.PhotoMeasureNative){document.querySelector('label[for="cameraInput"]').hidden=true;$('cameraInput').disabled=true;}}catch{}
  function demoPoint(x,y){const d=1+.0014*x+.0028*y;return{x:(9.1*x+1.3*y+36)/d,y:(-.65*x+8.5*y+120)/d};}
  function demoSvg(){
    const polygon=(points,fill,stroke='#8aa7aa',width=1)=>`<polygon points="${points.map(([x,y])=>{const p=demoPoint(x,y);return`${p.x},${p.y}`;}).join(' ')}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`;
    const line=(a,b,color='#bacbcb')=>{const p=demoPoint(...a),q=demoPoint(...b);return`<path d="M${p.x} ${p.y}L${q.x} ${q.y}" stroke="${color}" stroke-width="1"/>`;};
    const text=(x,y,t,size=19,color='#456569')=>{const p=demoPoint(x,y);return`<text x="${p.x}" y="${p.y}" fill="${color}" font-family="system-ui,sans-serif" font-size="${size}">${t}</text>`;};
    let content=polygon([[0,0],[108,0],[108,72],[0,72]],'#d7e4df','#a4bdb5',2);
    for(let x=0;x<=108;x+=6)content+=line([x,0],[x,72]);for(let y=0;y<=72;y+=6)content+=line([0,y],[108,y]);
    content+=polygon([[12,36],[32,36],[32,51],[12,51]],'#fffef8','#7a9994',2);
    content+=text(14,42,'REFERENCE',12)+text(14,46,'20 × 15 cm',13);
    content+=polygon([[49,15],[81,15],[81,39],[49,39]],'#355e67','#244a54',3);
    content+=polygon([[51,17],[79,17],[79,37],[51,37]],'none','#77979b',1);
    content+=text(53,27,'FLAT PANEL',18,'#e1eeed');content+=text(49,52,'All shapes share this surface.',15);
    return`<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="680" viewBox="0 0 1000 680"><rect width="1000" height="680" fill="#e8eef0"/>${content}<text x="30" y="650" fill="#647b80" font-family="system-ui,sans-serif" font-size="15">Practice illustration · known geometry</text></svg>`;
  }
  async function loadDemo(){
    try{const loaded=await setPhoto('data:image/svg+xml;charset=utf-8,'+encodeURIComponent(demoSvg()),'Practice image · illustration',true);if(!loaded)return;
      $('preset').value='custom';$('refWidth').value=20;$('refHeight').value=15;$('refUnit').value='cm';$('outputUnit').value='cm';state.refUnit='cm';
      state.corners=[[12,36],[32,36],[32,51],[12,51]].map(([x,y])=>demoPoint(x,y));recalibrate();state.measurements=[{a:demoPoint(49,15),b:demoPoint(81,15)}];state.mode='measure';notice('Example calibrated: the panel is 32 cm wide. Choose your own photo to make a real estimate.');render();
    }catch(error){notice('Could not load the example: '+error.message);}
  }
  $('demoButton').addEventListener('click',loadDemo);
  $('exportButton').addEventListener('click',()=>{
    if(!state.calibration||!(state.measurements.length+state.areas.length))return;
    try{state.measurements.forEach(m=>G.measure(state.calibration,m.a,m.b));state.areas.forEach(p=>areaValue(p));}catch{notice('Adjust or remove invalid measurements before saving the image.');return;}
    const c=document.createElement('canvas');c.width=state.width;const font=Math.max(18,state.width*.018),footerHeight=font*6;c.height=state.height+footerHeight;const ctx=c.getContext('2d');ctx.drawImage(photo,0,0,state.width,state.height);
    ctx.lineWidth=Math.max(3,state.width*.003);ctx.strokeStyle='#007662';ctx.beginPath();state.corners.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.closePath();ctx.stroke();
    const label=(text,x,y)=>{ctx.font=`600 ${font}px system-ui`;const w=ctx.measureText(text).width+font;const xx=Math.max(0,Math.min(c.width-w,x-w/2));const yy=Math.max(font*1.5,Math.min(state.height,y));ctx.fillStyle='#102c35';ctx.fillRect(xx,yy-font*1.5,w,font*1.8);ctx.fillStyle='#fff';ctx.fillText(text,xx+font/2,yy-font*.2);};
    state.measurements.forEach((m,i)=>{let result;try{result=G.measure(state.calibration,m.a,m.b);}catch{return;}ctx.strokeStyle='#e18a25';ctx.beginPath();ctx.moveTo(m.a.x,m.a.y);ctx.lineTo(m.b.x,m.b.y);ctx.stroke();for(const p of [m.a,m.b]){ctx.beginPath();ctx.arc(p.x,p.y,font*.25,0,Math.PI*2);ctx.fillStyle='#fff';ctx.fill();ctx.stroke();}label(`${i+1}: ${distanceText(result.length)}`,(m.a.x+m.b.x)/2,(m.a.y+m.b.y)/2-font*.4);});
    state.areas.forEach((points,i)=>{ctx.beginPath();points.forEach((p,j)=>j?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.closePath();ctx.fillStyle='#178bb82c';ctx.fill();ctx.strokeStyle='#176586';ctx.stroke();label(`Area ${i+1}: ${areaText(areaValue(points))}`,points.reduce((a,p)=>a+p.x,0)/points.length,points.reduce((a,p)=>a+p.y,0)/points.length);});
    ctx.fillStyle='#102c35';ctx.fillRect(0,state.height,c.width,footerHeight);ctx.fillStyle='#fff';ctx.font=`600 ${font}px system-ui`;ctx.fillText(`Photo Measure${state.demo?' · PRACTICE ILLUSTRATION':''}`,font,state.height+font*1.6);ctx.font=`${font*.82}px system-ui`;ctx.fillText(`Reference: ${$('refWidth').value} × ${$('refHeight').value} ${$('refUnit').value} · perspective corrected`,font,state.height+font*3);ctx.fillText('Estimates on one flat surface. Real-world accuracy unvalidated.',font,state.height+font*4.3);ctx.fillText('Camera distance and depth are not measured.',font,state.height+font*5.4);
    c.toBlob(blob=>{if(!blob){notice('The image could not be exported.');return;}if(window.parent!==window){const reader=new FileReader();reader.onload=()=>{window.parent.postMessage({type:'photo-measure.save-file',base64:String(reader.result).split(',')[1]},location.protocol==='file:'?'*':location.origin);notice('Annotated image prepared for saving.');};reader.readAsDataURL(blob);return;}const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='photo-measure-estimates.png';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);notice('Annotated image prepared. Your browser may open it or save it to Downloads.');},'image/png');
  });
  new ResizeObserver(layout).observe(viewport);
  if(window.parent!==window){document.body.classList.add('embedded');new ResizeObserver(()=>{window.parent.postMessage({type:'photo-measure.planar-height',height:Math.ceil(document.body.getBoundingClientRect().height)},location.protocol==='file:'?'*':location.origin);}).observe(document.body);}
  loadDemo();
})();
