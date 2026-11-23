/* Photo Measure: client-only, dependency-free, planar measurement prototype. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const G = window.PhotoGeometry;
  const units = {mm: .001, cm: .01, m: 1, in: .0254, ft: .3048};
  const state = {width: 1000, height: 680, corners: [], calibration: null, mode: 'measure', start: null, measurements: [], zoom: 1, pan: false, drag: null, demo: true, title: 'Practice image · illustration', loaded: false, loadId: 0, refUnit: 'in', calibrationError: '', measureKind:'length', areaPoints:[], areas:[]};
  const svg = $('overlay'), photo = $('photo'), viewport = $('viewport'), stage = $('imageStage');
  const NS = 'http://www.w3.org/2000/svg';
  const fmt = n => new Intl.NumberFormat(undefined, {maximumSignificantDigits: 3}).format(n);
  // Results whose tap-error interval exceeds this fraction are not shown as a number.
  const RELIABLE_FRACTION = .1;
  const TOO_FAR = 'Too far from the reference for a usable number. Put the reference nearer to what you measure, use a bigger reference (for a TV, its four screen corners), or stand farther back so both are smaller in the photo but square-on.';
  // Detector-found corners are sub-pixel; hand-placed corners keep the tap uncertainty.
  const DETECTED_CORNER_SIGMA_PX = 0.6;
  const mopts = () => state.cornersDetected ? {cornerSigmaPx: DETECTED_CORNER_SIGMA_PX} : undefined;
  // Above RELIABLE_FRACTION the value is shown as rough with its range; above this it is withheld.
  const ROUGH_FRACTION = .25;
  const fixed = (n, d) => new Intl.NumberFormat(undefined, {minimumFractionDigits: d, maximumFractionDigits: d}).format(n);
  const rough = n => new Intl.NumberFormat(undefined, {maximumSignificantDigits: 2}).format(n);
  // Digits follow the interval: one significant figure of the uncertainty, at most four in the value.
  function estimate(result, value, power) {
    const unit = $('outputUnit').value + (power === 2 ? '²' : ''), scale = units[$('outputUnit').value] ** power, v = value / scale;
    const reliable = result.uncertainty !== null && result.uncertainty <= RELIABLE_FRACTION * value;
    if (!reliable && result.uncertainty !== null && result.uncertainty <= ROUGH_FRACTION * value) {
      const pct = Math.round(100 * result.uncertainty / value);
      return {reliable, unit, value: `≈ ${rough(v)}`, tag: `≈ ${rough(v)} ${unit} (rough, ±${pct}%)`, detail: `Rough: ${rough(result.low / scale)}–${rough(result.high / scale)} ${unit}. It is far from the reference, so small errors in the reference corners grow.`};
    }
    if (!reliable) {
      const range = result.uncertainty === null ? '' : `Roughly ${rough(result.low / scale)}–${rough(result.high / scale)} ${unit}. `;
      return {reliable, unit, value: 'Unreliable', tag: 'Unreliable · too far from reference', detail: range + TOO_FAR};
    }
    const u = result.uncertainty / scale;
    if (!(u > 0)) return {reliable, unit, value: `≈ ${fmt(v)}`, tag: `≈ ${fmt(v)} ${unit}`, detail: ''};
    const e = Math.max(-6, Math.floor(Math.log10(u)), Math.floor(Math.log10(Math.max(Math.abs(v), u))) - 3);
    const round = n => e < 0 ? fixed(n, -e) : fixed(Math.round(n / 10 ** e) * 10 ** e, 0);
    const range = `${round(result.low / scale)}–${round(result.high / scale)}`;
    return {reliable, unit, value: `≈ ${round(v)}`, tag: `≈ ${round(v)} ${unit} (${range})`, detail: `Range ${range} ${unit} for ±${G.DEFAULT_TAP_SIGMA_PX} px tap error${state.cornersDetected ? ` and ±${DETECTED_CORNER_SIGMA_PX} px on the detected reference corners` : ''}`};
  }
  // Metric beside US output units, e.g. "(41.2 cm)" or "(0.63 m²)".
  function metricNote(value, power) {
    const out = $('outputUnit').value;
    if (!['in', 'ft'].includes(out) || !Number.isFinite(value)) return '';
    const nf = d => new Intl.NumberFormat(undefined, {maximumFractionDigits: d});
    if (power === 2) return `${nf(value < 1 ? 3 : 2).format(value)} m²`;
    return value < 1 ? `${nf(1).format(value * 100)} cm` : `${nf(2).format(value)} m`;
  }
  const lengthEstimate = result => estimate(result, result.length, 1);
  const areaEstimate = result => estimate(result, result.area, 2);
  const shape = (tag, attrs = {}, text) => { const el = document.createElementNS(NS, tag); for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, String(v)); if (text !== undefined) el.textContent = text; svg.appendChild(el); return el; };
  function notice(message) { $('notice').textContent = message; $('notice').hidden = !message; }
  const isPaper = () => ['letter', 'a4'].includes($('preset').value);
  const isDiagonal = () => $('preset').value === 'diagonal';
  const isLength = () => $('preset').value === 'length';
  const needed = () => isLength() ? 2 : 4;
  function inverse3(m) {
    const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, det = a * A + b * B + c * C;
    return [A / det, (c * h - b * i) / det, (b * f - c * e) / det, B / det, (a * i - c * g) / det, (c * d - a * f) / det, C / det, (b * g - a * h) / det, (a * e - b * d) / det];
  }
  // Height/width of the marked rectangle from perspective: with the camera's focal length
  // the homography's two in-plane directions give the true side ratio (they must also
  // come out perpendicular, which checks the corners and the focal length).
  function photoAspect() {
    const H = inverse3(G.calibrateRectangle(state.corners, 1, 1).matrix);
    const f = window.PhotoExif ? window.PhotoExif.focalPixels(state.exif?.f35, state.width, state.height) : 26 * Math.hypot(state.width, state.height) / Math.hypot(36, 24);
    const cx = state.width / 2, cy = state.height / 2, r = v => [(v[0] - cx * v[2]) / f, (v[1] - cy * v[2]) / f, v[2]];
    const a = r([H[0], H[3], H[6]]), b = r([H[1], H[4], H[7]]), n = v => Math.hypot(...v);
    return {ratio: n(b) / n(a), cos: (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (n(a) * n(b)), fromPhoto: !!state.exif?.f35};
  }
  // For paper the user may start at any corner: the shorter edge in the image is the
  // paper's short side. A custom rectangle keeps the rule that edge 1 to 2 is its width.
  function dimensions() {
    if (isLength()) { const L = Number($('refDiagonal').value) * units[$('refUnit').value]; return {width: L, height: L}; }
    if (isDiagonal()) {
      const D = Number($('refDiagonal').value) * units[$('refUnit').value], shape = $('refShape').value;
      if (state.corners.length !== 4) return {width: D / Math.SQRT2, height: D / Math.SQRT2};
      if (shape === 'photo') {
        const {ratio, cos} = photoAspect();
        if (!(Math.abs(cos) <= 0.05)) throw new Error('These corners don\'t form a rectangle for this camera. Check the corners, or choose the screen\'s shape instead.');
        const w = D / Math.sqrt(1 + ratio * ratio);
        return {width: w, height: w * ratio};
      }
      const a = Number(shape), long = D * a / Math.sqrt(1 + a * a), short = D / Math.sqrt(1 + a * a);
      const c = state.corners, e = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
      return (e(c[0], c[1]) + e(c[2], c[3])) >= (e(c[1], c[2]) + e(c[3], c[0])) ? {width: long, height: short} : {width: short, height: long};
    }
    const w = Number($('refWidth').value) * units[$('refUnit').value], h = Number($('refHeight').value) * units[$('refUnit').value];
    if (!isPaper() || state.corners.length !== 4) return {width: w, height: h};
    const c = state.corners, e = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
    const first = (e(c[0], c[1]) + e(c[2], c[3])) / 2, second = (e(c[1], c[2]) + e(c[3], c[0])) / 2;
    const short = Math.min(w, h), long = Math.max(w, h);
    return first <= second ? {width: short, height: long} : {width: long, height: short};
  }
  function paperStatus(text) { $('paperStatus').textContent = text; }
  // Look for the reference sheet in the loaded photo and place its corners.
  function photoPixels() {
    const c = document.createElement('canvas'); c.width = state.width; c.height = state.height;
    const ctx = c.getContext('2d', {willReadFrequently: true}); ctx.drawImage(photo, 0, 0, state.width, state.height);
    return ctx.getImageData(0, 0, state.width, state.height);
  }
  function applyFound(found, what) {
    state.corners = found.corners.map(p => ({x: p.x, y: p.y})); state.measurements = []; state.areas = []; state.areaPoints = []; state.start = null;
    state.cornersDetected = true;
    recalibrate();
    if (!state.calibration) { state.mode = 'reference'; notice((state.calibrationError || 'Those corners are not usable.') + ' Drag a corner to fix it.'); render(); return false; }
    state.mode = 'measure'; state.measureKind = 'length';
    paperStatus(what === 'Screen'
      ? 'Outlined the TV. The outline usually follows the outer frame, but the size you entered is the picture area only: zoom in and drag each corner to where the picture starts.'
      : `${what} selected. Check that the green outline sits on its edges; drag a corner to adjust. Wrong item? Tap “Wrong item?” and tap the right one.`);
    notice(`${what} selected. Check the corners, then tap two points to measure.`);
    render(); return true;
  }
  // The user points at the reference: outline the rectangle under the tap.
  function pickAt(p) {
    const what = isDiagonal() ? 'Screen' : 'Paper';
    let found = null;
    try { found = window.PaperDetector && window.PaperDetector.detectPaperAt(photoPixels(), p); } catch { found = null; }
    if (found) return applyFound(found, what);
    state.mode = 'pick'; state.corners = []; state.cornersDetected = false; recalibrate();
    notice(`Couldn't outline the ${what.toLowerCase()} there. Tap another spot on it, or use “Tap corners myself” to place its corners.`);
    render(); return false;
  }
  function findPaper(auto) {
    if (!state.loaded || state.demo && auto) return false;
    if (!window.PaperDetector) { paperStatus('Automatic paper finding is unavailable here. Tap the corners yourself.'); return false; }
    let found = null;
    try { found = window.PaperDetector.detectPaper(photoPixels()); } catch { found = null; }
    if (!found) {
      state.mode = 'pick'; state.corners = []; recalibrate();
      paperStatus('Couldn\'t find the paper on its own. Tap the middle of the paper and the app will outline it.');
      notice('Tap the middle of the paper.');
      render(); return false;
    }
    return applyFound(found, 'Paper');
  }
  function areaResult(points){if(!state.calibration)throw Error('Set a valid reference first.');return G.measureArea(state.calibration,points,mopts());}
  function postResults(){if(window.parent===window)return;let results=[];try{if(state.calibration){results=state.measurements.map(m=>({...m,...G.measure(state.calibration,m.a,m.b,mopts())})).map(m=>({a:m.a,b:m.b,lengthM:m.length,extrapolated:m.extrapolated,lowM:m.low,highM:m.high,reliable:lengthEstimate(m).reliable}));for(const points of state.areas){const r=areaResult(points);results.push({points,areaM2:r.area,extrapolated:r.extrapolated,lowM2:r.low,highM2:r.high,reliable:areaEstimate(r).reliable});}}}catch{results=[];}let d={width:null,height:null};try{d=dimensions();}catch{results=[];}const lengthOnly=isLength();window.parent.postMessage({type:'photo-measure.planar-results',payload:{results,synthetic:state.demo,width:state.width,height:state.height,referenceCorners:state.corners.map(p=>({...p})),referenceWidthM:lengthOnly?null:d.width,referenceHeightM:lengthOnly?null:d.height,referenceLengthM:lengthOnly?d.width:null,lengthOnly,referenceKind:$('preset').value}},location.protocol==='file:'?'*':location.origin);}
  function recalibrate() {
    state.calibration = null; state.calibrationError = '';
    if (state.corners.length !== needed()) return;
    if (isLength()) {
      // One known length: a similarity scale, exact only when the surface faces the camera.
      // Build a square on the segment so the standard calibration and tap error apply.
      try {
        const L = Number($('refDiagonal').value) * units[$('refUnit').value], [a, b] = state.corners;
        if (!(L > 0)) throw new Error('Enter the known length.');
        const px = Math.hypot(b.x - a.x, b.y - a.y);
        if (px < 20) throw new Error('Tap two points farther apart.');
        const perp = {x: -(b.y - a.y), y: b.x - a.x};
        state.calibration = G.calibrateRectangle([a, b, {x: b.x + perp.x, y: b.y + perp.y}, {x: a.x + perp.x, y: a.y + perp.y}], L, L);
        state.calibration.lengthOnly = true;
        paperStatus(`Scale: ${fmt(px / (L / units[$('refUnit').value]))} pixels per ${$('refUnit').value}. This assumes the surface faces the camera; for a photo taken at an angle, use “TV or monitor, 4 corners” or paper.`);
      } catch (error) { state.calibrationError = error.message; }
      return;
    }
    try { const d = dimensions(); state.calibration = G.calibrateRectangle(state.corners, d.width, d.height); }
    catch (error) { state.calibrationError = error.message; }
    if (isDiagonal() && state.calibration) {
      const u = $('refUnit').value, d = dimensions(), show = m => fmt(m / units[u]);
      let note = `Screen ${show(d.width)} × ${show(d.height)} ${u} (width × height) from the ${$('refDiagonal').value} ${u} diagonal.`;
      if ($('refShape').value === 'photo') note += ` Shape worked out from the photo using the camera's ${state.exif?.f35 ? 'focal length from the photo\'s data' : 'assumed typical focal length'}; picking 16:9 is more reliable for a TV.`;
      paperStatus(note);
    }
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
    if (state.corners.length > 1) shape(state.corners.length===4&&!isLength()?'polygon':'polyline',{points:state.corners.map(p=>`${p.x},${p.y}`).join(' '),fill:state.corners.length===4&&!isLength()?'#00bc9030':'none',stroke:'#007662','stroke-width':2.5*s,'stroke-dasharray':`${7*s} ${4*s}`,'pointer-events':'none'});
    for (const [i,p] of state.corners.entries()) handle(p,'corner',i,'#007662',String(i+1));
    for (const [i,m] of state.measurements.entries()) {
      shape('line',{x1:m.a.x,y1:m.a.y,x2:m.b.x,y2:m.b.y,stroke:'#e17b18','stroke-width':3*s,'pointer-events':'none'});
      let text='Set reference';
      try { if(state.calibration) text=lengthEstimate(G.measure(state.calibration,m.a,m.b,mopts())).tag; } catch { text='Adjust points'; }
      tagAt((m.a.x+m.b.x)/2,(m.a.y+m.b.y)/2-12*s,text);
      handle(m.a,'a',i,'#b75c0d'); handle(m.b,'b',i,'#b75c0d');
    }
    for(const points of [...state.areas,state.areaPoints]){if(!points.length)continue;const complete=points!==state.areaPoints;shape(complete?'polygon':'polyline',{points:points.map(p=>`${p.x},${p.y}`).join(' '),fill:complete?'#178bb82c':'none',stroke:'#176586','stroke-width':2.5*s,'pointer-events':'none'});points.forEach(p=>shape('circle',{cx:p.x,cy:p.y,r:4*s,fill:'#fff',stroke:'#176586','stroke-width':2*s,'pointer-events':'none'}));if(complete){let label='Adjust outline';try{label=areaEstimate(areaResult(points)).tag;}catch{}tagAt(points.reduce((a,p)=>a+p.x,0)/points.length,points.reduce((a,p)=>a+p.y,0)/points.length,label);}}
    if (state.start) handle(state.start,'start',0,'#b75c0d','Start');
    svg.classList.toggle('pan-mode',state.pan);
  }
  function renderResults() {
    const list=$('measurements'); list.replaceChildren();
    if (!state.measurements.length&&!state.areas.length) { const p=document.createElement('p');p.className='empty-result';p.textContent=state.calibration?'Tap two points on the photo to measure a length or gap.':'Set the reference rectangle, then choose two points to measure.';list.appendChild(p); }
    const row=(title,ariaLabel,compute,describe,remove)=>{
      const item=document.createElement('div');item.className='measurement';
      const info=document.createElement('div');const name=document.createElement('p');name.className='name';name.textContent=`${title}${state.demo?' · practice':''}`;info.appendChild(name);
      const value=document.createElement('div');value.className='value';const notes=[];
      try {if (!state.calibration) throw Error('Set a valid reference.');const result=compute();const e=describe(result);value.textContent=e.value;if(e.reliable||e.value.startsWith('≈')){const unit=document.createElement('small');unit.textContent=e.unit;value.appendChild(unit);}if(e.value.startsWith('≈')){const mn=metricNote(result.length??result.area,result.length!==undefined?1:2);if(mn)notes.push(mn);}if(e.detail)notes.push(e.detail);if(result.extrapolated)notes.push('Outside reference · placement matters more');}
      catch (error) {value.textContent='—';notes.push(error.message);}
      info.appendChild(value);for(const note of notes){const context=document.createElement('div');context.className='context';context.textContent=note;info.appendChild(context);}
      const button=document.createElement('button');button.className='remove-button';button.textContent='×';button.setAttribute('aria-label',ariaLabel);button.addEventListener('click',()=>{remove();render();});item.append(info,button);list.appendChild(item);
    };
    state.measurements.forEach((m,i)=>row(`Measurement ${i+1}`,`Remove measurement ${i+1}`,()=>G.measure(state.calibration,m.a,m.b,mopts()),lengthEstimate,()=>state.measurements.splice(i,1)));
    state.areas.forEach((points,i)=>row(`Area ${i+1}`,`Remove area ${i+1}`,()=>areaResult(points),areaEstimate,()=>state.areas.splice(i,1)));
  }
  function render() {
    let instruction='Tap two points on the surface.', step='Measure';
    if(state.mode==='pick'){step='Reference';instruction=`Tap the middle of the ${isDiagonal()?'screen':'paper'} to select it.`;}
    else if(state.mode==='reference'){step='Reference';instruction=isLength()?(state.corners.length<2?`Tap end ${state.corners.length+1} of 2 of the known length.`:'Drag an end to adjust it.'):state.corners.length<4?`Tap corner ${state.corners.length+1} of 4. ${state.corners.length===1?'Corner 1 to 2 is the width.':'Continue around the rectangle.'}`:'Adjust the corners or dimensions to make a valid rectangle.';}
    else if(state.measureKind==='area'){step='Area';instruction=`Tap corners around the outline (${state.areaPoints.length} placed), then finish the area.`;}
    else if(state.start)instruction='Tap the other end of this length or gap.';
    if(state.pan){step='Move';instruction='Drag to move the zoomed image. Tap “Move image” again to place points.';}
    $('instruction').textContent=instruction;$('stepLabel').textContent=step;
    $('calibrationBadge').textContent=state.calibration?'Reference ready':(isLength()?`${state.corners.length}/2 points`:`${state.corners.length}/4 corners`);
    $('calibrationBadge').classList.toggle('pending',!state.calibration);
    const measurementsValid=!!state.calibration&&(state.measurements.length+state.areas.length)>0&&state.measurements.every(m=>{try{G.measure(state.calibration,m.a,m.b,mopts());return true;}catch{return false;}})&&state.areas.every(p=>{try{areaResult(p);return true;}catch{return false;}});
    $('measureButton').disabled=!state.calibration;$('exportButton').disabled=!measurementsValid;
    $('exportButton').title=measurementsValid?'Save the photo with all measurements':'Set a valid reference and adjust any invalid measurements before saving';
    $('undoButton').disabled=!state.start&&!state.measurements.length&&!state.corners.length&&!state.areaPoints.length&&!state.areas.length;
    $('areaButton').disabled=!state.calibration;$('finishArea').hidden=state.measureKind!=='area';$('finishArea').disabled=state.areaPoints.length<3;
    $('panButton').setAttribute('aria-pressed',String(state.pan));
    $('photoTitle').textContent=state.title;renderOverlay();renderResults();postResults();
  }
  function addPoint(p) {
    if(!state.loaded)return;state.pan=false;notice('');
    if(state.mode==='pick'){pickAt(p);return;}
    if(state.mode==='reference'){
      if(state.corners.length===needed()){notice('Drag a corner to adjust it, or mark the reference again.');return;}
      state.corners.push(p);state.cornersDetected=false;recalibrate();
      if(state.calibration){state.mode='measure';notice('Reference set. Select two points on this same surface.');}
      else if(state.calibrationError)notice(state.calibrationError+' Drag a corner to fix it, or undo the last point.');
    }else{
      if(!state.calibration){notice('Mark a valid reference rectangle first.');return;}
      try {G.mapPoint(state.calibration,p);}catch(error){notice(error.message);return;}
      if(state.measureKind==='area'){if(state.areaPoints.length>=1000){notice('Limit the outline to 1000 points.');return;}state.areaPoints.push(p);render();return;}
      if(!state.start)state.start=p;
      else if(Math.hypot(state.start.x-p.x,state.start.y-p.y)<5){notice('Choose two distinct endpoints. Zoom in if needed.');return;}
      else{try{G.measure(state.calibration,state.start,p,mopts());state.measurements.push({a:{...state.start},b:p});state.start=null;}catch(error){notice(error.message);}}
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
    if(d.role==='corner'){state.corners[d.index]=p;state.cornersDetected=false;recalibrate();if(state.calibration)state.mode='measure';}
    else if(d.role==='start')state.start=p;
    else if(state.measurements[d.index])state.measurements[d.index][d.role]=p;
    render();
  });
  svg.addEventListener('pointerup',event=>{const d=state.drag;state.drag=null;if(!d)return;if(!d.moved&&(d.role==='tap'||state.mode==='pick'||(state.mode==='measure'&&d.role!=='pan'&&d.role!=='start')))addPoint(pointFromEvent(event));else{if(state.calibrationError)notice(state.calibrationError);else notice('');render();}});
  svg.addEventListener('pointercancel',()=>{state.drag=null;render();});
  $('addCoordinate').addEventListener('click',()=>{const x=Number($('coordX').value),y=Number($('coordY').value);if(!Number.isFinite(x)||!Number.isFinite(y)||x<0||x>100||y<0||y>100){notice('Enter coordinates from 0 to 100 percent.');return;}addPoint({x:x/100*state.width,y:y/100*state.height});});
  $('pickReference').addEventListener('click',()=>{if(!state.loaded)return;state.mode='pick';state.pan=false;notice(`Tap the middle of the ${isDiagonal()?'screen':'paper'}.`);render();});
  $('findPaper').addEventListener('click',()=>{state.pan=false;notice('Looking for the paper…');setTimeout(()=>findPaper(false),20);});
  $('referenceButton').addEventListener('click',()=>{state.mode='reference';state.corners=[];state.cornersDetected=false;state.measurements=[];state.areas=[];state.areaPoints=[];state.measureKind='length';state.start=null;state.calibration=null;state.pan=false;notice(isLength()?'Tap the two ends of the known length.':isPaper()?'Tap the paper’s four corners in order, starting anywhere.':isDiagonal()?'Tap the four corners of the screen in order.':'Select the rectangle’s corners in order. The first edge is its width.');render();});
  $('measureButton').addEventListener('click',()=>{state.mode='measure';state.measureKind='length';state.areaPoints=[];state.start=null;state.pan=false;notice('');render();});
  $('areaButton').addEventListener('click',()=>{state.mode='measure';state.measureKind='area';state.areaPoints=[];state.start=null;state.pan=false;notice('Mark the outline in order. Select at least three corners, then finish.');render();});
  $('finishArea').addEventListener('click',()=>{try{areaResult(state.areaPoints);state.areas.push(state.areaPoints.map(p=>({...p})));state.areaPoints=[];state.measureKind='length';notice('Area measured on the reference plane.');render();}catch(error){notice(error.message+' Undo a point or start the outline again.');}});
  $('undoButton').addEventListener('click',()=>{if(state.areaPoints.length)state.areaPoints.pop();else if(state.start)state.start=null;else if(state.mode==='reference'&&state.corners.length){state.corners.pop();recalibrate();}else if(state.areas.length)state.areas.pop();else if(state.measurements.length)state.measurements.pop();else if(state.corners.length){state.corners.pop();state.mode='reference';recalibrate();}notice('');render();});
  $('panButton').addEventListener('click',()=>{state.pan=!state.pan;render();});
  $('zoom').addEventListener('change',()=>{state.zoom=Number($('zoom').value);layout();});
  $('outputUnit').addEventListener('change',render);
  function updateDimensions(){recalibrate();if(state.calibration&&state.corners.length===needed())state.mode='measure';notice(state.calibrationError);render();}
  for(const id of ['refWidth','refHeight'])$(id).addEventListener('input',()=>{$('preset').value='custom';showPreset();updateDimensions();});
  for(const id of ['refDiagonal','refShape'])$(id).addEventListener('input',updateDimensions);
  function showPreset(){const diag=isDiagonal()||isLength();$('diagonalRow').hidden=!diag;document.querySelector('label[for="refShape"]').hidden=isLength();document.querySelector('label[for="refDiagonal"]').firstChild.textContent=isLength()?'Known length':'Diagonal';for(const id of ['refWidth','refHeight'])document.querySelector(`label[for="${id}"]`).hidden=diag;$('findPaper').hidden=!isPaper();$('pickReference').hidden=!(isPaper()||isDiagonal());$('pickReference').textContent=isDiagonal()?'Tap the screen to outline it':'Wrong item? Tap the right one';$('referenceButton').textContent=isPaper()?'Tap corners myself':'Mark reference corners';
    if(isLength())paperStatus('Tap the two ends of something whose length you know, such as two opposite corners of a TV screen. Take the photo facing the surface squarely.');else if(diag)paperStatus('Tap the four corners of the screen itself, not the frame around it.');else if(isPaper())paperStatus('Keep the paper flat, fully in view and close to what you measure. Lengths are measured on the paper\'s surface (the wall).');else paperStatus('Tap the rectangle\'s corners in order; the edge from 1 to 2 is its width.');}
  $('refUnit').addEventListener('change',()=>{const next=$('refUnit').value;for(const id of ['refWidth','refHeight','refDiagonal'])$(id).value=Number((Number($(id).value)*units[state.refUnit]/units[next]).toPrecision(10));state.refUnit=next;updateDimensions();});
  $('preset').addEventListener('change',()=>{const preset=$('preset').value,wasLength=state.lengthPreset;state.lengthPreset=isLength();if(preset==='letter'){$('refWidth').value=8.5;$('refHeight').value=11;$('refUnit').value='in';}else if(preset==='a4'){$('refWidth').value=21;$('refHeight').value=29.7;$('refUnit').value='cm';}else if((preset==='diagonal'||preset==='length')&&state.refUnit!=='in'){$('refDiagonal').value=Number((Number($('refDiagonal').value)*units[state.refUnit]/units.in).toPrecision(10));$('refUnit').value='in';}if($('refUnit').value!==state.refUnit&&(preset==='letter'||preset==='a4'))$('refDiagonal').value=Number((Number($('refDiagonal').value)*units[state.refUnit]/units[$('refUnit').value]).toPrecision(10));state.refUnit=$('refUnit').value;showPreset();if(state.loaded&&(state.corners.length!==needed()||wasLength!==state.lengthPreset)){state.mode='reference';state.corners=[];state.measurements=[];state.areas=[];state.areaPoints=[];state.start=null;}updateDimensions();});
  async function setPhoto(src,title,isDemo=false){
    const loadId=++state.loadId;const img=new Image();img.src=src;await img.decode();if(loadId!==state.loadId)return false;
    if(!img.naturalWidth||!img.naturalHeight)throw Error('This image has no readable dimensions.');
    const scale=Math.min(1,3000/Math.max(img.naturalWidth,img.naturalHeight));
    const canvas=document.createElement('canvas');canvas.width=Math.round(img.naturalWidth*scale);canvas.height=Math.round(img.naturalHeight*scale);
    const ctx=canvas.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0,canvas.width,canvas.height);
    photo.src=canvas.toDataURL('image/jpeg',.94);await photo.decode();if(loadId!==state.loadId)return false;
    state.width=canvas.width;state.height=canvas.height;state.title=title;state.cornersDetected=false;state.demo=isDemo;state.loaded=true;state.corners=[];state.calibration=null;state.measurements=[];state.areas=[];state.areaPoints=[];state.measureKind='length';state.start=null;state.mode='reference';state.zoom=1;state.pan=false;state.calibrationError='';$('zoom').value='1';viewport.scrollLeft=0;viewport.scrollTop=0;
    photo.alt=isDemo?'Illustrated flat surface with a sheet of letter paper and a flat panel':'Your selected photo with measurement overlays';
    notice(isDemo?'':'Looking for the paper…');layout();render();
    if(isDemo)state.exif=null;
    if(!isDemo){if(isPaper())setTimeout(()=>findPaper(true),20);else if(isLength())notice('Tap the two ends of the known length.');else if(isDiagonal())notice('Tap the four corners of the screen, going around it.');else notice('Enter your reference rectangle’s actual width and height, then tap its four corners.');}
    return true;
  }
  async function loadFile(event){
    const file=event.target.files[0];if(!file)return;
    if(file.size>40*1024*1024){notice('Please choose an image under 40 MB.');event.target.value='';return;}
    const url=URL.createObjectURL(file);
    let exif=null;try{exif=window.PhotoExif?window.PhotoExif.focal(await file.slice(0,1<<20).arrayBuffer()):null;}catch{exif=null;}
    try{const previous=state.exif;state.exif=exif;if(!await setPhoto(url,file.name,false))state.exif=previous;}catch{notice('This browser could not read the image. Try a JPEG, PNG, or WebP photo.');}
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
    content+=polygon([[14,40],[41.94,40],[41.94,61.59],[14,61.59]],'#fffef8','#7a9994',2);
    content+=text(19,49,'LETTER PAPER',14)+text(19,54,'11 × 8.5 in',15);
    content+=polygon([[49,15],[81,15],[81,39],[49,39]],'#355e67','#244a54',3);
    content+=polygon([[51,17],[79,17],[79,37],[51,37]],'none','#77979b',1);
    content+=text(53,27,'FLAT PANEL',18,'#e1eeed');content+=text(49,52,'All shapes share this surface.',15);
    return`<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="680" viewBox="0 0 1000 680"><rect width="1000" height="680" fill="#e8eef0"/>${content}<text x="30" y="650" fill="#647b80" font-family="system-ui,sans-serif" font-size="15">Practice illustration · known geometry</text></svg>`;
  }
  async function loadDemo(){
    try{const loaded=await setPhoto('data:image/svg+xml;charset=utf-8,'+encodeURIComponent(demoSvg()),'Practice image · illustration',true);if(!loaded)return;
      if(state.refUnit!=='in')$('refDiagonal').value=Number((Number($('refDiagonal').value)*units[state.refUnit]/units.in).toPrecision(10));
      $('preset').value='letter';$('refWidth').value=8.5;$('refHeight').value=11;$('refUnit').value='in';$('outputUnit').value='in';state.refUnit='in';state.lengthPreset=false;showPreset();
      state.corners=[[14,40],[41.94,40],[41.94,61.59],[14,61.59]].map(([x,y])=>demoPoint(x,y));recalibrate();state.measurements=[{a:demoPoint(49,15),b:demoPoint(81,15)}];state.mode='measure';notice('Example calibrated with a sheet of letter paper: the panel is about 12.6 in wide. Take a photo to measure your own.');render();
    }catch(error){notice('Could not load the example: '+error.message);}
  }
  $('demoButton').addEventListener('click',loadDemo);
  $('exportButton').addEventListener('click',()=>{
    if(!state.calibration||!(state.measurements.length+state.areas.length))return;
    try{state.measurements.forEach(m=>G.measure(state.calibration,m.a,m.b,mopts()));state.areas.forEach(p=>areaResult(p));}catch{notice('Adjust or remove invalid measurements before saving the image.');return;}
    const c=document.createElement('canvas');c.width=state.width;const font=Math.max(18,state.width*.018),footerHeight=font*6;c.height=state.height+footerHeight;const ctx=c.getContext('2d');ctx.drawImage(photo,0,0,state.width,state.height);
    ctx.lineWidth=Math.max(3,state.width*.003);ctx.strokeStyle='#007662';ctx.beginPath();state.corners.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.closePath();ctx.stroke();
    const label=(text,x,y)=>{ctx.font=`600 ${font}px system-ui`;const w=ctx.measureText(text).width+font;const xx=Math.max(0,Math.min(c.width-w,x-w/2));const yy=Math.max(font*1.5,Math.min(state.height,y));ctx.fillStyle='#102c35';ctx.fillRect(xx,yy-font*1.5,w,font*1.8);ctx.fillStyle='#fff';ctx.fillText(text,xx+font/2,yy-font*.2);};
    state.measurements.forEach((m,i)=>{let result;try{result=G.measure(state.calibration,m.a,m.b,mopts());}catch{return;}ctx.strokeStyle='#e18a25';ctx.beginPath();ctx.moveTo(m.a.x,m.a.y);ctx.lineTo(m.b.x,m.b.y);ctx.stroke();for(const p of [m.a,m.b]){ctx.beginPath();ctx.arc(p.x,p.y,font*.25,0,Math.PI*2);ctx.fillStyle='#fff';ctx.fill();ctx.stroke();}label(`${i+1}: ${lengthEstimate(result).tag}`,(m.a.x+m.b.x)/2,(m.a.y+m.b.y)/2-font*.4);});
    state.areas.forEach((points,i)=>{ctx.beginPath();points.forEach((p,j)=>j?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.closePath();ctx.fillStyle='#178bb82c';ctx.fill();ctx.strokeStyle='#176586';ctx.stroke();label(`Area ${i+1}: ${areaEstimate(areaResult(points)).tag}`,points.reduce((a,p)=>a+p.x,0)/points.length,points.reduce((a,p)=>a+p.y,0)/points.length);});
    ctx.fillStyle='#102c35';ctx.fillRect(0,state.height,c.width,footerHeight);ctx.fillStyle='#fff';ctx.font=`600 ${font}px system-ui`;ctx.fillText(`Photo Measure${state.demo?' · PRACTICE ILLUSTRATION':''}`,font,state.height+font*1.6);ctx.font=`${font*.82}px system-ui`;ctx.fillText(`Reference: ${isLength()?`${$('refDiagonal').value} ${$('refUnit').value} length (surface facing the camera)`:isDiagonal()?`${$('refDiagonal').value} ${$('refUnit').value} diagonal`:`${$('refWidth').value} × ${$('refHeight').value} ${$('refUnit').value}`}${isLength()?'':' · perspective corrected'}`,font,state.height+font*3);ctx.fillText('Estimates on one flat surface. Real-world accuracy unvalidated.',font,state.height+font*4.3);ctx.fillText('Camera distance and depth are not measured.',font,state.height+font*5.4);
    c.toBlob(blob=>{if(!blob){notice('The image could not be exported.');return;}if(window.parent!==window){const reader=new FileReader();reader.onload=()=>{window.parent.postMessage({type:'photo-measure.save-file',base64:String(reader.result).split(',')[1]},location.protocol==='file:'?'*':location.origin);notice('Annotated image prepared for saving.');};reader.readAsDataURL(blob);return;}const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='photo-measure-estimates.png';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);notice('Annotated image prepared. Your browser may open it or save it to Downloads.');},'image/png');
  });
  new ResizeObserver(layout).observe(viewport);
  if(window.parent!==window){document.body.classList.add('embedded');new ResizeObserver(()=>{window.parent.postMessage({type:'photo-measure.planar-height',height:Math.ceil(document.body.getBoundingClientRect().height)},location.protocol==='file:'?'*':location.origin);}).observe(document.body);}
  state.lengthPreset=isLength();showPreset();
  loadDemo();
})();
