// Regenerates the store screenshots from the web UI with its built-in examples.
// Needs puppeteer-core (npm i puppeteer-core@23.11.1, outside the repo) and Google Chrome.
// Start the app first: PHOTO_MEASURE_PORT=8093 node scripts/serve.mjs
// Writes out/ios (1290x2796, App Store 6.9in) and out/android (1242x2208, Play phone).
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
const CH='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const SPEC={
 ios:{W:1290,H:2796,cap:600,side:90,bottom:0},
 android:{W:1242,H:2208,cap:400,side:90,bottom:0},
};
const SCREENS=[
 {n:'1-home',mode:null,a:null,o:[0,0],t:'Measure with your camera',s:'Free. No account. Results stay on your phone.'},
 {n:'2-size',mode:null,a:'size',o:[218,213],t:'Size anything flat from one photo',s:'A sheet of paper sets the scale.'},
 {n:'3-floor',mode:'floor',ex:'floorExample',a:'floor',o:[222,205],t:'Heights and distances from a floor photo',s:'The phone records its height and tilt.'},
 {n:'4-box',mode:'box',ex:'boxExample',a:'box',o:[139,164],t:'Boxes and furniture in 3D',s:'Mark four corners for width, depth, height and volume.'},
 {n:'5-room',mode:'room',ex:'roomExample',a:'room',o:[172,150],t:'Room floor plans in minutes',s:'Area, perimeter and every wall.'},
];
const b=await puppeteer.launch({executablePath:CH,headless:'new',args:['--hide-scrollbars']});
for(const plat of ['ios','android']){
 const S=SPEC[plat],inner=S.W-2*S.side,scale=inner/430,vh=Math.floor((S.H-S.cap-S.side*0.6)/scale);
 fs.mkdirSync(`out/${plat}`,{recursive:true});
 for(const sc of SCREENS){
  const p=await b.newPage();
  await p.setViewport({width:430,height:vh,deviceScaleFactor:3,isMobile:true,hasTouch:true});
  await p.evaluateOnNewDocument(plat=>{try{localStorage.clear()}catch{}; if(plat==='ios'){window.webkit={messageHandlers:{photoMeasure:{postMessage(){}}}};}else{window.PhotoMeasureNative={capture(){},saveFile(){},sensorCamera:()=>true};}},plat);
  await p.goto('http://127.0.0.1:8093/',{waitUntil:'networkidle0'});
  if(sc.mode){await p.click(`button[data-mode="${sc.mode}"]`);await p.click('#'+sc.ex);}
  await new Promise(r=>setTimeout(r,700));
  await p.evaluate((a,o)=>window.scrollTo(0,a?document.querySelector(`#mode-${a} h2`).getBoundingClientRect().top+scrollY+o:0),sc.a,sc.o[plat==='ios'?0:1]);await new Promise(r=>setTimeout(r,300));
  const raw=await p.screenshot({encoding:'base64'});await p.close();
  fs.writeFileSync(`out/${plat}/raw-${sc.n}.png`,Buffer.from(raw,'base64'));
  const html=`<html><body style="margin:0;width:${S.W}px;height:${S.H}px;overflow:hidden;background:linear-gradient(180deg,#163b37 0%,#1d4d47 100%);font-family:-apple-system,system-ui,sans-serif;color:#fff">
<div style="height:${S.cap}px;display:flex;flex-direction:column;justify-content:center;padding:0 ${S.side}px;box-sizing:border-box">
<div style="font-size:${plat==='ios'?92:80}px;font-weight:700;line-height:1.08;letter-spacing:-1.5px">${sc.t}</div>
<div style="font-size:${plat==='ios'?46:40}px;margin-top:28px;color:#bfe3d9;line-height:1.25">${sc.s}</div></div>
<div style="margin:0 ${S.side}px;border-radius:56px 56px 0 0;overflow:hidden;box-shadow:0 30px 80px rgba(0,0,0,.45);border:10px solid #0d2623;border-bottom:none">
<img src="data:image/png;base64,${raw}" style="display:block;width:100%"></div></body></html>`;
  const q=await b.newPage();await q.setViewport({width:S.W,height:S.H,deviceScaleFactor:1});
  await q.setContent(html,{waitUntil:'load'});await q.screenshot({path:`out/${plat}/${sc.n}.png`});await q.close();
 }
}
await b.close();
