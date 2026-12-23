const $=id=>document.getElementById(id);
const canvas=$("stage"),ctx=canvas.getContext("2d"),input=$("photo"),mic=$("mic"),stopBtn=$("stop"),status=$("status"),placeholder=$("placeholder"),meter=$("meter"),save=$("save");
let photo=null,photoUrl=null,face=null,mouth=null,audio=null,stream=null,analyser=null,raf=0,level=0,base=null;
const say=t=>status.textContent=t,clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function canvasFit(img){
 const max=1400,s=Math.min(1,max/img.naturalWidth,max/img.naturalHeight);
 canvas.width=Math.round(img.naturalWidth*s);canvas.height=Math.round(img.naturalHeight*s);
 base=document.createElement("canvas");base.width=canvas.width;base.height=canvas.height;
 base.getContext("2d").drawImage(img,0,0,canvas.width,canvas.height);
 ctx.drawImage(base,0,0);
}
async function detectFace(img){
 const {FaceLandmarker,FilesetResolver}=await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
 const files=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
 let detector;
 const opts={baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"GPU"},runningMode:"IMAGE",numFaces:1};
 try{detector=await FaceLandmarker.createFromOptions(files,opts)}catch(e){opts.baseOptions.delegate="CPU";detector=await FaceLandmarker.createFromOptions(files,opts)}
 try{
  const pts=detector.detect(img).faceLandmarks?.[0];
  if(!pts)throw Error("Não encontrei um rosto nesta fotografia.");
  const p=i=>({x:pts[i].x*canvas.width,y:pts[i].y*canvas.height});
  const left=p(61),right=p(291),top=p(13),bottom=p(14);
  const center={x:(left.x+right.x)/2,y:(top.y+bottom.y)/2};
  const width=Math.hypot(right.x-left.x,right.y-left.y);
  if(width<12)throw Error("O rosto está muito pequeno. Escolhe uma fotografia mais aproximada.");
  mouth={...center,width,angle:Math.atan2(right.y-left.y,right.x-left.x),naturalGap:Math.max(2,Math.hypot(bottom.x-top.x,bottom.y-top.y))};
 }finally{detector.close()}
}
input.addEventListener("change",()=>{
 const file=input.files?.[0];
 if(!file)return;
 if(!file.type.startsWith("image/")){say("Escolhe um ficheiro de imagem.");return}
 if(photoUrl)URL.revokeObjectURL(photoUrl);
 photoUrl=URL.createObjectURL(file);
 say("A abrir a fotografia…");
 const img=new Image();
 img.onload=async()=>{
  photo=img;
  canvasFit(img);
  mouth=null;
  mic.disabled=true;
  save.disabled=false;
  placeholder.hidden=true;
  say("Fotografia carregada. A analisar o rosto…");
  try{
   await detectFace(img);
   mic.disabled=false;
   say("Fotografia pronta. Ativa o microfone e fala.");
  }catch(e){
   say((e.message||"Não foi possível reconhecer o rosto.")+" A fotografia continua carregada; tenta outra imagem com o rosto de frente.");
  }
 };
 img.onerror=()=>{placeholder.hidden=false;say("Não foi possível abrir esta fotografia. Escolhe outra imagem.")};
 img.src=photoUrl;
});
function draw(amount){
 if(!base||!mouth)return;
 ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0);
 // A single audio-reactive mouth opening, anchored to the detected lip center.
 const opening=mouth.width*(.025+amount*.30);
 const w=mouth.width*.58,h=Math.max(2,opening);
 ctx.save();ctx.translate(mouth.x,mouth.y);ctx.rotate(mouth.angle);
 // subtle lip-colored edge and dark inner mouth
 ctx.fillStyle="#7d3440";ctx.beginPath();ctx.ellipse(0,0,w*.54,h*.72,0,0,Math.PI*2);ctx.fill();
 ctx.fillStyle="#16070b";ctx.beginPath();ctx.ellipse(0,0,w*.48,Math.max(1,h*.52),0,0,Math.PI*2);ctx.fill();
 if(amount>.24){ctx.fillStyle="#f3d9d5";ctx.fillRect(-w*.32,-h*.48,w*.64,Math.max(1,h*.18))}
 ctx.restore();
}
async function startMic(){
 try{
  if(!navigator.mediaDevices?.getUserMedia)throw Error("Abre o site no Chrome através de HTTPS.");
  stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
  const AC=window.AudioContext||window.webkitAudioContext;audio=new AC();await audio.resume();
  analyser=audio.createAnalyser();analyser.fftSize=1024;analyser.smoothingTimeConstant=.68;
  audio.createMediaStreamSource(stream).connect(analyser);
  mic.disabled=true;stopBtn.disabled=false;say("Microfone ativo. Fala normalmente.");
  const data=new Float32Array(analyser.fftSize);
  const tick=()=>{
   if(!analyser)return;
   analyser.getFloatTimeDomainData(data);let sum=0;for(const x of data)sum+=x*x;
   const rms=Math.sqrt(sum/data.length),target=clamp((rms-.003)/.055,0,1);
   level+=(target-level)*(target>level?.62:.20);
   meter.style.width=(level*100)+"%";draw(level);raf=requestAnimationFrame(tick);
  };tick();
 }catch(e){say("Não foi possível ativar o microfone: "+(e.message||"verifica as permissões."));stopMic()}
}
function stopMic(){
 cancelAnimationFrame(raf);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;
 if(audio){audio.close().catch(()=>{});audio=null}analyser=null;level=0;meter.style.width="0%";
 if(base){ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0)}
 mic.disabled=!mouth;stopBtn.disabled=true;
}
mic.addEventListener("click",startMic);stopBtn.addEventListener("click",()=>{stopMic();say("Microfone desligado.")});
save.addEventListener("click",()=>canvas.toBlob(blob=>{if(!blob)return;const a=document.createElement("a"),u=URL.createObjectURL(blob);a.href=u;a.download="legram-expression.png";a.click();setTimeout(()=>URL.revokeObjectURL(u),2000)},"image/png"));
window.addEventListener("pagehide",stopMic);