const $=id=>document.getElementById(id);
const input=$("photo"),choose=$("choose-photo"),canvas=$("stage"),ctx=canvas.getContext("2d"),status=$("status"),placeholder=$("placeholder"),start=$("start-camera"),meter=$("voice-meter");
let image=null,stream=null,audioContext=null,analyser=null,raf=0,running=false,base=null,mouth=null,level=0,objectUrl=null;
const say=s=>status.textContent=s;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));

function sizeCanvas(){
  const box=canvas.getBoundingClientRect(),d=Math.min(window.devicePixelRatio||1,1.5);
  const w=Math.max(1,Math.round(box.width*d)),h=Math.max(1,Math.round(box.height*d));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
}
function drawBase(){
  if(!image)return;
  sizeCanvas();
  const scale=Math.min(canvas.width/image.width,canvas.height/image.height);
  const dw=image.width*scale,dh=image.height*scale,x=(canvas.width-dw)/2,y=(canvas.height-dh)/2;
  base=document.createElement("canvas");base.width=canvas.width;base.height=canvas.height;
  const b=base.getContext("2d");b.fillStyle="#11131c";b.fillRect(0,0,base.width,base.height);b.drawImage(image,x,y,dw,dh);
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0);
  return {x,y,scale};
}
function restorePhoto(){if(base){ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0);}}
async function locateMouth(){
  say("A preparar o reconhecimento do rosto…");
  const {FaceLandmarker,FilesetResolver}=await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
  const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  let detector;
  try{
    detector=await FaceLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"GPU"},runningMode:"IMAGE",numFaces:1});
  }catch(_){
    detector=await FaceLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"CPU"},runningMode:"IMAGE",numFaces:1});
  }
  try{
    const points=detector.detect(image).faceLandmarks?.[0];
    if(!points||points.length<292)throw Error("Não encontrei um rosto. Usa uma fotografia frontal, com o rosto inteiro visível.");
    const rect=drawBase(),p=i=>({x:rect.x+points[i].x*image.width*rect.scale,y:rect.y+points[i].y*image.height*rect.scale});
    const l=p(61),r=p(291),u=p(13),d=p(14);
    mouth={cx:(l.x+r.x)/2,cy:(u.y+d.y)/2,width:Math.hypot(r.x-l.x,r.y-l.y),tilt:Math.atan2(r.y-l.y,r.x-l.x)};
    if(mouth.width<8)throw Error("A fotografia está demasiado afastada. Escolhe uma imagem mais aproximada.");
  }finally{detector.close();}
}
async function connectMicrophone(){
  if(!window.isSecureContext)throw Error("Abre a aplicação pelo endereço HTTPS.");
  if(!navigator.mediaDevices?.getUserMedia)throw Error("Este navegador não permite acesso ao microfone. Usa o Chrome atualizado.");
  stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false});
  const Audio=window.AudioContext||window.webkitAudioContext;
  if(!Audio)throw Error("O navegador não suporta processamento de áudio.");
  audioContext=new Audio();await audioContext.resume();
  analyser=audioContext.createAnalyser();analyser.fftSize=1024;analyser.smoothingTimeConstant=.55;
  audioContext.createMediaStreamSource(stream).connect(analyser);
}
function readVoice(){
  if(!analyser)return 0;
  const data=new Float32Array(analyser.fftSize);analyser.getFloatTimeDomainData(data);
  let sum=0;for(const v of data)sum+=v*v;
  const rms=Math.sqrt(sum/data.length);
  // Sensitive enough for a phone microphone at normal speaking distance.
  return clamp((rms-.0025)/.028,0,1);
}
function drawTalkingMouth(amount){
  restorePhoto();if(meter)meter.style.width=(amount*100)+"%";
  if(!mouth||amount<.025)return;
  // Exaggerated opening makes it visibly react even on a small phone screen.
  const w=mouth.width*.82,h=mouth.width*(.035+.58*amount);
  ctx.save();ctx.translate(mouth.cx,mouth.cy+mouth.width*.035*amount);ctx.rotate(mouth.tilt);
  const g=ctx.createLinearGradient(0,-h/2,0,h/2);g.addColorStop(0,"#180408");g.addColorStop(.45,"#020103");g.addColorStop(1,"#5a1824");
  ctx.fillStyle=g;ctx.beginPath();ctx.ellipse(0,0,w/2,h/2,0,0,Math.PI*2);ctx.fill();
  ctx.strokeStyle="rgba(255,190,195,.75)";ctx.lineWidth=Math.max(1,mouth.width*.025);ctx.beginPath();ctx.ellipse(0,0,w/2,h/2,0,0,Math.PI*2);ctx.stroke();
  ctx.restore();
}
function loop(){if(!running)return;const raw=readVoice();level+=(raw-level)*(raw>level?.55:.22);drawTalkingMouth(level);raf=requestAnimationFrame(loop);}
function stop(){
  running=false;cancelAnimationFrame(raf);
  if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;
  if(audioContext){audioContext.close().catch(()=>{});audioContext=null;}
  analyser=null;level=0;if(meter)meter.style.width="0%";restorePhoto();
  start.disabled=!image;start.textContent="② Ligar microfone";
}
function loadPhoto(file){
  if(!file)return;
  if(!file.type.startsWith("image/")){say("Escolhe um ficheiro de imagem.");return;}
  if(file.size>20*1024*1024){say("A fotografia é muito grande. Escolhe uma imagem até 20 MB.");return;}
  stop();mouth=null;start.disabled=true;say("A abrir a fotografia…");
  if(objectUrl)URL.revokeObjectURL(objectUrl);
  objectUrl=URL.createObjectURL(file);
  const img=new Image();
  img.onload=()=>{
    image=img;placeholder.hidden=true;drawBase();start.disabled=false;
    say("Fotografia carregada. Agora liga o microfone.");URL.revokeObjectURL(objectUrl);objectUrl=null;
  };
  img.onerror=()=>{say("Não foi possível abrir esta imagem. Tenta outra fotografia.");URL.revokeObjectURL(objectUrl);objectUrl=null;};
  img.src=objectUrl;
}
choose.addEventListener("click",()=>input.click());
input.addEventListener("change",()=>{loadPhoto(input.files?.[0]);input.value="";});
start.addEventListener("click",async()=>{
  if(!image){say("Adiciona primeiro uma fotografia.");return;}
  start.disabled=true;
  try{
    if(!mouth)await locateMouth();
    say("A pedir autorização para usar o microfone…");await connectMicrophone();
    running=true;start.textContent="Microfone ligado";start.disabled=false;
    say("Pronto. Fala perto do telemóvel. A boca acompanha o volume da tua voz.");loop();
  }catch(e){stop();say("Falha: "+(e?.message||"Verifica a internet e as permissões do navegador."));}
});
window.addEventListener("resize",()=>{if(image){const old=mouth;drawBase();mouth=old;}});
window.addEventListener("pagehide",stop);
say("Adiciona uma fotografia para começar.");
