import {FaceLandmarker,FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const $=id=>document.getElementById(id);
const input=$("photo"),canvas=$("stage"),ctx=canvas.getContext("2d"),status=$("status"),placeholder=$("placeholder"),start=$("start-camera");
let image=null,model=null,stream=null,audioContext=null,analyser=null,micSource=null,raf=0,running=false,base=null,mouth=null,level=0;

const say=s=>status.textContent=s;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));

function drawBase(){
  const w=canvas.clientWidth||360,h=canvas.clientHeight||480,d=Math.min(devicePixelRatio||1,1.25);
  canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  const scale=Math.min(canvas.width/image.width,canvas.height/image.height);
  const dw=image.width*scale,dh=image.height*scale,x=(canvas.width-dw)/2,y=(canvas.height-dh)/2;
  base=document.createElement("canvas");base.width=canvas.width;base.height=canvas.height;
  const b=base.getContext("2d");b.fillStyle="#11131c";b.fillRect(0,0,base.width,base.height);b.drawImage(image,x,y,dw,dh);
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0);
  return {x,y,scale};
}

async function locateMouth(){
  say("A localizar a boca na fotografia…");
  const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  model=await FaceLandmarker.createFromOptions(vision,{
    baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"GPU"},
    runningMode:"IMAGE",numFaces:1
  }).catch(async()=>FaceLandmarker.createFromOptions(vision,{
    baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"CPU"},
    runningMode:"IMAGE",numFaces:1
  }));
  const points=model.detect(image).faceLandmarks?.[0];
  if(!points||points.length<292)throw Error("Não consegui localizar a boca. Escolhe uma fotografia frontal, nítida e com a boca visível.");
  const rect=drawBase(),point=i=>({x:rect.x+points[i].x*image.width*rect.scale,y:rect.y+points[i].y*image.height*rect.scale});
  const left=point(61),right=point(291),upper=point(13),lower=point(14);
  mouth={cx:(left.x+right.x)/2,cy:(upper.y+lower.y)/2,width:Math.hypot(right.x-left.x,right.y-left.y),tilt:Math.atan2(right.y-left.y,right.x-left.x)};
  if(mouth.width<8)throw Error("A boca ficou demasiado pequena. Escolhe uma fotografia mais aproximada.");
  model.close();model=null;
}

async function connectMicrophone(){
  if(!navigator.mediaDevices?.getUserMedia)throw Error("Abre esta página no Chrome através de HTTPS para usar o microfone.");
  stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false});
  audioContext=new (window.AudioContext||window.webkitAudioContext)();
  await audioContext.resume();
  analyser=audioContext.createAnalyser();analyser.fftSize=1024;analyser.smoothingTimeConstant=.68;
  micSource=audioContext.createMediaStreamSource(stream);micSource.connect(analyser);
}

function readVoice(){
  if(!analyser)return 0;
  const data=new Uint8Array(analyser.fftSize);analyser.getByteTimeDomainData(data);
  let sum=0;for(let i=0;i<data.length;i++){const v=(data[i]-128)/128;sum+=v*v;}
  const rms=Math.sqrt(sum/data.length);
  return clamp((rms-.012)/.105,0,1);
}

function drawTalkingMouth(amount){
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0);
  if(!mouth||amount<.055)return;
  const w=mouth.width*.72,h=mouth.width*(.035+.48*amount);
  ctx.save();ctx.translate(mouth.cx,mouth.cy+mouth.width*.045*amount);ctx.rotate(mouth.tilt);
  // A small dark opening grows only while the microphone hears the user's voice.
  const gradient=ctx.createLinearGradient(0,-h/2,0,h/2);
  gradient.addColorStop(0,"#2a090d");gradient.addColorStop(.55,"#080609");gradient.addColorStop(1,"#351015");
  ctx.fillStyle=gradient;ctx.beginPath();ctx.ellipse(0,0,w/2,h/2,0,0,Math.PI*2);ctx.fill();
  if(amount>.35){
    ctx.fillStyle="rgba(178,55,68,.72)";ctx.beginPath();ctx.ellipse(0,h*.29,w*.27,h*.12,0,0,Math.PI*2);ctx.fill();
  }
  ctx.restore();
}

function loop(){
  if(!running)return;
  const raw=readVoice();
  level+=(raw-level)*(raw>level?.48:.2);
  drawTalkingMouth(level);
  raf=requestAnimationFrame(loop);
}

function stop(){
  running=false;cancelAnimationFrame(raf);
  if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;
  if(audioContext){audioContext.close().catch(()=>{});audioContext=null;}
  analyser=null;micSource=null;level=0;
  if(base){ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0);}
  start.disabled=!image;start.textContent="② Ligar microfone";
}

input.addEventListener("change",()=>{
  const file=input.files?.[0];if(!file)return;
  stop();const url=URL.createObjectURL(file),img=new Image();
  img.onload=()=>{image=img;placeholder.hidden=true;mouth=null;drawBase();start.disabled=false;start.textContent="② Ligar microfone";say("Fotografia carregada. Liga o microfone para a fazer falar.");URL.revokeObjectURL(url);};
  img.onerror=()=>{say("Não foi possível abrir esta fotografia.");URL.revokeObjectURL(url);};img.src=url;
});

start.addEventListener("click",async()=>{
  if(!image){say("Adiciona primeiro uma fotografia.");return;}
  start.disabled=true;
  try{
    if(!mouth)await locateMouth();
    say("A pedir acesso ao microfone…");await connectMicrophone();
    running=true;start.textContent="Microfone ligado";say("Está pronto. Fala perto do telemóvel: a boca da fotografia abre com a tua voz e fecha quando paras.");loop();
  }catch(e){stop();say("Não foi possível iniciar: "+(e?.message||"verifica a permissão do microfone e a ligação à internet."));}
});
window.addEventListener("beforeunload",stop);
