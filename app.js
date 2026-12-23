import {FaceLandmarker,FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
import {Delaunay} from "https://cdn.jsdelivr.net/npm/d3-delaunay@6/+esm";

const $=id=>document.getElementById(id);
const photoInput=$("photo"),canvas=$("stage"),ctx=canvas.getContext("2d"),video=$("camera");
const startBtn=$("start"),calibrateBtn=$("calibrate"),stopBtn=$("stop"),statusEl=$("status");
const placeholder=$("placeholder"),voiceMeter=$("voice-meter"),faceMeter=$("face-meter"),cameraState=$("camera-state");
const EYE_LEFT=33,EYE_RIGHT=263;
let image=null,stream=null,landmarker=null,audioContext=null,analyser=null,raf=0,running=false;
let voice=0,faceScore=0,lastVideoTime=-1,lastFaceTime=0;
let photoLandmarks=null,photoLandmarksRaw=null,triangles=null,baseCanvas=null;
let neutralLive=null,liveToPhoto=null,smoothedGlobal=null,smoothedFace=null;

function say(s){statusEl.textContent=s}
function sizeCanvas(){
  const w=canvas.clientWidth||640,h=canvas.clientHeight||480,dpr=Math.min(devicePixelRatio||1,1.5);
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
}
function makeBase(){
  sizeCanvas();
  const w=canvas.width,h=canvas.height,scale=Math.min(w/image.width,h/image.height);
  const dw=image.width*scale,dh=image.height*scale,ox=(w-dw)/2,oy=(h-dh)/2;
  baseCanvas=document.createElement("canvas");baseCanvas.width=w;baseCanvas.height=h;
  baseCanvas.getContext("2d").drawImage(image,ox,oy,dw,dh);
  photoLandmarks=photoLandmarksRaw.map(p=>({x:ox+p.x*dw,y:oy+p.y*dh}));
  triangles=Delaunay.from(photoLandmarks,p=>p.x,p=>p.y).triangles;
  drawStatic();
}
function drawStatic(){
  if(!baseCanvas)return;
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.drawImage(baseCanvas,0,0);
}
function similarity(srcA,srcB,dstA,dstB){
  const x=srcB.x-srcA.x,y=srcB.y-srcA.y,X=dstB.x-dstA.x,Y=dstB.y-dstA.y;
  const len=Math.hypot(x,y),dstLen=Math.hypot(X,Y);
  if(len<1e-4||dstLen<1e-4)return null;
  const scale=dstLen/len,angle=Math.atan2(Y,X)-Math.atan2(y,x);
  const a=Math.cos(angle)*scale,b=Math.sin(angle)*scale,c=-Math.sin(angle)*scale,d=Math.cos(angle)*scale;
  return {a,b,c,d,e:dstA.x-a*srcA.x-c*srcA.y,f:dstA.y-b*srcA.x-d*srcA.y};
}
function applyMatrix(m,p){return{x:m.a*p.x+m.c*p.y+m.e,y:m.b*p.x+m.d*p.y+m.f}}
function affine(s1,s2,s3,d1,d2,d3){
  const den=s1.x*(s2.y-s3.y)+s2.x*(s3.y-s1.y)+s3.x*(s1.y-s2.y);
  if(Math.abs(den)<1e-5)return null;
  return {
    a:(d1.x*(s2.y-s3.y)+d2.x*(s3.y-s1.y)+d3.x*(s1.y-s2.y))/den,
    c:(d1.x*(s3.x-s2.x)+d2.x*(s1.x-s3.x)+d3.x*(s2.x-s1.x))/den,
    e:(d1.x*(s2.x*s3.y-s3.x*s2.y)+d2.x*(s3.x*s1.y-s1.x*s3.y)+d3.x*(s1.x*s2.y-s2.x*s1.y))/den,
    b:(d1.y*(s2.y-s3.y)+d2.y*(s3.y-s1.y)+d3.y*(s1.y-s2.y))/den,
    d:(d1.y*(s3.x-s2.x)+d2.y*(s1.x-s3.x)+d3.y*(s2.x-s1.x))/den,
    f:(d1.y*(s2.x*s3.y-s3.x*s2.y)+d2.y*(s3.x*s1.y-s1.x*s3.y)+d3.y*(s1.x*s2.y-s2.x*s1.y))/den
  };
}
function convexHull(points){
  const center=points.reduce((a,p)=>({x:a.x+p.x/points.length,y:a.y+p.y/points.length}),{x:0,y:0});
  return [...points].sort((a,b)=>Math.atan2(a.y-center.y,a.x-center.x)-Math.atan2(b.y-center.y,b.x-center.x));
}
function drawAnimated(globalMatrix,facePoints){
  if(!baseCanvas||!globalMatrix||!triangles||!facePoints){drawStatic();return;}
  // A imagem completa move-se como uma única fotografia, não como uma camada facial solta.
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.setTransform(globalMatrix.a,globalMatrix.b,globalMatrix.c,globalMatrix.d,globalMatrix.e,globalMatrix.f);
  ctx.drawImage(baseCanvas,0,0);
  ctx.setTransform(1,0,0,1,0,0);
  // Retira a face original antes de a reconstruir: impede o efeito de rosto duplicado/fantasma.
  const hull=convexHull(facePoints);
  ctx.save();ctx.globalCompositeOperation="destination-out";ctx.beginPath();
  hull.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.closePath();ctx.fill();ctx.restore();
  // Reconstrói a mesma face com a malha deformada, ligada à fotografia inteira.
  for(let i=0;i<triangles.length;i+=3){
    const ia=triangles[i],ib=triangles[i+1],ic=triangles[i+2];
    const p1=photoLandmarks[ia],p2=photoLandmarks[ib],p3=photoLandmarks[ic];
    const q1=facePoints[ia],q2=facePoints[ib],q3=facePoints[ic];
    const m=affine(p1,p2,p3,q1,q2,q3);if(!m)continue;
    ctx.save();ctx.beginPath();ctx.moveTo(q1.x,q1.y);ctx.lineTo(q2.x,q2.y);ctx.lineTo(q3.x,q3.y);ctx.closePath();ctx.clip();
    ctx.setTransform(m.a,m.b,m.c,m.d,m.e,m.f);ctx.drawImage(baseCanvas,0,0);ctx.restore();
  }
}
function livePoints(lm){return lm.map(p=>({x:p.x*video.videoWidth,y:p.y*video.videoHeight}))}
function calibrate(live){
  const pA=photoLandmarks[EYE_LEFT],pB=photoLandmarks[EYE_RIGHT];
  const map=similarity(live[EYE_LEFT],live[EYE_RIGHT],pA,pB);if(!map)return false;
  neutralLive=live.map(p=>({...p}));liveToPhoto=map;
  smoothedGlobal=null;smoothedFace=photoLandmarks.map(p=>({...p}));
  say("Calibração concluída. Agora a fotografia inteira acompanha a cabeça e a malha acompanha as expressões.");
  return true;
}
async function ensureImageFace(){
  const r=landmarker.detect(image);
  if(!r.faceLandmarks?.length)throw new Error("Não encontrei um rosto na fotografia. Escolhe uma foto frontal, nítida e com o rosto inteiro.");
  photoLandmarksRaw=r.faceLandmarks[0].map(p=>({x:p.x,y:p.y}));makeBase();
}
photoInput.addEventListener("change",()=>{
  const file=photoInput.files?.[0];if(!file)return;if(running)stop();
  if(!file.type.startsWith("image/")){say("Escolhe uma imagem válida.");return}
  const url=URL.createObjectURL(file),img=new Image();
  img.onload=async()=>{
    image=img;placeholder.hidden=true;startBtn.disabled=false;neutralLive=null;liveToPhoto=null;
    try{
      if(landmarker){await landmarker.setOptions({runningMode:"IMAGE"});await ensureImageFace();await landmarker.setOptions({runningMode:"VIDEO"})}
      else{photoLandmarksRaw=null;sizeCanvas();say("Fotografia carregada. Liga a câmara para analisar o rosto.")}
      say("Fotografia carregada. Liga a câmara para continuar.");
    }catch(e){say(e.message);startBtn.disabled=true}
    URL.revokeObjectURL(url);
  };
  img.onerror=()=>say("Não foi possível abrir a fotografia.");img.src=url;
});
window.addEventListener("resize",()=>{
  if(image&&photoLandmarksRaw){makeBase();neutralLive=null;liveToPhoto=null}
  else if(image)sizeCanvas();
});
async function loadModel(){
  if(!landmarker){
    say("A preparar o MediaPipe Face Landmarker…");
    const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    landmarker=await FaceLandmarker.createFromOptions(vision,{
      baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"GPU"},
      runningMode:"IMAGE",numFaces:1,outputFaceBlendshapes:true,outputFacialTransformationMatrixes:true
    });
  }
  await landmarker.setOptions({runningMode:"IMAGE"});await ensureImageFace();await landmarker.setOptions({runningMode:"VIDEO"});
}
async function setupAudio(){
  audioContext=new(window.AudioContext||window.webkitAudioContext)();await audioContext.resume();
  const source=audioContext.createMediaStreamSource(stream);analyser=audioContext.createAnalyser();analyser.fftSize=1024;source.connect(analyser);
}
function readVoice(){
  if(!analyser)return 0;const data=new Uint8Array(analyser.fftSize);analyser.getByteTimeDomainData(data);
  let sum=0;for(const v of data){const n=(v-128)/128;sum+=n*n}return Math.sqrt(sum/data.length);
}
function loop(){
  if(!running)return;const now=performance.now();voice=readVoice();
  if(video.readyState>=2&&video.currentTime!==lastVideoTime){
    lastVideoTime=video.currentTime;
    try{
      const r=landmarker.detectForVideo(video,now),lm=r.faceLandmarks?.[0];faceScore=lm?1:0;
      if(lm){
        lastFaceTime=now;const live=livePoints(lm);
        if(!neutralLive)calibrate(live);
        if(liveToPhoto){
          const mapped=live.map(p=>applyMatrix(liveToPhoto,p));
          const targetGlobal=similarity(photoLandmarks[EYE_LEFT],photoLandmarks[EYE_RIGHT],mapped[EYE_LEFT],mapped[EYE_RIGHT]);
          if(targetGlobal){
            if(!smoothedGlobal)smoothedGlobal={...targetGlobal};
            else for(const k of ["a","b","c","d","e","f"])smoothedGlobal[k]+=(targetGlobal[k]-smoothedGlobal[k])*.32;
            if(!smoothedFace)smoothedFace=mapped.map(p=>({...p}));
            else for(let i=0;i<mapped.length;i++){smoothedFace[i].x+=(mapped[i].x-smoothedFace[i].x)*.38;smoothedFace[i].y+=(mapped[i].y-smoothedFace[i].y)*.38}
            drawAnimated(smoothedGlobal,smoothedFace);
          }
        }
      }else if(now-lastFaceTime>350){drawStatic();smoothedGlobal=null}
    }catch(e){console.warn(e)}
  }
  voiceMeter.style.width=Math.min(100,voice*300)+"%";faceMeter.style.width=faceScore*100+"%";
  raf=requestAnimationFrame(loop);
}
startBtn.addEventListener("click",async()=>{
  if(!image)return;startBtn.disabled=true;
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw new Error("O acesso à câmara exige HTTPS e um navegador compatível.");
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:640},height:{ideal:480}},audio:{echoCancellation:true,noiseSuppression:true}});
    video.srcObject=stream;await video.play();await setupAudio();await loadModel();
    running=true;cameraState.textContent="Ligada";calibrateBtn.disabled=false;stopBtn.disabled=false;
    say("Câmara e microfone ligados. Olha em frente e toca em Calibrar o meu rosto.");loop();
  }catch(e){console.error(e);say("Não foi possível iniciar: "+(e.message||e));stop();startBtn.disabled=false}
});
calibrateBtn.addEventListener("click",()=>{
  if(!running)return;const r=landmarker.detectForVideo(video,performance.now()),lm=r.faceLandmarks?.[0];
  if(!lm){say("Não encontrei o teu rosto. Aproxima-te e melhora a iluminação.");return}
  calibrate(livePoints(lm));
});
function stop(){
  running=false;cancelAnimationFrame(raf);if(stream)stream.getTracks().forEach(t=>t.stop());
  stream=null;video.srcObject=null;if(audioContext)audioContext.close().catch(()=>{});
  audioContext=null;analyser=null;cameraState.textContent="Desligada";calibrateBtn.disabled=true;stopBtn.disabled=true;
  voiceMeter.style.width="0%";faceMeter.style.width="0%";neutralLive=null;liveToPhoto=null;smoothedGlobal=null;smoothedFace=null;drawStatic();
}
stopBtn.addEventListener("click",()=>{stop();say("Câmara e microfone desligados.");startBtn.disabled=!image});
window.addEventListener("beforeunload",stop);
