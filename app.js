import {FaceLandmarker,FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const $=id=>document.getElementById(id);
const photoInput=$("photo"),canvas=$("stage"),ctx=canvas.getContext("2d"),video=$("camera");
const startBtn=$("start"),calibrateBtn=$("calibrate"),stopBtn=$("stop"),statusEl=$("status");
const placeholder=$("placeholder"),voiceMeter=$("voice-meter"),faceMeter=$("face-meter"),cameraState=$("camera-state");

let image=null,stream=null,landmarker=null,raf=0,running=false,lastVideoTime=-1;
let baseCanvas=null,photoLandmarks=null,smoothedOpen=0,lastFaceSeen=0;

function say(s){statusEl.textContent=s}
function sizeCanvas(){
  const w=canvas.clientWidth||360,h=canvas.clientHeight||480,dpr=Math.min(devicePixelRatio||1,1.5);
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
}
function drawPhoto(){
  if(!image)return;
  sizeCanvas();
  const w=canvas.width,h=canvas.height;
  const scale=Math.min(w/image.width,h/image.height);
  const dw=image.width*scale,dh=image.height*scale,ox=(w-dw)/2,oy=(h-dh)/2;
  baseCanvas=document.createElement("canvas");baseCanvas.width=w;baseCanvas.height=h;
  baseCanvas.getContext("2d").drawImage(image,ox,oy,dw,dh);
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,w,h);ctx.drawImage(baseCanvas,0,0);
}
function drawMouth(open){
  if(!baseCanvas||!photoLandmarks){return}
  const w=canvas.width,h=canvas.height;
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,w,h);ctx.drawImage(baseCanvas,0,0);
  // Só a região da boca recebe uma pequena abertura. A fotografia inteira permanece fixa.
  if(open<0.035)return;
  const ids=[61,291,0,17,13,14,78,308,80,310,81,311,82,312,87,317,88,318,95,324];
  const pts=ids.map(i=>photoLandmarks[i]).filter(Boolean);
  if(pts.length<6)return;
  const minX=Math.min(...pts.map(p=>p.x)),maxX=Math.max(...pts.map(p=>p.x));
  const minY=Math.min(...pts.map(p=>p.y)),maxY=Math.max(...pts.map(p=>p.y));
  const padX=(maxX-minX)*0.18,padY=(maxY-minY)*0.28;
  const x=Math.max(0,minX-padX),y=Math.max(0,minY-padY);
  const rw=Math.min(w-x,maxX-minX+padX*2),rh=Math.min(h-y,maxY-minY+padY*2);
  if(rw<2||rh<2)return;
  const upper=photoLandmarks[13]||{y:y+rh*.35};
  const amount=Math.min(.22,open*.22);
  const extra=rh*amount;
  ctx.save();
  ctx.beginPath();
  ctx.ellipse(x+rw/2,y+rh/2,rw*.52,rh*.58,0,0,Math.PI*2);ctx.clip();
  ctx.drawImage(baseCanvas,x,y,rw,rh,x,y,rw,rh+extra);
  ctx.restore();
}
async function loadModel(){
  if(landmarker)return;
  say("A preparar o reconhecimento da boca…");
  const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  landmarker=await FaceLandmarker.createFromOptions(vision,{
    baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"GPU"},
    runningMode:"IMAGE",numFaces:1,outputFaceBlendshapes:true
  });
}
async function detectPhotoMouth(){
  await landmarker.setOptions({runningMode:"IMAGE"});
  const result=landmarker.detect(image);
  if(!result.faceLandmarks?.length)throw new Error("Não encontrei a boca. Escolhe uma fotografia frontal, nítida e com a boca visível.");
  const l=result.faceLandmarks[0];
  const w=baseCanvas.width,h=baseCanvas.height;
  const scale=Math.min(w/image.width,h/image.height),dw=image.width*scale,dh=image.height*scale,ox=(w-dw)/2,oy=(h-dh)/2;
  photoLandmarks=l.map(p=>({x:ox+p.x*dw,y:oy+p.y*dh}));
  await landmarker.setOptions({runningMode:"VIDEO"});
}
photoInput.addEventListener("change",()=>{
  const file=photoInput.files?.[0];if(!file)return;
  if(running)stop();
  if(!file.type.startsWith("image/")){say("Escolhe uma imagem válida.");return}
  const url=URL.createObjectURL(file),img=new Image();
  img.onload=()=>{image=img;placeholder.hidden=true;drawPhoto();startBtn.disabled=false;photoLandmarks=null;say("Fotografia carregada. Liga a câmara para animar apenas a boca.");URL.revokeObjectURL(url)};
  img.onerror=()=>say("Não foi possível abrir a fotografia.");img.src=url;
});
window.addEventListener("resize",()=>{if(image){drawPhoto();if(landmarker&&running)detectPhotoMouth().catch(()=>{})}});
function getJawOpen(result){
  const categories=result.faceBlendshapes?.[0]?.categories||[];
  const jaw=categories.find(c=>c.categoryName==="jawOpen")?.score||0;
  const funnel=categories.find(c=>c.categoryName==="mouthFunnel")?.score||0;
  const pucker=categories.find(c=>c.categoryName==="mouthPucker")?.score||0;
  return Math.max(0,Math.min(1,jaw*.9+funnel*.18+pucker*.08));
}
function loop(){
  if(!running)return;
  const now=performance.now();
  if(video.readyState>=2&&video.currentTime!==lastVideoTime){
    lastVideoTime=video.currentTime;
    try{
      const result=landmarker.detectForVideo(video,now);
      if(result.faceLandmarks?.length){
        lastFaceSeen=now;
        const target=getJawOpen(result);
        smoothedOpen+=(target-smoothedOpen)*.42;
        drawMouth(smoothedOpen);
        faceMeter.style.width="100%";
        voiceMeter.style.width=Math.min(100,smoothedOpen*100)+"%";
      }else if(now-lastFaceSeen>250){
        smoothedOpen+=(0-smoothedOpen)*.4;
        drawMouth(smoothedOpen);
        faceMeter.style.width="0%";voiceMeter.style.width="0%";
      }
    }catch(e){console.warn(e)}
  }
  raf=requestAnimationFrame(loop);
}
startBtn.addEventListener("click",async()=>{
  if(!image)return;startBtn.disabled=true;
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw new Error("A câmara exige HTTPS e um navegador compatível.");
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:640},height:{ideal:480}},audio:false});
    video.srcObject=stream;await video.play();
    await loadModel();await detectPhotoMouth();
    running=true;cameraState.textContent="Ligada";calibrateBtn.disabled=false;stopBtn.disabled=false;
    say("Pronto. Fala para a boca da fotografia se mover; quando ficares em silêncio, ela volta a fechar. A fotografia não roda.");
    loop();
  }catch(e){console.error(e);say("Não foi possível iniciar: "+(e.message||e));stop();startBtn.disabled=false}
});
calibrateBtn.addEventListener("click",()=>{
  if(!running)return;
  smoothedOpen=0;drawMouth(0);
  say("Referência reiniciada. Fala normalmente diante da câmara.");
});
function stop(){
  running=false;cancelAnimationFrame(raf);if(stream)stream.getTracks().forEach(t=>t.stop());
  stream=null;video.srcObject=null;cameraState.textContent="Desligada";
  calibrateBtn.disabled=true;stopBtn.disabled=true;smoothedOpen=0;
  voiceMeter.style.width="0%";faceMeter.style.width="0%";if(baseCanvas){ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(baseCanvas,0,0)}
}
stopBtn.addEventListener("click",()=>{stop();say("Câmara desligada. A fotografia voltou ao estado original.");startBtn.disabled=!image});
window.addEventListener("beforeunload",stop);
