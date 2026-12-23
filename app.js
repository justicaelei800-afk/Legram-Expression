import {FaceLandmarker,FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
import Delaunator from "https://cdn.jsdelivr.net/npm/delaunator@5.0.1/+esm";

const $=id=>document.getElementById(id);
const input=$("photo"),canvas=$("stage"),ctx=canvas.getContext("2d",{alpha:false}),video=$("camera"),status=$("status"),placeholder=$("placeholder"),start=$("start-camera");
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const say=s=>status.textContent=s;
let image=null,stream=null,model=null,raf=0,running=false,lastTime=-1,base=null,sourcePoints=[],triangles=[],neutral=null,smoothed=null,faceOval=new Set(),busy=false,lastDetect=0,frameCount=0,lastFpsAt=0,fps=0;

const OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
faceOval=new Set(OVAL);

function drawBase(){
  const w=canvas.clientWidth||360,h=canvas.clientHeight||480,d=Math.min(window.devicePixelRatio||1,1.25);
  canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  const scale=Math.min(canvas.width/image.width,canvas.height/image.height),dw=image.width*scale,dh=image.height*scale,x=(canvas.width-dw)/2,y=(canvas.height-dh)/2;
  base=document.createElement("canvas");base.width=canvas.width;base.height=canvas.height;
  const b=base.getContext("2d");b.fillStyle="#11131c";b.fillRect(0,0,base.width,base.height);b.drawImage(image,x,y,dw,dh);
  ctx.drawImage(base,0,0);return {x,y,dw,dh,scale};
}
async function createLandmarker(){
  say("A carregar o motor de expressões faciais…");
  const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  const common={runningMode:"IMAGE",numFaces:1,outputFaceBlendshapes:false};
  try{return await FaceLandmarker.createFromOptions(vision,{...common,baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"GPU"}})}
  catch(gpuError){
    say("A preparar modo compatível com este telemóvel…");
    return await FaceLandmarker.createFromOptions(vision,{...common,baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"CPU"}});
  }
}
function eyeFrame(points){
  const a=points[33],b=points[263],cx=(a.x+b.x)/2,cy=(a.y+b.y)/2,dx=b.x-a.x,dy=b.y-a.y,len=Math.hypot(dx,dy)||1;
  return {cx,cy,ux:dx/len,uy:dy/len,vx:-dy/len,vy:dx/len,len};
}
function localPoint(p,f){const x=p.x-f.cx,y=p.y-f.cy;return {x:x*f.ux+y*f.uy,y:x*f.vx+y*f.vy};}
function preparePhotoMesh(){
  const found=model.detect(image).faceLandmarks?.[0];
  if(!found||found.length<468)throw Error("Não consegui reconhecer o rosto. Escolhe uma fotografia frontal, nítida e com o rosto visível.");
  const rect=drawBase();
  sourcePoints=found.map(p=>({x:rect.x+p.x*image.width*rect.scale,y:rect.y+p.y*image.height*rect.scale}));
  const flat=[];sourcePoints.forEach(p=>flat.push(p.x,p.y));
  triangles=Delaunator.from(sourcePoints,p=>p.x,p=>p.y).triangles;
  if(!triangles||triangles.length<300)throw Error("Não foi possível construir a malha facial desta fotografia.");
  $("face-meter").style.width="0%";$("voice-meter").style.width="0%";
}
function affine(s0,s1,s2,d0,d1,d2){
  const x0=s0.x,y0=s0.y,x1=s1.x,y1=s1.y,x2=s2.x,y2=s2.y;
  const den=x0*(y1-y2)+x1*(y2-y0)+x2*(y0-y1);if(Math.abs(den)<.001)return null;
  const calc=(v0,v1,v2)=>[
    (v0*(y1-y2)+v1*(y2-y0)+v2*(y0-y1))/den,
    (v0*(x2-x1)+v1*(x0-x2)+v2*(x1-x0))/den,
    (v0*(x1*y2-x2*y1)+v1*(x2*y0-x0*y2)+v2*(x0*y1-x1*y0))/den
  ];
  const [a,c,e]=calc(d0.x,d1.x,d2.x),[b,d,f]=calc(d0.y,d1.y,d2.y);
  return {a,b,c,d,e,f};
}
function drawWarp(live){
  if(!neutral||!live||live.length<468)return;
  const liveFrame=eyeFrame(live),photoFrame=eyeFrame(sourcePoints.map(p=>({x:p.x,y:p.y})));
  const ratio=photoFrame.len/liveFrame.len;
  let movement=0,movingPoints=0;
  for(let i=0;i<live.length;i++){if(faceOval.has(i))continue;const now=localPoint(live[i],liveFrame),rest=neutral.local[i];movement+=Math.hypot(now.x-rest.x,now.y-rest.y);movingPoints++;}
  $("voice-meter").style.width=(clamp((movement/Math.max(1,movingPoints))*ratio/7,0,1)*100)+"%";
  const targets=sourcePoints.map((src,i)=>{
    const now=localPoint(live[i],liveFrame),rest=neutral.local[i];
    let dx=(now.x-rest.x)*ratio,dy=(now.y-rest.y)*ratio;
    if(faceOval.has(i)){dx=0;dy=0;}
    const target={x:src.x+dx*photoFrame.ux+dy*photoFrame.vx,y:src.y+dx*photoFrame.uy+dy*photoFrame.vy};
    const old=smoothed[i];if(old){old.x+=(target.x-old.x)*.52;old.y+=(target.y-old.y)*.52;return old;}
    return {x:target.x,y:target.y};
  });
  smoothed=targets;
  ctx.drawImage(base,0,0);
  for(let k=0;k<triangles.length;k+=3){
    const ia=triangles[k],ib=triangles[k+1],ic=triangles[k+2],s0=sourcePoints[ia],s1=sourcePoints[ib],s2=sourcePoints[ic],d0=targets[ia],d1=targets[ib],d2=targets[ic];
    const m=affine(s0,s1,s2,d0,d1,d2);if(!m)continue;
    ctx.save();ctx.beginPath();ctx.moveTo(d0.x,d0.y);ctx.lineTo(d1.x,d1.y);ctx.lineTo(d2.x,d2.y);ctx.closePath();ctx.clip();
    ctx.setTransform(m.a,m.b,m.c,m.d,m.e,m.f);
    const minX=Math.max(0,Math.min(s0.x,s1.x,s2.x)-2),minY=Math.max(0,Math.min(s0.y,s1.y,s2.y)-2);
    const maxX=Math.min(base.width,Math.max(s0.x,s1.x,s2.x)+2),maxY=Math.min(base.height,Math.max(s0.y,s1.y,s2.y)+2);
    ctx.drawImage(base,minX,minY,maxX-minX,maxY-minY,minX,minY,maxX-minX,maxY-minY);
    ctx.restore();
  }
}
function loop(){
  if(!running||busy)return;
  raf=requestAnimationFrame(loop);
  if(video.readyState<2||video.currentTime===lastTime||performance.now()-lastDetect<55)return;
  lastTime=video.currentTime;lastDetect=performance.now();busy=true;
  try{
    const result=model.detectForVideo(video,performance.now()),live=result.faceLandmarks?.[0];
    if(live){
      if(!neutral){
        const f=eyeFrame(live);neutral={local:live.map(p=>localPoint(p,f))};smoothed=sourcePoints.map(p=>({...p}));
        say("Rosto reconhecido. Agora fala, sorri, pisca e mexe o rosto.");
      }
      drawWarp(live);$("face-meter").style.width="100%";
    }else{
      $("face-meter").style.width="0%";ctx.drawImage(base,0,0);
    }
    frameCount++;const now=performance.now();if(now-lastFpsAt>1000){fps=frameCount;frameCount=0;lastFpsAt=now;}
  }catch(e){say("Erro no acompanhamento facial: "+e.message);stopCamera();}
  finally{busy=false;}
}
function stopCamera(){
  running=false;cancelAnimationFrame(raf);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;
  if(model){model.close();model=null;}
  start.disabled=!image;start.textContent="② Ligar câmara";
}
async function startCamera(){
  if(!image){say("Adiciona primeiro uma fotografia.");return;}
  if(!navigator.mediaDevices?.getUserMedia){say("Abre o site no Chrome através de HTTPS para usar a câmara.");return;}
  start.disabled=true;
  try{
    say("A pedir autorização para a câmara…");
    stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:"user"},width:{ideal:480},height:{ideal:360},frameRate:{ideal:20,max:24}}});
    video.srcObject=stream;await video.play();
    model=await createLandmarker();preparePhotoMesh();
    await model.setOptions({runningMode:"VIDEO"});neutral=null;smoothed=null;lastTime=-1;lastDetect=0;running=true;
    start.textContent="Câmara ligada";say("A detetar o teu rosto…");loop();
  }catch(e){
    stopCamera();say("Não foi possível iniciar: "+(e?.message||"verifica a permissão da câmara e a ligação à internet."));start.disabled=false;
  }
}
input.addEventListener("change",()=>{
  const f=input.files?.[0];if(!f)return;
  stopCamera();const url=URL.createObjectURL(f),img=new Image();
  img.onload=()=>{image=img;placeholder.hidden=true;drawBase();start.disabled=false;start.textContent="② Ligar câmara";say("Fotografia carregada. Agora liga a câmara.");URL.revokeObjectURL(url);};
  img.onerror=()=>{say("Não foi possível abrir esta fotografia.");URL.revokeObjectURL(url);};img.src=url;
});
start.addEventListener("click",startCamera);
window.addEventListener("beforeunload",stopCamera);
