const $=id=>document.getElementById(id);
const canvas=$("stage"),ctx=canvas.getContext("2d",{alpha:false}),input=$("photo"),video=$("camera");
const choose=$("choose-photo"),start=$("start-camera"),stopBtn=$("stop-camera"),status=$("status"),placeholder=$("placeholder"),badge=$("live-badge");
const saveBtn=$("save-image"),recordBtn=$("record"),quality=$("quality");
let photo=null,photoURL=null,photoPoints=null,photoBounds=null,baseCanvas=null,landmarker=null,stream=null,raf=0,lastTime=-1,recording=null,recordChunks=[],isRunning=false,triangles=[];
const say=s=>status.textContent=s;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function setCanvasSize(){
 const d=Number(quality.value),maxW=photo?.naturalWidth||960,maxH=photo?.naturalHeight||1280;
 const scale=Math.min(d,1920/maxW,1920/maxH);
 canvas.width=Math.max(1,Math.round(maxW*scale));canvas.height=Math.max(1,Math.round(maxH*scale));
}
function boundsOf(points){
 let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
 for(const p of points){
  if(!Number.isFinite(p.x)||!Number.isFinite(p.y))continue;
  minX=Math.min(minX,p.x);minY=Math.min(minY,p.y);
  maxX=Math.max(maxX,p.x);maxY=Math.max(maxY,p.y);
 }
 if(!Number.isFinite(minX))return {minX:0,minY:0,maxX:0,maxY:0,cx:0,cy:0,w:0,h:0};
 return {minX,minY,maxX,maxY,cx:(minX+maxX)/2,cy:(minY+maxY)/2,w:maxX-minX,h:maxY-minY};
}
function makeTriangles(connections,count){
 const adj=Array.from({length:count},()=>new Set());
 for(const c of connections||[]){adj[c.start].add(c.end);adj[c.end].add(c.start);}
 const out=[],seen=new Set();
 for(let a=0;a<count;a++)for(const b of adj[a])if(b>a){
  for(const c of adj[a])if(c>b&&adj[b].has(c)){
   const key=a+","+b+","+c;if(!seen.has(key)){seen.add(key);out.push([a,b,c]);}
  }
 }
 return out;
}
function mapPhotoPoints(points){
 const sx=canvas.width/photo.naturalWidth,sy=canvas.height/photo.naturalHeight;
 return points.map(p=>({x:p.x*photo.naturalWidth*sx,y:p.y*photo.naturalHeight*sy}));
}
async function loadVision(){
 if(landmarker)return;
 say("A carregar o motor de reconhecimento facial…");
 const {FilesetResolver,FaceLandmarker}=await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
 const files=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
 const opts={baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"GPU"},runningMode:"IMAGE",numFaces:1,minFaceDetectionConfidence:.55,minFacePresenceConfidence:.55,minTrackingConfidence:.55,outputFaceBlendshapes:true};
 try{landmarker=await FaceLandmarker.createFromOptions(files,opts);}
 catch(e){opts.baseOptions.delegate="CPU";landmarker=await FaceLandmarker.createFromOptions(files,opts);}
 triangles=makeTriangles(FaceLandmarker.FACE_LANDMARKS_TESSELATION,478);
 if(!triangles.length)throw Error("Não foi possível preparar a malha facial.");
}
function drawPhotoBase(){
 setCanvasSize();baseCanvas=document.createElement("canvas");baseCanvas.width=canvas.width;baseCanvas.height=canvas.height;
 const b=baseCanvas.getContext("2d");b.fillStyle="#11131c";b.fillRect(0,0,canvas.width,canvas.height);
 const scale=Math.min(canvas.width/photo.naturalWidth,canvas.height/photo.naturalHeight);
 const w=photo.naturalWidth*scale,h=photo.naturalHeight*scale;
 b.drawImage(photo,(canvas.width-w)/2,(canvas.height-h)/2,w,h);
 ctx.drawImage(baseCanvas,0,0);
}
function drawTriangle(src,dst){
 const [s0,s1,s2]=src,[d0,d1,d2]=dst;
 const den=s0.x*(s1.y-s2.y)+s1.x*(s2.y-s0.y)+s2.x*(s0.y-s1.y);
 if(Math.abs(den)<.001)return;
 const a=(d0.x*(s1.y-s2.y)+d1.x*(s2.y-s0.y)+d2.x*(s0.y-s1.y))/den;
 const c=(d0.y*(s1.y-s2.y)+d1.y*(s2.y-s0.y)+d2.y*(s0.y-s1.y))/den;
 const b=(d0.x*(s2.x-s1.x)+d1.x*(s0.x-s2.x)+d2.x*(s1.x-s0.x))/den;
 const d=(d0.y*(s2.x-s1.x)+d1.y*(s0.x-s2.x)+d2.y*(s1.x-s0.x))/den;
 const e=(d0.x*(s1.x*s2.y-s2.x*s1.y)+d1.x*(s2.x*s0.y-s0.x*s2.y)+d2.x*(s0.x*s1.y-s1.x*s0.y))/den;
 const f=(d0.y*(s1.x*s2.y-s2.x*s1.y)+d1.y*(s2.x*s0.y-s0.x*s2.y)+d2.y*(s0.x*s1.y-s1.x*s0.y))/den;
 ctx.save();ctx.beginPath();ctx.moveTo(d0.x,d0.y);ctx.lineTo(d1.x,d1.y);ctx.lineTo(d2.x,d2.y);ctx.closePath();ctx.clip();
 ctx.setTransform(a,c,b,d,e,f);ctx.drawImage(baseCanvas,0,0);ctx.restore();
}
function affineFromThree(src,dst){
 const [p0,p1,p2]=src,[q0,q1,q2]=dst;
 const den=p0.x*(p1.y-p2.y)+p1.x*(p2.y-p0.y)+p2.x*(p0.y-p1.y);
 if(Math.abs(den)<.001)return null;
 const solve=(v0,v1,v2)=>{
  const a=(v0*(p1.y-p2.y)+v1*(p2.y-p0.y)+v2*(p0.y-p1.y))/den;
  const b=(v0*(p2.x-p1.x)+v1*(p0.x-p2.x)+v2*(p1.x-p0.x))/den;
  const c=(v0*(p1.x*p2.y-p2.x*p1.y)+v1*(p2.x*p0.y-p0.x*p2.y)+v2*(p0.x*p1.y-p1.x*p0.y))/den;
  return [a,b,c];
 };
 const x=solve(q0.x,q1.x,q2.x),y=solve(q0.y,q1.y,q2.y);
 return [x[0],y[0],x[1],y[1],x[2],y[2]];
}
function eyeCenter(points,a,b){return {x:(points[a].x+points[b].x)/2,y:(points[a].y+points[b].y)/2};}
function renderFace(live){
 ctx.setTransform(1,0,0,1,0,0);ctx.drawImage(baseCanvas,0,0);
 if(!live||!photoPoints||!photoBounds)return;
 const liveBounds=boundsOf(live);
 if(liveBounds.w<.04||liveBounds.h<.04)return;
 const sx=photoBounds.w/liveBounds.w,sy=photoBounds.h/liveBounds.h;
 const dst=live.map(p=>({x:photoBounds.cx+(p.x-liveBounds.cx)*sx,y:photoBounds.cy+(p.y-liveBounds.cy)*sy}));
 const outline=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
 // Hide the untouched face underneath before moving the tracked facial surface.
 // Without this cleanup the original and transferred face are both visible (the double-face defect).
 const blurred=document.createElement("canvas");blurred.width=baseCanvas.width;blurred.height=baseCanvas.height;
 const bc=blurred.getContext("2d");bc.filter="blur(15px)";bc.drawImage(baseCanvas,0,0);bc.filter="none";
 ctx.save();ctx.beginPath();
 outline.forEach((idx,n)=>{const p=photoPoints[idx];if(n===0)ctx.moveTo(p.x,p.y);else ctx.lineTo(p.x,p.y);});
 ctx.closePath();ctx.clip();ctx.drawImage(blurred,0,0);ctx.restore();
 const matrix=affineFromThree(
  [eyeCenter(photoPoints,33,133),eyeCenter(photoPoints,362,263),photoPoints[152]],
  [eyeCenter(dst,33,133),eyeCenter(dst,362,263),dst[152]]
 );
 // Warp the entire face patch first, then refine it with the dense facial mesh.
 if(matrix){
  ctx.save();ctx.beginPath();
  outline.forEach((idx,n)=>{const p=dst[idx];if(n===0)ctx.moveTo(p.x,p.y);else ctx.lineTo(p.x,p.y);});
  ctx.closePath();ctx.clip();ctx.setTransform(...matrix);ctx.drawImage(baseCanvas,0,0);ctx.restore();
 }
 for(const tri of triangles){
  const src=tri.map(i=>photoPoints[i]),target=tri.map(i=>dst[i]);
  if(src.every(Boolean)&&target.every(Boolean))drawTriangle(src,target);
 }
}
async function preparePhoto(file){
 if(!file||!file.type.startsWith("image/"))return;
 if(file.size>25*1024*1024){say("Escolhe uma fotografia com menos de 25 MB.");return;}
 halt();if(photoURL)URL.revokeObjectURL(photoURL);photoURL=URL.createObjectURL(file);
 say("A carregar a fotografia e a localizar o rosto…");
 const img=new Image();
 img.onload=async()=>{
  photo=img;
  try{
   await loadVision();
   const result=landmarker.detect(photo),face=result.faceLandmarks?.[0];
   if(!face||face.length<468)throw Error("Não encontrei um rosto. Escolhe uma fotografia frontal, com o rosto inteiro visível.");
   drawPhotoBase();photoPoints=mapPhotoPoints(face);photoBounds=boundsOf(photoPoints);
   placeholder.hidden=true;start.disabled=false;saveBtn.disabled=false;recordBtn.disabled=false;
   renderFace(null);say("Fotografia pronta. Inicia a câmara para animar o rosto.");
  }catch(e){say("Não foi possível preparar a fotografia: "+(e.message||"tenta outra imagem."));}
 };
 img.onerror=()=>say("Não foi possível abrir esta fotografia.");
 img.src=photoURL;
}
async function startCamera(){
 if(!photo||!landmarker)return;
 start.disabled=true;say("A pedir autorização para a câmara…");
 try{
  stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:"user",width:{ideal:1280},height:{ideal:720},frameRate:{ideal:30,max:30}}});
  video.srcObject=stream;await video.play();
  await landmarker.setOptions({runningMode:"VIDEO"});
  isRunning=true;lastTime=-1;start.disabled=true;stopBtn.disabled=false;badge.hidden=false;
  say("Animação ativa. Move a cabeça e faz expressões diante da câmara.");loop();
 }catch(e){halt();start.disabled=false;say("Não foi possível iniciar a câmara: "+(e.message||"verifica a permissão do navegador."));}
}
function loop(){
 if(!isRunning)return;
 if(video.readyState>=2&&video.currentTime!==lastTime){
  lastTime=video.currentTime;
  try{
   const result=landmarker.detectForVideo(video,performance.now());
   renderFace(result.faceLandmarks?.[0]||null);
  }catch(e){say("O rastreamento foi interrompido: "+e.message);halt();return;}
 }
 raf=requestAnimationFrame(loop);
}
function halt(){
 isRunning=false;cancelAnimationFrame(raf);
 if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;
 stopBtn.disabled=true;start.disabled=!photo;badge.hidden=true;
 if(recording&&recording.state!=="inactive")recording.stop();
 if(baseCanvas){ctx.setTransform(1,0,0,1,0,0);ctx.drawImage(baseCanvas,0,0);}
}
function saveImage(){
 if(!photo)return;
 canvas.toBlob(blob=>{if(!blob)return;const a=document.createElement("a"),url=URL.createObjectURL(blob);a.href=url;a.download="legram-expression.png";a.click();setTimeout(()=>URL.revokeObjectURL(url),1500);},"image/png");
}
function toggleRecord(){
 if(recording?.state==="recording"){recording.stop();return;}
 if(!canvas.captureStream||!window.MediaRecorder){say("A gravação não é suportada neste navegador.");return;}
 const capture=canvas.captureStream(24);
 const mime=["video/webm;codecs=vp9","video/webm;codecs=vp8","video/webm"].find(t=>MediaRecorder.isTypeSupported(t));
 recording=new MediaRecorder(capture,mime?{mimeType:mime}:undefined);recordChunks=[];
 recording.ondataavailable=e=>{if(e.data.size)recordChunks.push(e.data);};
 recording.onstop=()=>{
  const blob=new Blob(recordChunks,{type:recording.mimeType||"video/webm"}),url=URL.createObjectURL(blob),a=document.createElement("a");
  a.href=url;a.download="legram-expression.webm";a.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
  capture.getTracks().forEach(t=>t.stop());recordBtn.textContent="Gravar vídeo";say("Vídeo guardado no teu dispositivo.");
 };
 recording.start();recordBtn.textContent="Terminar gravação";say("A gravar a animação. Toca em Terminar gravação para guardar o vídeo.");
}
choose.addEventListener("click",()=>input.click());
input.addEventListener("change",()=>{preparePhoto(input.files?.[0]);input.value="";});
start.addEventListener("click",startCamera);stopBtn.addEventListener("click",()=>{halt();say("Câmara desligada.");});
saveBtn.addEventListener("click",saveImage);recordBtn.addEventListener("click",toggleRecord);
quality.addEventListener("change",()=>{if(photo){drawPhotoBase();photoPoints=null;landmarker?.detect(photo).faceLandmarks?.[0]&&(photoPoints=mapPhotoPoints(landmarker.detect(photo).faceLandmarks[0]));photoBounds=photoPoints?boundsOf(photoPoints):null;renderFace(null);}});
window.addEventListener("pagehide",halt);
if(!navigator.mediaDevices?.getUserMedia)say("O navegador não disponibiliza câmara. Abre o site no Chrome atualizado.");
