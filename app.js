import {FaceLandmarker,FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const $=id=>document.getElementById(id);
const input=$("photo"),canvas=$("stage"),ctx=canvas.getContext("2d"),video=$("camera");
const status=$("status"),placeholder=$("placeholder"),voiceMeter=$("voice-meter"),faceMeter=$("face-meter"),cameraState=$("camera-state");
let image=null,stream=null,landmarker=null,running=false,raf=0,lastTime=-1,base=null,photoMouth=null,openSmooth=0,lastSeen=0;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function say(s){if(status)status.textContent=s}
function size(){const w=canvas.clientWidth||360,h=canvas.clientHeight||480,d=Math.min(devicePixelRatio||1,1.5);canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)}
function paintBase(){size();const w=canvas.width,h=canvas.height,scale=Math.min(w/image.width,h/image.height),dw=image.width*scale,dh=image.height*scale,x=(w-dw)/2,y=(h-dh)/2;base=document.createElement("canvas");base.width=w;base.height=h;base.getContext("2d").drawImage(image,x,y,dw,dh);ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,w,h);ctx.drawImage(base,0,0)}
function pointAt(lm,id){return{x:lm[id].x*base.width,y:lm[id].y*base.height}}
function drawMouth(amount){
 if(!base||!photoMouth)return;
 ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0);
 const {left,right,upper,lower}=photoMouth,width=Math.hypot(right.x-left.x,right.y-left.y),cx=(left.x+right.x)/2,cy=(upper.y+lower.y)/2;
 const opening=clamp((amount-.045)/.65,0,1);if(opening<.025)return;
 const rx=width*.34,ry=Math.max(1,width*(.012+opening*.105));
 ctx.save();ctx.translate(cx,cy+ry*.10);ctx.rotate(Math.atan2(right.y-left.y,right.x-left.x));
 ctx.beginPath();ctx.ellipse(0,0,rx,ry,0,0,Math.PI*2);
 const g=ctx.createLinearGradient(0,-ry,0,ry);g.addColorStop(0,"#260d13");g.addColorStop(.55,"#10070a");g.addColorStop(1,"#3b1119");
 ctx.fillStyle=g;ctx.fill();ctx.lineWidth=Math.max(1,width*.025);ctx.strokeStyle="rgba(91,32,43,.8)";ctx.stroke();ctx.restore();
}
async function loadModel(){
 if(landmarker)return;say("A preparar o reconhecimento facial…");
 const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
 landmarker=await FaceLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",delegate:"GPU"},runningMode:"IMAGE",numFaces:1,outputFaceBlendshapes:true});
}
async function preparePhoto(){
 await landmarker.setOptions({runningMode:"IMAGE"});const r=landmarker.detect(image),lm=r.faceLandmarks?.[0];
 if(!lm)throw new Error("Não encontrei a boca na fotografia. Escolhe uma foto frontal e nítida.");
 const p=id=>pointAt(lm,id);photoMouth={left:p(61),right:p(291),upper:p(13),lower:p(14)};
 await landmarker.setOptions({runningMode:"VIDEO"});
}
function getOpening(result){const cats=result.faceBlendshapes?.[0]?.categories||[],val=n=>cats.find(c=>c.categoryName===n)?.score||0;return clamp(val("jawOpen")*.88+val("mouthFunnel")*.12-val("mouthClose")*.22,0,1)}
function loop(){
 if(!running)return;
 if(video.readyState>=2&&video.currentTime!==lastTime){lastTime=video.currentTime;try{const r=landmarker.detectForVideo(video,performance.now());if(r.faceLandmarks?.length){lastSeen=performance.now();const target=getOpening(r);openSmooth+=(target-openSmooth)*(target>openSmooth?.48:.28);drawMouth(openSmooth);if(faceMeter)faceMeter.style.width="100%";if(voiceMeter)voiceMeter.style.width=(openSmooth*100)+"%"}else if(performance.now()-lastSeen>300){openSmooth*=.65;drawMouth(openSmooth);if(faceMeter)faceMeter.style.width="0%";if(voiceMeter)voiceMeter.style.width="0%"}}catch(e){console.warn(e)}}
 raf=requestAnimationFrame(loop);
}
async function startAutomatically(){
 try{say("A pedir acesso à câmara…");if(!navigator.mediaDevices?.getUserMedia)throw new Error("Abre esta aplicação no Chrome com HTTPS para permitir a câmara.");
 stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:640},height:{ideal:480}},audio:false});video.srcObject=stream;await video.play();await loadModel();await preparePhoto();running=true;if(cameraState)cameraState.textContent="Ligada";say("Pronto. Fala diante da câmara: a boca da fotografia acompanha a abertura e fecha quando paras.");loop()
 }catch(e){say("Não foi possível iniciar automaticamente: "+(e.message||e));stop()}
}
function stop(){running=false;cancelAnimationFrame(raf);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;if(video)video.srcObject=null;if(cameraState)cameraState.textContent="Desligada";if(base){ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(base,0,0)}}
input.addEventListener("change",()=>{const file=input.files?.[0];if(!file)return;stop();if(!file.type.startsWith("image/")){say("Escolhe uma fotografia válida.");return}const url=URL.createObjectURL(file),img=new Image();img.onload=async()=>{image=img;if(placeholder)placeholder.hidden=true;paintBase();openSmooth=0;say("Fotografia carregada.");await startAutomatically();URL.revokeObjectURL(url)};img.onerror=()=>say("Não foi possível abrir a fotografia.");img.src=url});
window.addEventListener("resize",()=>{if(image){paintBase();if(running)preparePhoto().catch(e=>say(e.message))}});window.addEventListener("beforeunload",stop);