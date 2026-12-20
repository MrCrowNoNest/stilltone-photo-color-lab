/* Zhang et al. ECCV 2016 colorizer — browser ONNX inference.
 * Upstream architecture/weights: richzhang/colorization (BSD-2-Clause).
 * ONNX conversion: clibdev/colorization release 1.0.0.
 * The selected photograph remains in the browser.
 */
(()=>{"use strict";
const MODEL_URL="./colorization-eccv-16.onnx";
const ORT_VERSION="1.20.1",ORT_URL="https://cdn.jsdelivr.net/npm/onnxruntime-web@"+ORT_VERSION+"/dist/ort.min.js",WASM_URL="https://cdn.jsdelivr.net/npm/onnxruntime-web@"+ORT_VERSION+"/dist/";
const SIDE=256;
let ortPromise=null,sessionPromise=null;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function loadOrt(){if(window.ort)return Promise.resolve(window.ort);if(!ortPromise)ortPromise=new Promise((resolve,reject)=>{const s=document.createElement("script");s.src=ORT_URL;s.onload=()=>window.ort?resolve(window.ort):reject(Error("ONNX Runtime did not initialize"));s.onerror=()=>reject(Error("Could not load ONNX Runtime"));document.head.appendChild(s)});return ortPromise}
async function getSession(status){
 if(!sessionPromise)sessionPromise=(async()=>{
  const ort=await loadOrt();ort.env.wasm.wasmPaths=WASM_URL;ort.env.wasm.numThreads=1;
  status?.("Downloading Zhang ECCV16 model (about 129 MB)…");
  const response=await fetch(MODEL_URL);if(!response.ok)throw Error("Model download failed ("+response.status+").");
  const total=Number(response.headers.get("content-length"))||128964624;let bytes;
  if(response.body?.getReader){const reader=response.body.getReader(),chunks=[];let loaded=0;while(true){const part=await reader.read();if(part.done)break;chunks.push(part.value);loaded+=part.value.length;status?.("Downloading Zhang model… "+Math.round(loaded/total*100)+"%")}bytes=new Uint8Array(loaded);let off=0;for(const chunk of chunks){bytes.set(chunk,off);off+=chunk.length}}
  else bytes=new Uint8Array(await response.arrayBuffer());
  status?.("Loading Zhang model into browser memory…");
  const sess=await ort.InferenceSession.create(bytes,{executionProviders:["wasm"],graphOptimizationLevel:"basic"});
  if(!sess.inputNames.includes("input")||!sess.outputNames.includes("output"))throw Error("Unexpected Zhang ONNX input/output names.");
  return sess;
 })().catch(err=>{sessionPromise=null;throw err});
 return sessionPromise;
}
function rgbToLab(r8,g8,b8){
 let r=r8/255,g=g8/255,b=b8/255;
 r=r<=.04045?r/12.92:Math.pow((r+.055)/1.055,2.4);
 g=g<=.04045?g/12.92:Math.pow((g+.055)/1.055,2.4);
 b=b<=.04045?b/12.92:Math.pow((b+.055)/1.055,2.4);
 const x=(r*.4124564+g*.3575761+b*.1804375)/.95047,y=r*.2126729+g*.7151522+b*.072175,z=(r*.0193339+g*.119192+b*.9503041)/1.08883;
 const f=t=>t>216/24389?Math.cbrt(t):t/(3*Math.pow(6/29,2))+4/29;
 const fx=f(x),fy=f(y),fz=f(z);return [116*fy-16,500*(fx-fy),200*(fy-fz)];
}
function labToRgb(L,a,b){
 const fy=(L+16)/116,fx=fy+a/500,fz=fy-b/200,inv=t=>t>6/29?t*t*t:3*Math.pow(6/29,2)*(t-4/29);
 const x=.95047*inv(fx),y=inv(fy),z=1.08883*inv(fz);
 return [3.24048134*x-1.53715152*y-.49853633*z,-.96925495*x+1.87599*y+.04155593*z,.05564664*x-.20404134*y+1.05731107*z];
}
function sample(data,plane,x,y,ch){x=clamp(x,0,SIDE-1);y=clamp(y,0,SIDE-1);const x0=x|0,y0=y|0,x1=Math.min(SIDE-1,x0+1),y1=Math.min(SIDE-1,y0+1),fx=x-x0,fy=y-y0,base=ch*plane;const a=data[base+y0*SIDE+x0]*(1-fx)+data[base+y0*SIDE+x1]*fx,b=data[base+y1*SIDE+x0]*(1-fx)+data[base+y1*SIDE+x1]*fx;return a*(1-fy)+b*fy}
function measure(data){let min=Infinity,max=-Infinity,sum=0,sq=0;for(let i=0;i<data.length;i++){const v=data[i];min=Math.min(min,v);max=Math.max(max,v);sum+=v;sq+=v*v}const mean=sum/data.length;return {min:+min.toFixed(2),max:+max.toFixed(2),mean:+mean.toFixed(2),sd:+Math.sqrt(Math.max(0,sq/data.length-mean*mean)).toFixed(2)}}
async function colorize(source,status){
 const sess=await getSession(status),w=source.naturalWidth||source.width,h=source.naturalHeight||source.height;
 if(!w||!h)throw Error("Image dimensions unavailable");if(w*h>12000000)throw Error("Please resize to 12 megapixels or less.");
 const inputCanvas=document.createElement("canvas");inputCanvas.width=inputCanvas.height=SIDE;
 const ictx=inputCanvas.getContext("2d",{willReadFrequently:true});ictx.drawImage(source,0,0,SIDE,SIDE);
 const px=ictx.getImageData(0,0,SIDE,SIDE).data,L=new Float32Array(SIDE*SIDE);
 for(let i=0;i<L.length;i++)L[i]=rgbToLab(px[i*4],px[i*4+1],px[i*4+2])[0];
 status?.("Predicting color with Zhang ECCV16…");
 const tensor=new window.ort.Tensor("float32",L,[1,1,SIDE,SIDE]);
 const result=await sess.run({input:tensor}),out=result.output;
 if(!out?.data||out.data.length!==2*SIDE*SIDE)throw Error("Unexpected Zhang model output tensor.");
 const ab=out.data,plane=SIDE*SIDE;
 // Partially neutralize ECCV16's frame-wide warm bias, then gently expand local chroma.
 const rawA=ab.subarray(0,plane),rawB=ab.subarray(plane);
 const rawStats={a:measure(rawA),b:measure(rawB)};
 const biasA=rawStats.a.mean,biasB=rawStats.b.mean;
 const BALANCE=0.75,CHROMA=1.25;
 const correctedA=new Float32Array(plane),correctedB=new Float32Array(plane);
 for(let i=0;i<plane;i++){correctedA[i]=(rawA[i]-biasA*BALANCE)*CHROMA;correctedB[i]=(rawB[i]-biasB*BALANCE)*CHROMA;}
 const correctedStats={a:measure(correctedA),b:measure(correctedB)};
 const full=document.createElement("canvas");full.width=w;full.height=h;
 const ctx=full.getContext("2d",{willReadFrequently:true});ctx.drawImage(source,0,0,w,h);
 const image=ctx.getImageData(0,0,w,h),d=image.data;
 for(let y=0;y<h;y++){
  const sy=(y+.5)*SIDE/h-.5;
  for(let x=0;x<w;x++){
   const sx=(x+.5)*SIDE/w-.5,i=(y*w+x)*4,Lfull=rgbToLab(d[i],d[i+1],d[i+2])[0];
   const a=sample(correctedA,plane,sx,sy,0),b=sample(correctedB,plane,sx,sy,0),rgb=labToRgb(Lfull,a,b);
   for(let k=0;k<3;k++){const v=clamp(rgb[k],0,1),enc=v<=.0031308?12.92*v:1.055*Math.pow(v,1/2.4)-.055;d[i+k]=Math.round(255*clamp(enc,0,1))}
  }
  if(y%32===31){status?.("Rebuilding full-resolution photo… "+Math.round((y+1)/h*100)+"%");await new Promise(requestAnimationFrame)}
 }
 ctx.putImageData(image,0,0);
 full.zhangStats={a:rawStats.a,b:rawStats.b,corrected:correctedStats,correction:{globalBiasRemoval:BALANCE,chromaBoost:CHROMA,biasA:+biasA.toFixed(2),biasB:+biasB.toFixed(2)},inputName:sess.inputNames[0],outputName:sess.outputNames[0],outputShape:out.dims};
 return full;
}
window.StilltoneZhang={colorize};
})();