/* Stilltone DDColor browser inference.
 * Model: edgetools/ddcolor, Apache-2.0; upstream piddnad/DDColor.
 * Runs locally in the browser through ONNX Runtime Web (WASM).
 */
(() => {
  const MODEL_URL = "https://huggingface.co/edgetools/ddcolor/resolve/main/ddcolor-tiny-fp16.onnx";
  const ORT_VERSION = "1.20.1";
  const ORT_SCRIPT = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.min.js`;
  const ORT_WASM = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  let ortPromise, sessionPromise;

  function loadOrt() {
    if (window.ort) return Promise.resolve(window.ort);
    if (!ortPromise) ortPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = ORT_SCRIPT;
      script.onload = () => { if (window.ort) resolve(window.ort); else reject(new Error("ONNX Runtime did not initialize.")); };
      script.onerror = () => reject(new Error("Could not load ONNX Runtime. Check your internet connection and refresh."));
      document.head.appendChild(script);
    });
    return ortPromise;
  }
  async function getSession(onStatus) {
    if (!sessionPromise) sessionPromise = (async () => {
      const ort = await loadOrt();
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1;
      onStatus?.("Downloading DDColor model (about 130 MB)…");
      const response = await fetch(MODEL_URL);
      if (!response.ok) throw new Error("Model download failed (" + response.status + ").");
      const total = Number(response.headers.get("content-length")) || 0;
      let bytes, loaded = 0;
      if (response.body && response.body.getReader) {
        const reader = response.body.getReader(), chunks = [];
        while (true) {
          const part = await reader.read();
          if (part.done) break;
          chunks.push(part.value); loaded += part.value.length;
          if (total) onStatus?.("Downloading DDColor model… " + Math.round(loaded / total * 100) + "%");
        }
        bytes = new Uint8Array(loaded);
        let offset = 0;
        for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
      } else bytes = new Uint8Array(await response.arrayBuffer());
      onStatus?.("Loading DDColor into browser memory…");
      return await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "basic" });
    })().catch(err => { sessionPromise = null; throw err; });
    return sessionPromise;
  }

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  function rgbToLab(r8, g8, b8) {
    let r=r8/255, g=g8/255, b=b8/255;
    r=r<=0.04045?r/12.92:Math.pow((r+0.055)/1.055,2.4);
    g=g<=0.04045?g/12.92:Math.pow((g+0.055)/1.055,2.4);
    b=b<=0.04045?b/12.92:Math.pow((b+0.055)/1.055,2.4);
    const x=(r*0.4124564+g*0.3575761+b*0.1804375)/0.95047;
    const y=(r*0.2126729+g*0.7151522+b*0.0721750);
    const z=(r*0.0193339+g*0.1191920+b*0.9503041)/1.08883;
    const f=t=>t>0.008856451679?Math.cbrt(t):7.787037037*t+16/116;
    const fx=f(x), fy=f(y), fz=f(z);
    return [116*fy-16,500*(fx-fy),200*(fy-fz)];
  }
  function labToRgb(L, a, b) {
    const fy=(L+16)/116, fx=fy+a/500, fz=fy-b/200;
    const inv=t=>{const t3=t*t*t;return t3>0.008856451679?t3:(t-16/116)/7.787037037;};
    const x=0.95047*inv(fx), y=inv(fy), z=1.08883*inv(fz);
    let r=x*3.2404542+y*-1.5371385+z*-0.4985314;
    let g=x*-0.9692660+y*1.8760108+z*0.0415560;
    let bl=x*0.0556434+y*-0.2040259+z*1.0572252;
    const enc=t=>255*clamp(t<=0.0031308?12.92*t:1.055*Math.pow(Math.max(0,t),1/2.4)-0.055,0,1);
    return [enc(r),enc(g),enc(bl)];
  }

  async function colorize(source, onStatus) {
    const session = await getSession(onStatus);
    const side = 512, small = document.createElement("canvas");
    small.width = side; small.height = side;
    const sctx = small.getContext("2d", { willReadFrequently: true });
    sctx.drawImage(source, 0, 0, side, side);
    const smallData = sctx.getImageData(0,0,side,side).data;
    const input = new Float32Array(3*side*side);
    let inMin=Infinity,inMax=-Infinity,inSum=0,inChannelMismatch=0;
    for (let i=0,p=0;i<side*side;i++) {
      const lab=rgbToLab(smallData[i*4],smallData[i*4+1],smallData[i*4+2]);
      const gray=labToRgb(lab[0],0,0);
      const rr=gray[0]/255, gg=gray[1]/255, bb=gray[2]/255;
      input[p++]=rr; input[p++]=gg; input[p++]=bb;
      inMin=Math.min(inMin,rr,gg,bb); inMax=Math.max(inMax,rr,gg,bb);
      inSum+=rr+gg+bb; inChannelMismatch=Math.max(inChannelMismatch,Math.abs(rr-gg),Math.abs(gg-bb));
    }
    const inputStats={min:inMin,max:inMax,mean:inSum/(3*side*side),channelMismatch:inChannelMismatch};
    // Convert interleaved RGB to the model's NCHW tensor layout.
    const chw = new Float32Array(input.length), plane=side*side;
    for(let i=0;i<plane;i++){chw[i]=input[i*3];chw[plane+i]=input[i*3+1];chw[2*plane+i]=input[i*3+2];}
    onStatus?.("Analyzing image and predicting colors…");
    const ort=window.ort, inputName=session.inputNames[0], outputName=session.outputNames[0];
    if (!inputName || !outputName) throw new Error("The downloaded model has no usable input/output tensors.");
    const feeds={}; feeds[inputName]=new ort.Tensor("float32",chw,[1,3,side,side]);
    onStatus?.("Running DDColor inference. This can take a little while on a laptop…");
    const result=await session.run(feeds);
    const tensor=result[outputName];
    if (!tensor || !tensor.data || tensor.data.length !== 2*plane) {
      throw new Error("Unexpected DDColor output. Expected 2 × 512 × 512 color channels.");
    }
    const ab=tensor.data;
    let aMin=Infinity,aMax=-Infinity,bMin=Infinity,bMax=-Infinity,aAbs=0,bAbs=0,aSum=0,bSum=0,aSq=0,bSq=0,aOut=0,bOut=0;
    for(let i=0;i<plane;i++){
      const av=ab[i],bv=ab[plane+i];
      if(av<aMin)aMin=av;if(av>aMax)aMax=av;
      if(bv<bMin)bMin=bv;if(bv>bMax)bMax=bv;
      aAbs+=Math.abs(av);bAbs+=Math.abs(bv);aSum+=av;bSum+=bv;aSq+=av*av;bSq+=bv*bv;
      if(Math.abs(av)>127)aOut++;if(Math.abs(bv)>127)bOut++;
    }
    const stats={aMin,aMax,bMin,bMax,aMeanAbs:aAbs/plane,bMeanAbs:bAbs/plane,aMean:aSum/plane,bMean:bSum/plane,aStd:Math.sqrt(Math.max(0,aSq/plane-(aSum/plane)**2)),bStd:Math.sqrt(Math.max(0,bSq/plane-(bSum/plane)**2)),aOut,bOut,inputStats,dims:(tensor.dims||[]).join("×")};
    onStatus?.("DDColor ("+stats.dims+"): input "+inputStats.min.toFixed(3)+"…"+inputStats.max.toFixed(3)+" mean "+inputStats.mean.toFixed(3)+" grayΔ "+inputStats.channelMismatch.toFixed(5)+"; a "+aMin.toFixed(1)+"…"+aMax.toFixed(1)+" mean "+stats.aMean.toFixed(1)+" SD "+stats.aStd.toFixed(1)+" avg |"+stats.aMeanAbs.toFixed(1)+"|; b "+bMin.toFixed(1)+"…"+bMax.toFixed(1)+" mean "+stats.bMean.toFixed(1)+" SD "+stats.bStd.toFixed(1)+" avg |"+stats.bMeanAbs.toFixed(1)+"|. Rebuilding…");
    const w=source.naturalWidth||source.width,h=source.naturalHeight||source.height;
    const full=document.createElement("canvas"); full.width=w; full.height=h;
    const fctx=full.getContext("2d",{willReadFrequently:true}); fctx.drawImage(source,0,0,w,h);
    const original=fctx.getImageData(0,0,w,h), out=original.data;
    for(let y=0;y<h;y++){
      const sy=(y+0.5)*side/h-0.5, y0=clamp(Math.floor(sy),0,side-1), y1=Math.min(side-1,y0+1), fy=clamp(sy-y0,0,1);
      for(let x=0;x<w;x++){
        const sx=(x+0.5)*side/w-0.5, x0=clamp(Math.floor(sx),0,side-1), x1=Math.min(side-1,x0+1), fx=clamp(sx-x0,0,1);
        const p00=y0*side+x0,p10=y0*side+x1,p01=y1*side+x0,p11=y1*side+x1;
        const a0=ab[p00]*(1-fx)+ab[p10]*fx, a1=ab[p01]*(1-fx)+ab[p11]*fx;
        const b0=ab[plane+p00]*(1-fx)+ab[plane+p10]*fx, b1=ab[plane+p01]*(1-fx)+ab[plane+p11]*fx;
        const a=a0*(1-fy)+a1*fy, b=b0*(1-fy)+b1*fy;
        const i=(y*w+x)*4, lab=rgbToLab(out[i],out[i+1],out[i+2]);
        const rgb=labToRgb(lab[0],a,b); out[i]=rgb[0];out[i+1]=rgb[1];out[i+2]=rgb[2];
      }
      // Yield periodically so the browser can paint progress and remain responsive.
      if (y % 48 === 47) {
        onStatus?.("Rebuilding full-resolution color… " + Math.round((y+1)/h*100) + "%");
        await new Promise(resolve => requestAnimationFrame(resolve));
      }
    }
    fctx.putImageData(original,0,0);
    full.ddcolorStats=stats;
    return full;
  }
  window.StilltoneDDColor = { colorize };
})();