/* Who is speaking: turns a moment of sound into a voice print. Runs beside worker.js, on its own processor core. */
importScripts('ort/ort.wasm.min.js');
let model, chain = Promise.resolve();
async function print(x, n){               // x: n frames of 80 bands
  const m = new Float64Array(80);
  for(let i = 0; i < n; i++) for(let b = 0; b < 80; b++) m[b] += x[i * 80 + b] / n;
  for(let i = 0; i < n; i++) for(let b = 0; b < 80; b++) x[i * 80 + b] -= m[b];
  const v = (await model.run({x: new ort.Tensor('float32', x, [1, n, 80])})).embedding.data;
  let s = 0; for(const a of v) s += a * a; s = Math.sqrt(s) + 1e-9;
  return Float32Array.from(v, a => a / s);
}
onmessage = ({data: d}) => { chain = chain.then(async () => {
  try{
    if(d.model){
      ort.env.wasm.wasmPaths = new URL('ort/', self.location).href; ort.env.wasm.numThreads = d.threads;
      model = await ort.InferenceSession.create(d.model, {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
      postMessage({id: d.id});
    }else postMessage({id: d.id, e: await print(d.x, d.n)});
  }catch(err){ postMessage({id: d.id, error: String(err && err.message || err)}) }
}) };
