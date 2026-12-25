/* All listening happens here, on the tablet: speech detection, Hebrew text, and hiding one voice:
   either the recorded one (voice.js compares voices) or any deep one (depth.js measures pitch). */
importScripts('ort/ort.wasm.min.js', 'depth.js');

const SR = 16000;
const LOUD = .06, MAX_GAIN = 12;
const PRE = .6 * SR | 0;                  // kept from before speech is noticed
const CHUNK = 128, NEED = 141;            // frames of 10 ms: text step, text input
const SOFT_END = 10 * SR, HARD_END = 18 * SR;
let QUIET = .8;                           // pause that ends a line
let LAG = .3, GUARD = .2;                 // the text model reports a word this much after it began; words this near the deep voice are hidden too
let GUESS = 2;                            // show words this many times per text step; 1 means only when it is complete
let PEEK = .4;                            // show the last words this long after the voice stops
let chain = Promise.resolve(), waiting = 0;   // pieces of sound (64 ms) still to be handled
const late = () => waiting > 6;           // falling behind: skip the extras, keep up with the words
let vad, enc, dec, join, tokens;

/* ---------- sound features (Kaldi fbank, 80 bands) for the text model ---------- */
const N = 512, HALF = 256, LEN = 400, STEP = 160;
const win = Float64Array.from({length: LEN}, (_, i) => Math.pow(.5 - .5 * Math.cos(2 * Math.PI * i / (LEN - 1)), .85));
const cosT = Float64Array.from({length: HALF}, (_, i) => Math.cos(2 * Math.PI * i / N));
const sinT = Float64Array.from({length: HALF}, (_, i) => Math.sin(2 * Math.PI * i / N));
const rev = Uint16Array.from({length: N}, (_, i) => { let r = 0; for(let b = 0; b < 9; b++) r |= (i >> b & 1) << (8 - b); return r });
const MEL = (() => {
  const mel = f => 1127 * Math.log(1 + f / 700), lo = mel(20), d = (mel(SR / 2 - 400) - lo) / 81, out = [];
  for(let b = 0; b < 80; b++){
    const l = lo + b * d, c = l + d, r = c + d, w = []; let first = -1;
    for(let k = 0; k < HALF; k++){
      const m = mel(k * SR / N);
      if(m > l && m < r){ if(first < 0) first = k; w.push(m <= c ? (m - l) / d : (r - m) / d) }
    }
    out.push([first, Float64Array.from(w)]);
  }
  return out;
})();
const re = new Float64Array(N), im = new Float64Array(N), fr = new Float64Array(LEN);
function fbank(at){                       // at(i): sample i of the frame
  let mean = 0;
  for(let i = 0; i < LEN; i++) mean += fr[i] = at(i);
  mean /= LEN;
  for(let i = 0; i < LEN; i++) fr[i] -= mean;
  for(let i = LEN - 1; i > 0; i--) fr[i] -= .97 * fr[i - 1];
  fr[0] -= .97 * fr[0];
  for(let i = 0; i < N; i++){ const j = rev[i]; re[i] = j < LEN ? fr[j] * win[j] : 0; im[i] = 0 }
  for(let size = 2; size <= N; size *= 2){
    const h = size / 2, t = N / size;
    for(let i = 0; i < N; i += size) for(let j = 0; j < h; j++){
      const a = i + j, b = a + h, c = cosT[j * t], s = sinT[j * t];
      const x = re[b] * c + im[b] * s, y = im[b] * c - re[b] * s;
      re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
    }
  }
  const out = new Float32Array(80);
  for(let b = 0; b < 80; b++){
    const [k0, w] = MEL[b]; let e = 0;
    for(let k = 0; k < w.length; k++) e += w[k] * (re[k0 + k] ** 2 + im[k0 + k] ** 2);
    out[b] = Math.log(Math.max(e, 1.1920929e-7));
  }
  return out;
}
class Sound {                             // growing audio plus its features
  constructor(){ this.a = new Float32Array(SR * 4); this.n = 0; this.frames = [] }
  push(x){
    if(this.n + x.length > this.a.length){ const b = new Float32Array((this.n + x.length) * 2); b.set(this.a); this.a = b }
    this.a.set(x, this.n); this.n += x.length;
    while(STEP * this.frames.length - 120 + LEN <= this.n) this.frame();
  }
  frame(){
    const s = STEP * this.frames.length - 120, {a, n} = this;
    this.frames.push(fbank(i => { let k = s + i; if(k < 0) k = -k - 1; if(k >= n) k = 2 * n - 1 - k; return a[k] || 0 }));
  }
  finish(){ while(this.frames.length < (this.n + 80) / STEP | 0) this.frame() }
}

/* ---------- models ---------- */
const T = (type, data, dims) => new ort.Tensor(type, data, dims);
async function file(name){
  const r = await caches.match(new URL('models/' + name, self.location).href) || await fetch('models/' + name);
  if(!r.ok) throw new Error(name + ' ' + r.status);
  return r;
}
async function load(threads){
  ort.env.wasm.wasmPaths = new URL('ort/', self.location).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? threads || Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 4) >> 1)) : 1;
  const bytes = async name => new Uint8Array(await (await file(name)).arrayBuffer());
  const open = async name => ort.InferenceSession.create(await bytes(name), {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
  vad = await open('silero_vad.onnx'); dec = await open('decoder.int8.onnx'); join = await open('joiner.int8.onnx'); enc = await open('encoder.int8.onnx');
  tokens = [];
  for(const l of (await (await file('tokens.txt')).text()).split('\n')){ const k = l.lastIndexOf(' '); if(k > 0) tokens[+l.slice(k + 1)] = l.slice(0, k) }
  // how fast is this tablet? one step handles 1.28 seconds of speech
  const s = new Sound(); s.push(Float32Array.from({length: SR * 2}, () => Math.random() * .02 - .01));
  const took = [];
  for(let i = 0; i < 5; i++){ const t = new Text(s.frames), t0 = performance.now(); await t.step(); took.push(performance.now() - t0) }
  const ms = took.slice(1).sort((a, b) => a - b)[1];
  return {load: ms / 1280, ms: Math.round(ms), threads: ort.env.wasm.numThreads};
}
const DIM = [192,256,384,512,384,256], LAYERS = [2,2,3,4,3,2], KERNEL = [31,31,15,15,15,31], LEFT = [256,128,64,32,64,128], HEADS = [4,4,4,8,4,4];
function blank(){
  const z = (...d) => T('float32', new Float32Array(d.reduce((a, b) => a * b)), d), s = {}; let i = 0;
  DIM.forEach((d, g) => { for(let l = 0; l < LAYERS[g]; l++, i++){
    const L = LEFT[g], k = KERNEL[g] >> 1;
    s['cached_key_' + i] = z(L, 1, 32 * HEADS[g]); s['cached_nonlin_attn_' + i] = z(1, 1, L, d * 3 / 4);
    s['cached_val1_' + i] = z(L, 1, 12 * HEADS[g]); s['cached_val2_' + i] = z(L, 1, 12 * HEADS[g]);
    s['cached_conv1_' + i] = z(1, d, k); s['cached_conv2_' + i] = z(1, d, k);
  }});
  s.embed_states = z(1, 128, 3, 19); s.processed_lens = T('int64', new BigInt64Array(1), [1]);
  return s;
}
class Text {                              // Hebrew text of a list of frames, 1.28 s at a time
  constructor(frames){ this.frames = frames; this.state = blank(); this.pos = 0; this.ctx = [-1, 0]; this.out = [] }
  get ready(){ return this.frames.length >= this.pos + NEED }
  ending(until){                          // a copy that hears silence next, ready to give the last words
    const t = Object.assign(Object.create(Text.prototype), this, {frames: this.frames.slice(), state: {...this.state}, out: [...this.out]});
    while(t.frames.length < until + CHUNK + NEED) t.frames.push(HUSH);
    return t;
  }
  async step(){
    const x = new Float32Array(NEED * 80);
    for(let i = 0; i < NEED; i++) x.set(this.frames[this.pos + i], i * 80);
    const r = await enc.run({x: T('float32', x, [1, NEED, 80]), ...this.state});
    for(const k in this.state) this.state[k] = r['new_' + k];
    const e = r.encoder_out, n = e.dims[1], d = e.dims[2];
    this.d = this.d || await this.predict();
    for(let f = 0; f < n; f++){
      const l = (await join.run({encoder_out: T('float32', e.data.slice(f * d, f * d + d), [1, d]), decoder_out: this.d})).logit.data;
      let b = 0; for(let k = 1; k < l.length; k++) if(l[k] > l[b]) b = k;
      if(b !== 0 && b !== 2){
        this.out.push({s: tokens[b], t: (this.pos + f * CHUNK / n) / 100});
        this.ctx = [this.ctx[1], b]; this.d = await this.predict();
      }
    }
    this.pos += CHUNK;
  }
  async predict(){ return (await dec.run({y: T('int64', BigInt64Array.from(this.ctx, BigInt), [1, 2])})).decoder_out }
  words(){                                // [{w, t}] with the moment each word starts
    const out = [];
    for(const {s, t} of this.out){
      if(s.startsWith('▁') || !out.length) out.push({w: s.replace(/▁/g, ' ').trim(), t}); else out[out.length - 1].w += s;
    }
    return out.filter(x => x.w);
  }
}

const HUSH = new Float32Array(80).fill(Math.log(1.1920929e-7));

/* ---------- speech detection (Silero) ---------- */
class Vad {
  constructor(){ this.h = T('float32', new Float32Array(128), [2,1,64]); this.c = T('float32', new Float32Array(128), [2,1,64]); this.talk = false; this.up = this.down = 0 }
  async block(x){                         // 512 samples
    const r = await vad.run({x: T('float32', x, [1, 512]), h: this.h, c: this.c});
    this.h = r.new_h; this.c = r.new_c; const p = r.prob.data[0];
    if(p >= .5){ this.up += 512; this.down = 0 }
    else if(p < .35){ this.down += 512; if(!this.talk) this.up = 0 }
    if(!this.talk && this.up >= .25 * SR){ this.talk = true }
    else if(this.talk && this.down >= QUIET * SR){ this.talk = false; this.up = 0 }
    return this.talk;
  }
}

/* ---------- the recorded voice ---------- */
const LIKE = .36, LOOK = 100, EVERY = 64;  // match score from which it is him; each check hears 1 s of sound, every .64 s
let byRecord = false, him = null;          // him: {e: voice print, hz: [lowest, highest] pitch he used in the recording}
let voiceReady = null, voiceWorker, asked = 0; const answers = new Map();
function voice(msg, move){ return new Promise((ok, no) => { answers.set(++asked, [ok, no]); voiceWorker.postMessage({...msg, id: asked}, move) }) }
function openVoice(){                      // loaded only when it is needed
  return voiceReady = voiceReady || (async () => {
    voiceWorker = new Worker('voice.js');
    voiceWorker.onmessage = ({data: d}) => { const [ok, no] = answers.get(d.id); answers.delete(d.id); d.error ? no(new Error(d.error)) : ok(d) };
    voiceWorker.onerror = e => { for(const [, no] of answers.values()) no(new Error('voice ' + e.message)); answers.clear() };
    const v = new Uint8Array(await (await file('campplus.onnx')).arrayBuffer());
    await voice({model: v, threads: self.crossOriginIsolated && (navigator.hardwareConcurrency || 4) >= 6 ? 2 : 1}, [v.buffer]);
  })().catch(e => { voiceReady = null; throw e });
}
async function embed(frames){
  const x = new Float32Array(frames.length * 80); frames.forEach((f, i) => x.set(f, i * 80));
  await openVoice(); return (await voice({x, n: frames.length}, [x.buffer])).e;
}
const dot = (a, b) => { let s = 0; for(let i = 0; i < a.length; i++) s += a[i] * b[i]; return s };

/* ---------- one stretch of speech ---------- */
class Segment {
  constructor(id, at, quiet = 0){         // at: the moment it starts, in seconds of listening; quiet: frames of silence at its start
    this.checks = []; this.jobs = []; this.quiet = quiet; this.checked = quiet + 75 - EVERY;
    this.id = id; this.at = at; this.sound = new Sound(); this.text = new Text(this.sound.frames); this.tail = this.view = null; this.guessed = 0;
  }
  async add(x, silent){                   // silent: seconds since the voice stopped
    this.sound.push(x);
    let moved = false; const n = this.sound.frames.length;
    if(silent < .3 && n - this.checked >= (late() ? 2 * EVERY : EVERY)) this.check(n);
    while(this.text.ready){ await this.text.step(); moved = true; this.view = null; this.guessed = 0 }
    if(!moved && !silent && !late() && this.guessed < GUESS - 1 && this.sound.frames.length >= this.text.pos + NEED - CHUNK * (GUESS - 1 - this.guessed) / GUESS){
      this.guessed++; await this.guess(); moved = true;
    }
    if(!silent) this.tail = null;
    else if(silent >= PEEK && !this.tail && !late()){ await this.finish(silent); moved = true }
    if(moved){ if(silent < .3 && n - this.checked >= 20 && !late()) this.check(n); await this.show(false) }
  }
  check(end){                             // how much does the last second sound like the recorded voice?
    this.checked = end; if(!byRecord || !him) return;
    const b = Math.max(this.quiet, end - LOOK), who = him; if(end - b < 40) return;
    this.jobs.push(embed(this.sound.frames.slice(b, end)).then(e => { this.checks.push([b, end, dot(e, who.e)]) }).catch(err => postMessage({t: 'error', text: 'voice ' + err.message})));   // the text goes on without it
  }
  hidden(){                               // the stretches that must not be written
    const to = this.at + this.sound.n / SR; if(!byRecord) return depth.split(this.at, to).filter(p => p.deep);
    if(!him || !this.checks.length) return [];
    const n = this.sound.frames.length + 2, sum = new Float64Array(n), cnt = new Float64Array(n), at = this.at * 100 | 0, [lo, hi] = him.hz;
    for(const [b, e, s] of this.checks) for(let i = b; i < e; i++){ sum[i] += s; cnt[i]++ }
    return depth.split(this.at, to, (i, f) => { const k = Math.min(n - 1, Math.max(0, i - at)); return (cnt[k] ? (sum[k] / cnt[k] - LIKE) * 5 : 0) - (f && (f > hi || f < lo) ? .5 : 0) }, 6).filter(p => p.deep);
  }
  async guess(){                          // an early look at a half-filled text step; the full step replaces it
    const n = this.sound.frames.length, t = this.text.ending(n);
    await t.step();
    while(t.out.length > this.text.out.length && t.out[t.out.length - 1].t * 100 > n - 5) t.out.pop();   // heard only in the added silence
    this.view = t;
  }
  async finish(silent){                   // the last words, without waiting for the text step to fill up
    const n = this.sound.frames.length, end = Math.min(n, n - (silent * 100 | 0) + 5), t = this.text.ending(end + 40);
    if(end - this.checked >= 10) this.check(end);
    while(t.pos < end + 40) await t.step();
    this.tail = t;
  }
  async close(silent){
    if(!this.tail) await this.finish(silent);
    await this.show(true);
  }
  async show(final){                      // the hidden voice's words never leave this function
    while(this.jobs.length) await this.jobs.shift();
    const deep = this.hidden(), lines = []; let open = false;
    for(const {w, t} of (this.tail || this.view || this.text).words()){
      const at = this.at + t - LAG;
      if(deep.some(p => at > p.from - GUARD && at < p.to + GUARD)){ open = false; continue }
      if(open) lines[lines.length - 1] += ' ' + w; else lines.push(w); open = true;
    }
    postMessage({t: 'seg', id: this.id, fin: final, lines});
  }
}

/* ---------- the microphone stream ---------- */
let on = false, watch = false, level = LOUD, depth, used = 0, det, seg = null, segId = 0, pre = new Float32Array(0), rest = new Float32Array(0);
const cat = (a, b) => { const c = new Float32Array(a.length + b.length); c.set(a); c.set(b, a.length); return c };
function reset(){ if(recording) recording = null; det = new Vad(); depth = new Depth(); used = 0; seg = null; pre = rest = new Float32Array(0) }
let ticks = 0, recording = null; const WANT = 15, ENOUGH = 6;   // seconds of speech in the recording
async function record(x){                 // keeps only speech, so pauses do no harm
  const r = recording; r.rest = cat(r.rest, x);
  while(r.rest.length >= 512){
    const b = r.rest.slice(0, 512); r.rest = r.rest.slice(512);
    if(await r.vad.block(b)){ r.held.forEach(h => r.sound.push(h)); r.held = []; if(r.vad.down < .3 * SR) r.sound.push(b) } else { r.held.push(b); if(r.held.length > 10) r.held.shift() }
  }
  const have = r.sound.n / SR; if(++ticks % 4 === 0) postMessage({t: 'recording', have: Math.min(have, WANT), want: WANT});
  if(have >= WANT) await recorded();
}
async function recorded(){
  const r = recording; recording = null; if(!r) return;
  const h = r.depth.hz.filter(f => f).sort((a, b) => a - b); let made = null;
  if(r.sound.n >= ENOUGH * SR && h.length > 100) made = {e: Array.from(await embed(r.sound.frames), v => +v.toFixed(5)), hz: [h[h.length * .03 | 0] / 1.15, h[h.length * .97 | 0] * 1.15].map(Math.round)};
  if(made) him = made;
  reset(); postMessage({t: 'recorded', him: made});
}
async function feed(pcm){
  if(!on) return;
  let x = Float32Array.from(pcm, v => v / 32768), s = 0;
  const raw = x; if(!recording) depth.push(x);
  for(const v of x) s += v * v;
  level = Math.max(Math.sqrt(s / x.length), level * .995);
  const g = Math.min(MAX_GAIN, Math.max(1, LOUD / (level + 1e-9)));
  x = x.map(v => Math.max(-1, Math.min(1, v * g)));
  if(recording){ recording.depth.push(raw); return record(x) }
  rest = cat(rest, x);
  while(rest.length >= 512){
    const b = rest.slice(0, 512); rest = rest.slice(512); used += 512;
    const talking = await det.block(b);
    if(seg){
      await seg.add(b, det.down / SR);
      const n = seg.sound.n;
      if(!talking || n >= HARD_END || (n >= SOFT_END && det.down >= 1024)){ const done = seg; seg = null; pre = new Float32Array(0); await done.close(det.down / SR) }   // empty: no word twice
    }else if(talking){ seg = new Segment(segId++, (used - 512 - pre.length) / SR, Math.max(0, pre.length + 512 - .3 * SR) / STEP | 0); await seg.add(cat(pre, b), 0) }
    pre = cat(pre, b).slice(-PRE);
  }
  if(watch && ++ticks % 4 === 0){
    let v = null; if(!byRecord) v = depth.now(); else if(seg && (!him || seg.checks.length)){ const h = seg.hidden(), n = seg.at + seg.sound.n / SR; v = {deep: h.some(p => p.to > n - det.down / SR - .15)} }
    postMessage({t: 'voice', v});
  }
}
async function command(m){
  if(m.t === 'start'){ const speed = await load(m.threads); GUESS = speed.ms < 300 ? 2 : 1; reset(); postMessage({t: 'ready', speed}) }
  else if(m.t === 'bench') postMessage({t: 'bench', ...await load(m.threads)});
  else if(m.t === 'listen'){ if(seg){ const d = seg; seg = null; await d.close(det.down / SR) } on = m.on; reset() }
  else if(m.t === 'record'){ if(seg){ const d = seg; seg = null; await d.close(det.down / SR) } if(m.on){ await openVoice(); reset(); recording = {vad: new Vad(), sound: new Sound(), depth: new Depth(), rest: new Float32Array(0), held: []} } else if(m.keep) await recorded(); else reset() }
}
onmessage = e => {
  if(e.data.t === 'knobs'){ LINE = e.data.line; SHARE = e.data.share; watch = e.data.watch; return }   // at once, not after the waiting sound
  if(e.data.t === 'filter'){ byRecord = e.data.byRecord; him = e.data.him; if(seg) seg.checks = []; if(byRecord && him) openVoice().catch(err => postMessage({t: 'error', text: 'voice ' + err.message})); return }
  const pcm = e.data instanceof ArrayBuffer;
  if(pcm){ waiting++; if(waiting % 32 === 0) postMessage({t: 'lag', s: waiting * .064}) }
  chain = chain.then(() => pcm ? feed(new Int16Array(e.data)) : command(e.data))
    .catch(err => postMessage({t: 'error', text: String(err && err.message || err)}))
    .then(() => { if(pcm) waiting-- });
};
