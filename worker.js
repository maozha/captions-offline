/* All listening happens here, on the tablet: speech detection, Hebrew text, and who is speaking.
   Talks to app.js with the same messages the PC version's server uses. */
importScripts('ort/ort.wasm.min.js');

const SR = 16000, READER = 'reader', MATCH = .38;
const LOUD = .06, MAX_GAIN = 12;
const PRE = .6 * SR | 0;                 // kept from before speech is noticed
const WIN = 150, CHUNK = 128, NEED = 141; // frames of 10 ms: voice window, text step, text input
const MAYBE = .22;                        // a doubtful voice closest to the reader's is hidden from here up
const LAG = .3;                           // the text model reports a word this much after it began
const SOFT_END = 10 * SR, HARD_END = 18 * SR;
let QUIET = .8, STRICT = true;             // pause that ends a line; one reader window is enough to hide
let GUARD = .5;                             // seconds next to the reader's speech that are hidden too, in case of doubt
let UNSURE = 0;                           // look closer around voice checks weaker than this (0: only where they disagree)
let LEAD = 35, MORE = 1;                  // start a voice check this many frames before the text needs it; extra checks where the voice changes
let GUESS = 2;                            // show words this many times per text step; 1 means only when it is complete
let PEEK = .4;                            // show the last words this long after the voice stops
let chain = Promise.resolve(), waiting = 0;   // pieces of sound (64 ms) still to be handled
const late = () => waiting > 6;           // falling behind: skip the extras, keep up with the words
let vad, enc, dec, join, tokens;

/* ---------- sound features (Kaldi fbank, 80 bands), shared by the text and voice models ---------- */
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
/* The voice model lives in voice.js, so names are worked out while the text is. */
let voiceWorker, asked = 0; const answers = new Map();
function voice(msg, move){
  return new Promise((ok, no) => { answers.set(++asked, [ok, no]); voiceWorker.postMessage({...msg, id: asked}, move) });
}
function embed(frames){
  const x = new Float32Array(frames.length * 80); frames.forEach((f, i) => x.set(f, i * 80));
  return voice({x, n: frames.length}, [x.buffer]).then(r => r.e);
}
async function load(threads, beside){    // beside: cores for the voice model
  ort.env.wasm.wasmPaths = new URL('ort/', self.location).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? threads || Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 4) >> 1)) : 1;
  voiceWorker = new Worker('voice.js');
  voiceWorker.onmessage = ({data: d}) => { const [ok, no] = answers.get(d.id); answers.delete(d.id); d.error ? no(new Error(d.error)) : ok(d) };
  voiceWorker.onerror = e => { for(const [, no] of answers.values()) no(new Error('voice ' + e.message)); answers.clear() };
  const bytes = async name => new Uint8Array(await (await file(name)).arrayBuffer());
  const open = async name => ort.InferenceSession.create(await bytes(name), {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
  const v = await bytes('campplus.onnx'), opened = voice({model: v, threads: self.crossOriginIsolated ? beside || 1 : 1}, [v.buffer]);
  vad = await open('silero_vad.onnx'); dec = await open('decoder.int8.onnx'); join = await open('joiner.int8.onnx'); enc = await open('encoder.int8.onnx');
  await opened;
  tokens = [];
  for(const l of (await (await file('tokens.txt')).text()).split('\n')){ const k = l.lastIndexOf(' '); if(k > 0) tokens[+l.slice(k + 1)] = l.slice(0, k) }
  // how fast is this tablet? one step handles 1.28 seconds of speech, text and voice side by side
  const s = new Sound(); s.push(Float32Array.from({length: SR * 2}, () => Math.random() * .02 - .01));
  const took = [];
  for(let i = 0; i < 5; i++){ const t = new Text(s.frames), t0 = performance.now(); await Promise.all([t.step(), embed(s.frames.slice(0, WIN))]); took.push(performance.now() - t0) }
  const ms = took.slice(1).sort((a, b) => a - b)[1];
  return {load: ms / 1280, ms: Math.round(ms), threads: ort.env.wasm.numThreads};
}
const dot = (a, b) => { let s = 0; for(let i = 0; i < a.length; i++) s += a[i] * b[i]; return s };
function unit(v){ const s = Math.sqrt(dot(v, v)) + 1e-9; return v.map(x => x / s) }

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

/* ---------- people: names and voices, kept only on this tablet ---------- */
let cfg = {people: [], reader: {id: READER, name: 'סבא'}, remember: true}, voices = {}, pending = {};
const pub = () => ({...cfg, people: cfg.people.map(p => ({...p, voice: !!voices[p.id]})), reader: {...cfg.reader, voice: !!voices[READER]}});
function restore(d){ if(d){ cfg = d.cfg; voices = Object.fromEntries(Object.entries(d.voices).map(([k, v]) => [k, Float32Array.from(v)])) } }
function save(c){
  const next = {}, people = c.people.slice(0, 4);
  for(const p of [...people, {...c.reader, id: READER}]){ const v = pending[p.id] || (p.voice && voices[p.id]); if(v) next[p.id] = v }
  cfg = {people: people.map(p => ({id: p.id, name: p.name})), reader: {id: READER, name: c.reader.name}, remember: !!c.remember};
  voices = next; pending = {};
  postMessage({t: 'keep', data: cfg.remember ? {cfg, voices: Object.fromEntries(Object.entries(voices).map(([k, v]) => [k, Array.from(v)]))} : null});
}
function who(e){
  let near = null, sim = -1;
  for(const k in voices){ const s = dot(voices[k], e); if(s > sim){ near = k; sim = s } }
  return {w: sim >= MATCH ? near : null, near, sim};
}

/* ---------- one stretch of speech ---------- */
class Segment {
  constructor(id, quiet){                 // quiet: frames of silence at the start
    this.id = id; this.sound = new Sound(); this.text = new Text(this.sound.frames); this.wins = []; this.quiet = quiet; this.tail = null;
    this.next = NEED; this.jobs = []; this.view = null; this.guessed = 0;
  }
  async look(end){                        // check the voice in the 1.5 s before this frame
    const s = Math.max(this.quiet, end - WIN);
    if(end - s < 40 || this.wins.some(x => Math.abs(x.end - end) < 25)) return;
    const e = await embed(this.sound.frames.slice(s, end));
    this.wins.push({s, end, e, ...who(e)}); this.wins.sort((a, b) => a.s - b.s);
  }
  async closer(){                         // look between two checks that disagree or are unsure
    if(late() || Object.keys(voices).length < 2) return;
    const more = [];
    this.wins.forEach((b, i) => {
      const a = this.wins[i - 1]; if(!a || b.seen) return; b.seen = true;
      const gap = b.end - a.end;
      if(gap > 70 && (a.w !== b.w || Math.min(a.sim, b.sim) < UNSURE)) for(let k = 1; k <= MORE; k++) more.push(a.end + gap * k / (MORE + 1) | 0);
    });
    if(more.length){ const n = new Set(this.wins); await Promise.all(more.map(e => this.look(e))); for(const w of this.wins) if(!n.has(w)) w.seen = true }
  }
  start(end){ this.jobs.push(this.look(end).then(() => this.closer()).catch(e => { this.failed = e })) }
  async named(){                          // wait until every voice check asked for so far is in
    while(this.jobs.length) await this.jobs.shift();
    if(this.failed) throw this.failed;
  }
  async add(x, silent){                   // silent: seconds since the voice stopped
    this.sound.push(x);
    let moved = false;
    while(this.next <= this.sound.frames.length){ this.start(this.next); this.next += this.next === NEED ? CHUNK - LEAD : CHUNK }
    while(this.text.ready){ await this.text.step(); moved = true; this.view = null; this.guessed = 0 }
    if(!moved && !silent && !late() && this.guessed < GUESS - 1 && this.sound.frames.length >= this.text.pos + NEED - CHUNK * (GUESS - 1 - this.guessed) / GUESS){
      this.guessed++; await this.guess(); moved = true;
    }
    if(!silent) this.tail = null;
    else if(silent >= PEEK && !this.tail && !late()){ await this.finish(silent); moved = true }
    if(moved) await this.show(false);
  }
  async guess(){                          // an early look at a half-filled text step; the full step replaces it
    const n = this.sound.frames.length, t = this.text.ending(n);
    this.start(n - LEAD / 2 | 0); await t.step();
    while(t.out.length > this.text.out.length && t.out[t.out.length - 1].t * 100 > n - 5) t.out.pop();   // heard only in the added silence
    this.view = t;
  }
  async finish(silent){                   // the last words, without waiting for the text step to fill up
    const n = this.sound.frames.length, end = Math.min(n, n - (silent * 100 | 0) + 5), t = this.text.ending(end + 40);
    this.start(end);
    while(t.pos < end + 40) await t.step();
    this.tail = t;
  }
  async close(silent){
    if(!this.tail) await this.finish(silent);
    await this.show(true);
  }
  whole(){
    if(!this.wins.length) return null;
    const m = new Float32Array(192); for(const {e} of this.wins) for(let i = 0; i < 192; i++) m[i] += e[i];
    const r = who(unit(m)); return r.w === null && r.near === READER && r.sim > MAYBE ? READER : r.w;   // in doubt, hide the reader
  }
  quietest(lo, hi){                       // seconds
    let best = lo, low = Infinity;
    for(let t = lo; t + .05 <= hi; t += .05){
      let s = 0; for(let i = t * SR | 0, z = i + 800; i < z; i++) s += (this.sound.a[i] || 0) ** 2;
      if(s < low){ low = s; best = t + .025 }
    }
    return best;
  }
  split(final){                           // [{who, from}] where the speaker changes
    if(Object.keys(voices).length < 2 || this.wins.length < 3) return [{who: this.whole(), from: 0}];
    const runs = [];
    this.wins.forEach(({w}, i) => { const r = runs[runs.length - 1]; if(r && r.w === w) r.b = i; else runs.push({w, a: i, b: i}) });
    const merged = [];
    for(const r of runs){
      if(r.w === null || (r.a === r.b && !(STRICT && r.w === READER))) continue;   // trust only two agreeing checks in a row
      const p = merged[merged.length - 1]; if(p && p.w === r.w) p.b = r.b; else merged.push({...r});
    }
    const out = merged.length < 2 ? [{who: this.whole(), from: 0}] : merged.map((r, i) => {
      if(!i) return {who: r.w, from: 0};
      const g = merged[i - 1].w === READER ? GUARD : r.w === READER ? -GUARD : 0;
      const mid = (this.wins[merged[i - 1].b].end + this.wins[r.a].s) / 200 + g;
      return {who: r.w, from: this.quietest(mid - .5, mid + .5)};
    });
    const last = runs[runs.length - 1];           // a new voice may just have started: wait before naming it
    if(!final && last.w !== out[out.length - 1].who) out.push({who: undefined, from: (this.wins[last.a].s + this.wins[last.a].end) / 200});
    return out;
  }
  async show(final){
    await this.named();
    const words = (this.tail || this.view || this.text).words(), parts = [], sp = this.split(final);
    sp.forEach((p, i) => {
      if(p.who === undefined || (p.who === null && !final && this.wins.length < 2)) return;
      if(p.who === READER){ parts.push({who: READER}); return }   // the reader's words never leave this function
      const end = i + 1 < sp.length ? sp[i + 1].from : Infinity;
      const text = words.filter(w => (!i || w.t - LAG >= p.from) && w.t - LAG < end).map(w => w.w).join(' ');
      if(text) parts.push({who: p.who, text});
    });
    postMessage({t: 'seg', id: this.id, fin: final, parts});
  }
}

/* ---------- the microphone stream ---------- */
let on = false, enrolling = null, level = LOUD, det, seg = null, segId = 0, pre = new Float32Array(0), rest = new Float32Array(0);
const cat = (a, b) => { const c = new Float32Array(a.length + b.length); c.set(a); c.set(b, a.length); return c };
function reset(){ det = new Vad(); seg = null; pre = rest = new Float32Array(0) }
async function feed(pcm){
  let x = Float32Array.from(pcm, v => v / 32768), s = 0;
  for(const v of x) s += v * v;
  level = Math.max(Math.sqrt(s / x.length), level * .995);
  const g = Math.min(MAX_GAIN, Math.max(1, LOUD / (level + 1e-9)));
  x = x.map(v => Math.max(-1, Math.min(1, v * g)));
  if(enrolling){ enrolling.audio.push(x); return }
  if(!on) return;
  rest = cat(rest, x);
  while(rest.length >= 512){
    const b = rest.slice(0, 512); rest = rest.slice(512);
    const talking = await det.block(b);
    if(seg){
      await seg.add(b, det.down / SR);
      const n = seg.sound.n;
      if(!talking || n >= HARD_END || (n >= SOFT_END && det.down >= 1024)){ const done = seg; seg = null; pre = new Float32Array(0); await done.close(det.down / SR) }   // empty: no word twice
    }else if(talking){ seg = new Segment(segId++, Math.max(0, pre.length + 512 - .3 * SR) / STEP | 0); await seg.add(cat(pre, b), 0) }
    pre = cat(pre, b).slice(-PRE);
  }
}
async function enroll(chunks){            // voice print, or null if there is under 3 seconds of speech
  const d = new Vad(), sound = new Sound(); let buf = new Float32Array(0), held = [];
  for(const c of chunks) buf = cat(buf, c);
  for(let i = 0; i + 512 <= buf.length; i += 512){
    const b = buf.slice(i, i + 512), t = await d.block(b);
    if(t){ held.forEach(h => sound.push(h)); held = []; sound.push(b) } else { held.push(b); if(held.length > 10) held.shift() }
  }
  return sound.n >= 3 * SR ? embed(sound.frames) : null;
}
async function command(m){
  if(m.t === 'start'){ restore(m.saved); const speed = await load(m.threads, m.beside); GUESS = speed.ms < 300 ? 2 : 1; reset(); postMessage({t: 'cfg', cfg: pub()}); postMessage({t: 'ready', speed}) }
  else if(m.t === 'bench') postMessage({t: 'bench', ...await load(m.threads, m.beside)});
  else if(m.t === 'listen'){ if(seg){ const d = seg; seg = null; await d.close(det.down / SR) } on = m.on; reset() }
  else if(m.t === 'enroll'){ on = false; enrolling = {id: m.id, audio: []} }
  else if(m.t === 'enroll_stop' && enrolling){
    const e = enrolling; enrolling = null; const v = await enroll(e.audio); if(v) pending[e.id] = v;
    postMessage({t: 'enrolled', id: e.id, ok: !!v});
  }
  else if(m.t === 'discard'){ pending = {}; enrolling = null }
  else if(m.t === 'save'){ save(m.cfg); postMessage({t: 'cfg', cfg: pub()}) }
  else if(m.t === 'mark') postMessage(m);
}
onmessage = e => {
  const pcm = e.data instanceof ArrayBuffer;
  if(pcm){ waiting++; if(waiting % 32 === 0) postMessage({t: 'lag', s: waiting * .064}) }
  chain = chain.then(() => pcm ? feed(new Int16Array(e.data)) : command(e.data))
    .catch(err => postMessage({t: 'error', text: String(err && err.message || err)}))
    .then(() => { if(pcm) waiting-- });
};
