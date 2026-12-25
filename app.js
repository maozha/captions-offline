{
const APP = '3.0';
const $ = s => document.querySelector(s);
const store = {
  get(k, d){ try{ const v = localStorage.getItem(k); return v ? JSON.parse(v) : d }catch(e){ return d } },
  set(k, v){ try{ localStorage.setItem(k, JSON.stringify(v)) }catch(e){} }
};
const say = t => { $('#wait').hidden = !t; $('#say').textContent = t || '' };
let worker, broken = false, ready = false, started = false, wrote = false, ac, stream;

/* ---------- the engine: worker.js, on this tablet ---------- */
const cores = navigator.hardwareConcurrency || 4;
async function tune(){                    // once: how many processor cores are fastest on this tablet?
  const saved = store.get('rc-cores', null);
  if(saved && saved.v === 3 && saved.cores === cores) return saved;
  const tries = !crossOriginIsolated ? [1] : cores >= 8 ? [4,6,2,3] : cores >= 6 ? [4,3,2] : cores >= 4 ? [3,2,4] : [2,1];
  let best = {v:3, cores, threads:tries[0], ms:Infinity};
  if(tries.length > 1) for(const [i, threads] of tries.entries()){
    say(`מתאים את עצמו לטאבלט… שלב ${i + 1} מתוך ${tries.length} (פעם אחת בלבד)`);
    const w = new Worker('worker.js');
    const ms = await new Promise(ok => { w.onmessage = e => ok(e.data.t === 'bench' ? e.data.ms : Infinity); w.onerror = () => ok(Infinity); setTimeout(ok, 60000, Infinity); w.postMessage({t:'bench', threads}) });
    w.terminate(); if(ms < best.ms) best = {v:3, cores, threads, ms};
  }
  if(best.ms < Infinity) store.set('rc-cores', best);
  return best;
}
async function startWorker(){
  const use = await tune();
  say('רק רגע…');
  const fail = t => { broken = true; say('זיהוי הדיבור לא עלה בטאבלט הזה (' + t + ')') };
  worker = new Worker('worker.js');
  worker.onerror = e => fail(e.message || 'שגיאה');
  worker.onmessage = ({data:m}) => {
    if(m.t === 'seg') onSeg(m);
    else if(m.t === 'voice') onVoice(m.v);
    else if(m.t === 'error'){ console.error(m.text); if(!ready) fail(m.text) }
    else if(m.t === 'ready'){
      ready = true; const s = m.speed;
      $('#about').textContent = `גרסה ${APP} · הכל פועל בטאבלט, בלי אינטרנט · עומס ${Math.round(s.load * 100)}% (${s.ms} אלפיות השנייה, ${use.threads} ליבות) · מודל העברית: יעקב קולני ו־ivrit.ai, רישיון CC BY 4.0`;
      sendKnobs(); go();
    }
  };
  worker.postMessage({t:'start', threads:use.threads});
}

/* ---------- one-time download, then everything stays on the tablet ---------- */
async function missing(){
  const c = await caches.open(BIG_CACHE), out = [];
  for(const f of BIG) if(!await c.match(new URL(f[0], location).href)) out.push(f);
  return out;
}
async function download(list){
  const c = await caches.open(BIG_CACHE), all = list.reduce((s, f) => s + f[1], 0); let got = 0;
  $('#bar').hidden = false;
  for(const [path, size, sha] of list){
    const url = new URL(path, location).href, r = await fetch(url, {cache:'no-store'});
    if(!r.ok) throw new Error(r.status);
    const buf = new Uint8Array(size), rd = r.body.getReader(); let n = 0;
    for(;;){
      const {done, value} = await rd.read(); if(done) break;
      if(n + value.length > size) throw new Error('size');
      buf.set(value, n); n += value.length; got += value.length;
      $('#bar i').style.width = 100 * got / all + '%';
      say(`מוריד לטאבלט… ${Math.round(got / 1e6)} מתוך ${Math.round(all / 1e6)} מ״ב`);
    }
    const h = [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))].map(x => x.toString(16).padStart(2, '0')).join('');
    if(h !== sha) throw new Error('check');
    await c.put(url, new Response(buf, {headers:{'Content-Type':path.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream'}}));
  }
  $('#bar').hidden = true;
}
async function prepare(){
  if(!('serviceWorker' in navigator) || !window.caches) return say('הדפדפן הזה לא מתאים. צריך לפתוח בכרום, בכתובת שמתחילה ב־https.');
  if(navigator.serviceWorker.controller) navigator.serviceWorker.oncontrollerchange = () => { if(!wrote && $('#bar').hidden) location.reload() };   // a new version just arrived
  try{ const r = await navigator.serviceWorker.register('sw.js', {updateViaCache:'none'}); r.update().catch(() => {}) }catch(e){ if(!navigator.serviceWorker.controller) return say('אין חיבור. בפעם הראשונה צריך אינטרנט.') }
  await navigator.serviceWorker.ready;
  if(!crossOriginIsolated && !sessionStorage.getItem('again')){ sessionStorage.setItem('again', 1); location.reload(); return }
  const list = await missing();
  if(list.length){
    const mb = Math.round(list.reduce((s, f) => s + f[1], 0) / 1e6), b = $('#get');
    say(`הורדה חד־פעמית של ${mb} מ״ב. אחריה לא צריך אינטרנט.`); b.hidden = false;
    await new Promise(ok => b.onclick = ok);
    b.hidden = true; navigator.storage.persist && navigator.storage.persist();
    for(;;) try{ await download(await missing()); break }
    catch(e){ console.error(e); $('#bar').hidden = true; if(e.name === 'QuotaExceededError') return say('אין מספיק מקום פנוי בטאבלט.'); say('ההורדה נעצרה. מנסה שוב בעוד רגע…'); await new Promise(ok => setTimeout(ok, 5000)) }
  }
  startWorker();
}

/* ---------- microphone: starts by itself; asks for a touch only if the browser insists ---------- */
async function mic(){
  if(!stream || stream.getAudioTracks()[0].readyState !== 'live'){
    stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1, echoCancellation:false, noiseSuppression:false, autoGainControl:true}});
    stream.getAudioTracks()[0].onended = () => { started = false; say('המיקרופון נעצר. לגעת במסך כדי להמשיך.') };
    if(ac) ac.close();
    ac = null;
  }
  if(ac) return;
  const c = new AudioContext({sampleRate:16000});
  const code = `registerProcessor('pcm', class extends AudioWorkletProcessor{
    constructor(){ super(); this.b = new Int16Array(1024); this.n = 0 }
    process(inp){ const c = inp[0][0];
      if(c) for(let k = 0; k < c.length; k++){
        this.b[this.n++] = Math.max(-1, Math.min(1, c[k])) * 32767;
        if(this.n === 1024){ this.port.postMessage(this.b.slice()); this.n = 0 }
      }
      return true }
  })`;
  await c.audioWorklet.addModule(URL.createObjectURL(new Blob([code], {type:'text/javascript'})));
  const node = new AudioWorkletNode(c, 'pcm', {numberOfOutputs:0});
  node.port.onmessage = e => { if(started) worker.postMessage(e.data.buffer, [e.data.buffer]) };
  c.createMediaStreamSource(stream).connect(node); ac = c;
}
let going = false;
async function go(){
  if(!ready || broken || going) return;
  going = true;
  try{
    await mic();
    await Promise.race([ac.resume(), new Promise(ok => setTimeout(ok, 1200))]);
    if(ac.state !== 'running') say('לגעת במסך כדי להתחיל');
    else{ if(!started){ started = true; worker.postMessage({t:'listen', on:true}) } say(''); awake() }
  }catch(e){
    say(e.name === 'NotAllowedError' ? 'צריך לאשר את המיקרופון. לגעת במסך כדי לנסות שוב, ואם אין שאלה: לאשר בהגדרות האתר בדפדפן.' : 'המיקרופון לא נדלק (' + e.name + '). לגעת במסך כדי לנסות שוב.');
  }
  going = false;
}
$('#wait').addEventListener('click', e => { if(e.target.id !== 'get') go() });
async function awake(){ try{ await navigator.wakeLock.request('screen') }catch(e){} }
document.addEventListener('visibilitychange', () => { if(!document.hidden && ready) go() });

/* ---------- the screen: the last two sentences ---------- */
const words = $('#words'), LONG = 14;     // a sentence with no full stop is broken after this many words, or at a comma after 8
let old = [], live = [], liveId = -1, before = '';
function sentences(text){
  const out = []; let s = [];
  for(const w of text.split(' ').filter(w => w)){
    s.push(w);
    if(/[.?!…]["״”]?$/.test(w) && s.length > 1 || s.length >= LONG || (s.length >= 8 && /,$/.test(w))){ out.push(s.join(' ')); s = [] }
  }
  if(s.length) out.push(s.join(' '));
  return out;
}
function onSeg(m){
  const now = m.lines.flatMap(sentences);
  if(m.id !== liveId){ old = [...old, ...live].slice(-2); liveId = m.id }
  live = now;
  if(m.fin){ old = [...old, ...live].slice(-2); live = [] }
  draw();
}
function draw(){
  const show = [...old, ...live].slice(-2), key = show.join('\n');
  if(key === before) return;
  before = key; wrote = wrote || !!key;
  while(words.children.length > show.length) words.firstChild.remove();
  while(words.children.length < show.length) words.append(document.createElement('p'));
  show.forEach((t, i) => { const p = words.children[i]; if(p.textContent !== t) p.textContent = t; p.hidden = false });
  fit();
}
function fit(){                           // no room for both? the newer one stays
  const a = words.children[0]; if(words.children.length < 2) return;
  a.hidden = false; const top = words.getBoundingClientRect().top; if(a.getBoundingClientRect().top < top) a.hidden = true;
}
addEventListener('resize', fit);

/* ---------- settings ---------- */
const FIRST = {line:130, share:40}, SIZES = [48,60,76,92,110,130,155];
let knobs = {...FIRST, ...store.get('rc-knobs', {})}, size = store.get('rc-size3', 3), last = 0;
const line = $('#line'), share = $('#share');           // the second knob runs backwards, so both hide more towards the same side
const at = (el, v) => { const p = Math.min(1, Math.max(0, (v - el.min) / (el.max - el.min))); return `calc(24px + ${p} * (100% - 48px))` };
function sendKnobs(){ if(worker) worker.postMessage({t:'knobs', line:knobs.line, share:knobs.share / 100, watch:!$('#set').hidden}) }
function drawKnobs(){
  line.value = knobs.line; share.value = 100 - knobs.share;
  $('#lineV').textContent = `עד ${knobs.line} הרץ`; $('#shareV').textContent = `לפחות ${knobs.share}%`;
  document.documentElement.style.setProperty('--fs', SIZES[size] + 'px'); $('#smaller').disabled = !size; $('#bigger').disabled = size === SIZES.length - 1; fit();
}
function change(){ store.set('rc-knobs', knobs); store.set('rc-size3', size); drawKnobs(); sendKnobs() }
line.oninput = () => { knobs.line = +line.value; change() };
share.oninput = () => { knobs.share = 100 - share.value; change() };
$('#smaller').onclick = () => { size = Math.max(0, size - 1); change() };
$('#bigger').onclick = () => { size = Math.min(SIZES.length - 1, size + 1); change() };
$('#reset').onclick = () => { knobs = {...FIRST}; change() };
function onVoice(v){                      // the yellow marks: the voice heard right now
  if(!v){ if(Date.now() - last > 2500){ $('#lineM').hidden = $('#shareM').hidden = true; $('#heard').textContent = 'כשמישהו מדבר, הסימן הצהוב מראה את הקול שלו.' } return }
  last = Date.now(); $('#lineM').hidden = $('#shareM').hidden = false;
  $('#lineM').style.insetInlineStart = at(line, v.hz); $('#shareM').style.insetInlineStart = at(share, 100 - v.share * 100);
  $('#heard').textContent = v.deep ? 'הקול שנשמע עכשיו: נמוך, לא נכתב' : 'הקול שנשמע עכשיו: נכתב';
}
function settings(open){ $('#set').hidden = !open; $('#gear').setAttribute('aria-expanded', open); last = 0; onVoice(null); sendKnobs(); fit() }
$('#gear').onclick = () => settings($('#set').hidden);
$('#close').onclick = () => settings(false);

drawKnobs(); prepare();
}
