{
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const store = {
  get(k, d){ try{ const v = localStorage.getItem(k); return v ? JSON.parse(v) : d }catch(e){ return d } },
  set(k, v){ try{ localStorage.setItem(k, JSON.stringify(v)) }catch(e){} }
};
const COL = ['var(--c0)','var(--c1)','var(--c2)','var(--c3)'];
const SIZES = [32,40,48,56,64,76,90];
const OK = '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';
const BARS = '<span class="bars"><i></i><i></i><i></i></span>';
const newId = () => 'p' + Date.now().toString(36) + Math.random().toString(36).slice(2, 7);

let cfg = null, si = store.get('rc-size', 3), view = store.get('rc-view', 'chat');
let worker, broken = false, slow = false, lagAt = 0, ready = false, started = false, paused = false, page = 'live', epoch = 0;
let ac, stream, goError = false, level = 0;
let draft, queue = [], qi = 0, recording = false, timer, waiting = false;
const feed = $('#feed'), quad = $('#quad'), segs = new Map();

/* ---------- the engine: worker.js, on this tablet ---------- */
function send(m){ if(worker) worker.postMessage(m) }
function say(t){ $('#goTx').textContent = t }
const cores = navigator.hardwareConcurrency || 4;
async function tune(){                    // once: which split of processor cores is fastest on this tablet?
  const saved = store.get('rc-cores', null);
  if(saved && saved.v === 2 && saved.cores === cores) return saved;
  const tries = !crossOriginIsolated ? [[1,1]] : cores >= 8 ? [[4,2],[6,2],[2,2],[3,1]] : cores >= 6 ? [[4,2],[3,1],[2,1]] : cores >= 4 ? [[3,1],[2,2],[2,1]] : [[2,1],[1,1]];
  let best = {v:2, cores, threads:tries[0][0], beside:tries[0][1], ms:Infinity};
  if(tries.length > 1) for(const [i, [threads, beside]] of tries.entries()){
    say(`מתאים את עצמו לטאבלט… שלב ${i + 1} מתוך ${tries.length} (פעם אחת בלבד)`);
    const w = new Worker('worker.js');
    const ms = await new Promise(ok => { w.onmessage = e => ok(e.data.t === 'bench' ? e.data.ms : Infinity); w.onerror = () => ok(Infinity); setTimeout(ok, 60000, Infinity); w.postMessage({t:'bench', threads, beside}) });
    w.terminate(); if(ms < best.ms) best = {v:2, cores, threads, beside, ms};
  }
  if(best.ms < Infinity) store.set('rc-cores', best);
  return best;
}
async function startWorker(){
  const use = await tune();
  say('מכין את זיהוי הדיבור… זה לוקח כמה שניות');
  worker = new Worker('worker.js');
  worker.onerror = e => { broken = true; say('זיהוי הדיבור לא עלה בטאבלט הזה (' + (e.message || 'שגיאה') + ')') };
  worker.onmessage = ({data:m}) => {
    if(m.t === 'seg') onSeg(m);
    else if(m.t === 'enrolled') endRecording(m.ok, 'לא שמעתי מספיק דיבור. צריך להתקרב לטאבלט ולנסות שוב.');
    else if(m.t === 'cfg'){ cfg = m.cfg; buildLive() }
    else if(m.t === 'keep'){ if(m.data) store.set('rc-people', m.data); else localStorage.removeItem('rc-people') }
    else if(m.t === 'lag'){ lagAt = m.s > 3 ? Date.now() : 0; showStatus() }
    else if(m.t === 'error'){ console.error(m.text); if(!ready){ broken = true; say('זיהוי הדיבור לא עלה בטאבלט הזה (' + m.text + ')') } }
    else if(m.t === 'ready'){
      ready = true; const s = m.speed, pct = Math.round(s.load * 100);
      $('#about').textContent = `הכל פועל בטאבלט, בלי אינטרנט. עומס: ${pct}% (${s.ms} אלפיות השנייה, ליבות ${use.threads}+${use.beside}). מודל העברית: יעקב קולני ו־ivrit.ai, רישיון CC BY 4.0.`;
      slow = pct > 90; showStatus();
    }
  };
  send({t:'start', saved:store.get('rc-people', null), threads:use.threads, beside:use.beside});
}
function listen(){ send({t:'listen', on:started && !paused && page === 'live'}); showStatus() }
function showStatus(){
  if(broken) return;
  const s = $('#status'), late = started && Date.now() - lagAt < 6000;
  s.classList.toggle('lost', !ready); s.classList.toggle('paused', paused || !started);
  $('#stText').textContent = !ready ? 'עוד לא מוכן' : !started ? 'מוכן' : paused ? 'מושהה' : late ? 'מקשיב, באיחור' : 'מקשיב';
  $('#goBtn').disabled = !ready;
  if(ready && !goError) say(slow ? 'הטאבלט הזה איטי, והכתוביות עלולות לאחר. הטאבלט יבקש רשות להשתמש במיקרופון' : 'מוכן, גם בלי אינטרנט. הטאבלט יבקש רשות להשתמש במיקרופון');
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
  const had = navigator.serviceWorker && navigator.serviceWorker.controller;
  if(had) navigator.serviceWorker.oncontrollerchange = () => { if(!started && $('#bar').hidden) location.reload() };   // a new version just arrived
  if(!('serviceWorker' in navigator) || !window.caches) return say('הדפדפן הזה לא מתאים. צריך לפתוח בכרום, בכתובת שמתחילה ב־https.');
  try{ const r = await navigator.serviceWorker.register('sw.js', {updateViaCache:'none'}); r.update().catch(() => {}) }catch(e){ if(!navigator.serviceWorker.controller) return say('אין חיבור. בפעם הראשונה צריך אינטרנט.') }
  await navigator.serviceWorker.ready;
  if(!crossOriginIsolated && !sessionStorage.getItem('again')){ sessionStorage.setItem('again', 1); location.reload(); return }
  const list = await missing();
  if(list.length){
    const mb = Math.round(list.reduce((s, f) => s + f[1], 0) / 1e6), b = $('#goBtn');
    say(`הורדה חד־פעמית של ${mb} מ״ב. אחריה לא צריך אינטרנט.`); b.textContent = 'הורדה'; b.disabled = false;
    await new Promise(ok => b.onclick = ok);
    b.disabled = true; navigator.storage.persist && navigator.storage.persist();
    try{ await download(await missing()) }
    catch(e){ console.error(e); $('#bar').hidden = true; say(e.name === 'QuotaExceededError' ? 'אין מספיק מקום פנוי בטאבלט.' : 'ההורדה נעצרה. מנסה שוב בעוד רגע…'); setTimeout(prepare, 5000); return }
    b.textContent = 'התחלה'; b.onclick = go;
  }
  startWorker();
}

/* ---------- microphone ---------- */
async function mic(){
  if(ac && stream && stream.getAudioTracks()[0].readyState === 'live'){ await ac.resume(); return }
  stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1, echoCancellation:false, noiseSuppression:false, autoGainControl:true}});
  stream.getAudioTracks()[0].onended = micLost;
  if(ac) ac.close();
  ac = new AudioContext({sampleRate:16000});
  const code = `registerProcessor('pcm', class extends AudioWorkletProcessor{
    constructor(){ super(); this.b = new Int16Array(1024); this.n = 0 }
    process(inp){ const c = inp[0][0];
      if(c) for(let k = 0; k < c.length; k++){
        this.b[this.n++] = Math.max(-1, Math.min(1, c[k])) * 32767;
        if(this.n === 1024){ this.port.postMessage(this.b.slice()); this.n = 0 }
      }
      return true }
  })`;
  await ac.audioWorklet.addModule(URL.createObjectURL(new Blob([code], {type:'text/javascript'})));
  const node = new AudioWorkletNode(ac, 'pcm', {numberOfOutputs:0});
  node.port.onmessage = e => {
    if(recording){ let s = 0; for(const x of e.data) s += x * x; level = Math.sqrt(s / e.data.length) / 32768; drawWave() }
    if(ready && (recording || (started && !paused && page === 'live'))) worker.postMessage(e.data.buffer, [e.data.buffer]);
  };
  ac.createMediaStreamSource(stream).connect(node);
  await ac.resume();
}
function micLost(){
  started = false; goError = true; $('#go').hidden = false;
  $('#goTx').textContent = 'המיקרופון נעצר. צריך ללחוץ שוב על התחלה.'; listen();
}
async function awake(){ try{ await navigator.wakeLock.request('screen') }catch(e){} }
document.addEventListener('visibilitychange', () => { if(!document.hidden && started){ awake(); if(ac) ac.resume() } });
async function go(){
  try{ await mic() }
  catch(e){
    goError = true;
    $('#goTx').textContent = e.name === 'NotAllowedError' ? 'אין רשות להשתמש במיקרופון. צריך לאשר אותו בהגדרות האתר בדפדפן.' : 'לא הצלחתי להפעיל את המיקרופון (' + e.name + ')';
    return;
  }
  goError = false; started = true; $('#go').hidden = true; awake();
  if(!cfg.people.some(p => p.voice)) openSetup(); else listen();
}
$('#goBtn').onclick = go;

/* ---------- live captions ---------- */
function applySize(){
  const stick = nearBottom();
  document.documentElement.style.setProperty('--fs', SIZES[si] + 'px');
  $('#lvl').innerHTML = SIZES.map((s, k) => `<i class="${k <= si ? 'f' : ''}" style="height:${8 + k * 3.6}px"></i>`).join('');
  $('#smaller').disabled = si === 0; $('#bigger').disabled = si === SIZES.length - 1;
  store.set('rc-size', si); if(stick) toBottom();
}
function applyView(){
  const q = view === 'quad';
  feed.hidden = q; quad.hidden = !q;
  $('#vChat').setAttribute('aria-pressed', !q); $('#vQuad').setAttribute('aria-pressed', q);
  $('#jump').hidden = true; store.set('rc-view', view); if(!q) toBottom();
}
function buildLive(){
  $('#strip').innerHTML = cfg.people.map((p, i) =>
    `<span class="chip" id="chip${i}" style="--c:${COL[i]}"><span class="sw"></span>${esc(p.name)}${BARS}</span>`).join('') +
    `<span class="chip rd" id="chipR" style="--c:var(--cr)"><span class="sw"></span>${esc(cfg.reader.name)} · לא נרשם${BARS}</span>`;
  quad.innerHTML = cfg.people.map((p, i) =>
    `<div class="pane" id="pane${i}" style="--c:${COL[i]}"><span><span class="nm">${esc(p.name)}</span></span><p class="prev"></p><p class="tx"><span class="wait">עוד לא דיבר</span></p></div>`).join('');
  $('#hushName').textContent = cfg.reader.name;
}
function nearBottom(){ return feed.scrollHeight - feed.scrollTop - feed.clientHeight < 140 }
function toBottom(){ feed.scrollTop = feed.scrollHeight; $('#jump').hidden = true }
function newMsg(){
  const el = document.createElement('div'), nm = document.createElement('span'), tx = document.createElement('p');
  nm.className = 'nm'; tx.className = 'tx'; el.append(nm, tx); return el;
}
function onSeg(m){
  const key = epoch + ':' + m.id, parts = m.parts.filter(p => p.who !== 'reader');
  const els = segs.get(key) || [], stick = nearBottom();
  parts.forEach((p, k) => {
    const i = cfg.people.findIndex(x => x.id === p.who);
    let el = els[k];
    if(!el){ el = els[k] = newMsg(); if(k) els[k - 1].after(el); else feed.append(el) }
    el.className = 'msg' + (m.fin ? '' : ' partial');
    el.style.setProperty('--c', i < 0 ? 'var(--cr)' : COL[i]);
    el.firstChild.textContent = i < 0 ? 'לא מזוהה' : cfg.people[i].name;
    el.lastChild.textContent = p.text;
    if(i >= 0) updPane(i, key + ':' + k, p.text, !m.fin);
  });
  els.splice(parts.length).forEach(e => e.remove());
  if(m.fin) segs.delete(key); else segs.set(key, els);
  while(feed.children.length > 200) feed.firstElementChild.remove();
  if(stick) toBottom(); else if(view === 'chat' && parts.length) $('#jump').hidden = false;
  const last = m.fin ? null : m.parts[m.parts.length - 1];
  activity(new Set(last ? [last.who] : []), !!last && last.who === 'reader');
}
function updPane(i, key, text, live){
  const el = $('#pane' + i), tx = el.querySelector('.tx');
  if(el.dataset.k !== key){ if(el.dataset.k) el.querySelector('.prev').textContent = tx.textContent; el.dataset.k = key }
  tx.textContent = text; el.classList.toggle('partial', live);
}
function activity(on, reader){
  if(!cfg) return;
  cfg.people.forEach((p, i) => { for(const id of ['#chip', '#pane']) $(id + i).classList.toggle('on', on.has(p.id)) });
  $('#chipR').classList.toggle('on', reader); $('#hush').hidden = !reader;
}
$('#smaller').onclick = () => { if(si > 0){ si--; applySize() } };
$('#bigger').onclick = () => { if(si < SIZES.length - 1){ si++; applySize() } };
$('#vChat').onclick = () => { view = 'chat'; applyView() };
$('#vQuad').onclick = () => { view = 'quad'; applyView() };
$('#pause').onclick = () => {
  paused = !paused; $('#pauseTx').textContent = paused ? 'המשך' : 'השהיה';
  $('#pauseIco').innerHTML = paused ? '<path d="M8 5l11 7-11 7z"/>' : '<path d="M9 5v14M15 5v14"/>';
  activity(new Set(), false); listen();
};
$('#jump').onclick = toBottom;
feed.addEventListener('scroll', () => { if(nearBottom()) $('#jump').hidden = true });

/* ---------- participants ---------- */
function show(id){
  page = id;
  for(const s of ['live','setup','enroll']) $('#' + s).hidden = s !== id;
  $('#liveTools').hidden = $('#status').hidden = id !== 'live';
  listen();
}
const tag = ok => ok ? OK + 'קול שמור' : 'צריך להקליט קול';
function setTag(el, ok){ el.className = 'voice' + (ok ? ' ok' : ''); el.innerHTML = tag(ok) }
function renderRows(){
  $('#rows').innerHTML = draft.people.map((p, i) => `
    <div class="row" style="--c:${COL[i]}"><span class="sw"></span>
      <input type="text" id="pName${i}" data-i="${i}" maxlength="40" value="${esc(p.name)}" placeholder="שם הדובר" aria-label="שם דובר ${i + 1}">
      <span class="voice ${p.voice ? 'ok' : ''}">${tag(p.voice)}</span>
      <button class="btn ghost" data-del="${i}" aria-label="הסרת ${esc(p.name)}" ${draft.people.length < 2 ? 'disabled' : ''}><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg></button>
    </div>`).join('');
  $('#addRow').hidden = draft.people.length >= 4;
  $('#readerName').value = draft.reader.name; setTag($('#readerVoice'), draft.reader.voice);
  $('#remember').checked = draft.remember;
}
function openSetup(){
  draft = JSON.parse(JSON.stringify(cfg));
  if(!draft.people.length) draft.people.push({id:newId(), name:'', voice:false});
  send({t:'discard'}); renderRows(); show('setup');
}
$('#rows').addEventListener('input', e => {
  const p = draft.people[e.target.dataset.i]; if(!p) return;
  p.name = e.target.value; p.voice = false; setTag(e.target.nextElementSibling, false);
});
$('#rows').addEventListener('click', e => {
  const b = e.target.closest('[data-del]'); if(b){ draft.people.splice(+b.dataset.del, 1); renderRows() }
});
$('#addRow').onclick = () => { draft.people.push({id:newId(), name:'', voice:false}); renderRows(); $('#pName' + (draft.people.length - 1)).focus() };
$('#readerName').oninput = e => { draft.reader.name = e.target.value; draft.reader.voice = false; setTag($('#readerVoice'), false) };
$('#remember').onchange = e => { draft.remember = e.target.checked };
$('#people').onclick = () => { if(ready) openSetup() };
$('#cancelSetup').onclick = () => { send({t:'discard'}); show('live') };

/* ---------- recording each voice ---------- */
const SECONDS = 9;
$('#wave').innerHTML = '<span></span>'.repeat(28);
function drawWave(){
  [...$('#wave').children].forEach((b, i) => {
    b.style.height = 12 + Math.min(1, level * 9) * 78 * (.45 + .55 * Math.random()) * Math.sin((i + 1) / 29 * Math.PI) + 'px' });
}
function wave(cls){ $('#wave').className = 'wave ' + cls; [...$('#wave').children].forEach(b => b.style.height = '') }
$('#toEnroll').onclick = () => {
  draft.people.forEach((p, i) => { p.name = p.name.trim() || 'דובר ' + (i + 1) });
  draft.reader.name = draft.reader.name.trim() || 'הקורא';
  queue = [...draft.people.map((p, i) => ({p, c:COL[i]})), {p:draft.reader, c:'var(--cr)', r:true}];
  qi = 0; renderStep(); show('enroll');
};
function renderStep(){
  $('#steps').innerHTML = queue.map((q, k) =>
    `<span class="chip ${k < qi ? 'done' : ''} ${k === qi ? 'cur' : ''}" style="--c:${q.c}"><span class="sw"></span>${esc(q.p.name)}${k < qi ? OK : ''}</span>`).join('');
  wave('');
  const end = qi >= queue.length, q = queue[qi];
  $('#eWho').hidden = end; $('#skip').hidden = end || !q.p.voice;
  $('#rec').classList.toggle('recbtn', !end); $('#rec').classList.toggle('primary', end);
  if(end){
    $('#eSay').textContent = 'הכל מוכן. אפשר להתחיל לדבר.';
    $('#eWhy').textContent = 'הכתוביות יופיעו עם השם של מי שמדבר.';
    $('#recTx').textContent = 'להתחיל כתוביות'; return;
  }
  $('#eWho').style.setProperty('--c', q.c); $('#eWho').textContent = q.p.name;
  $('#eSay').textContent = q.r
    ? `להקריא בקול: "שלום, קוראים לי ${q.p.name}. היום יום יפה, ואת הקול שלי לא צריך לרשום כאן על המסך."`
    : `להגיד בקול: "שלום, קוראים לי ${q.p.name}. היום אנחנו יושבים ביחד בבית, מדברים, שותים קפה ומספרים מה שלומנו."`;
  $('#eWhy').textContent = `רק ${q.p.name}, בלי שאחרים מדברים. ההקלטה נמשכת ${SECONDS} שניות.`;
  $('#recTx').textContent = 'הקלטה';
}
$('#rec').onclick = async () => {
  if(recording || waiting) return;
    if(qi >= queue.length){ send({t:'save', cfg:draft}); show('live'); return }
  try{ await mic() }catch(e){ $('#eWhy').textContent = 'המיקרופון לא זמין (' + e.name + ')'; return }
  recording = true; $('#skip').hidden = true; wave('rec live');
  send({t:'enroll', id:queue[qi].p.id});
  let left = SECONDS; $('#recTx').textContent = `מקשיב… ${left}`;
  timer = setInterval(() => {
    if(--left > 0){ $('#recTx').textContent = `מקשיב… ${left}`; return }
    clearInterval(timer); $('#recTx').textContent = 'בודק…'; send({t:'enroll_stop'});
  }, 1000);
};
function endRecording(ok, why){
  if(!recording) return;
  recording = false; clearInterval(timer);
  if(!ok){ wave(''); $('#recTx').textContent = 'הקלטה חוזרת'; $('#eWhy').textContent = why; $('#skip').hidden = !queue[qi].p.voice; return }
  queue[qi].p.voice = true; wave('ok'); $('#recTx').textContent = 'נקלט'; waiting = true;
  setTimeout(() => { waiting = false; qi++; renderStep() }, 900);
}
$('#skip').onclick = () => { if(!recording && !waiting){ qi++; renderStep() } };

/* ---------- start ---------- */
applySize(); applyView(); showStatus(); prepare();
}
