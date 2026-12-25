/* How deep is the voice? Measures the pitch 100 times a second and marks the stretches of speech that belong to the deep voice.
   Two settings: LINE, the pitch in Hz a deep voice goes under; SHARE, how much of the speech (0 to 1) has to be under it. */
let LINE = 130, SHARE = .4;
let STEADY = 14, INSIDE = 60;             // evidence needed to change speaker at a pause, and in the middle of a word
class Depth {
  constructor(){
    this.z = new Float64Array(8); this.tail = new Float64Array(48); this.y = new Float64Array(8192); this.n = 0; this.left = 0;
    this.k = 0; this.first = 0; this.hz = []; this.quiet = []; this.recent = []; this.floor = 0; this.top = 0;
  }
  push(x){                                // sound as numbers from -1 to 1, 16,000 a second
    const a = new Float64Array(48 + x.length), z = this.z; a.set(this.tail);
    for(let i = 0; i < x.length; i++){    // cut everything under 75 Hz: mains hum, rumble
      let v = x[i];
      for(let s = 0; s < 2; s++){ const [b, a1, a2] = CUT[s], j = s * 2, o = b * v + z[j]; z[j] = -2 * b * v - a1 * o + z[j + 1]; z[j + 1] = b * v - a2 * o; v = o }
      a[48 + i] = v;
    }
    this.tail = a.slice(-48);
    let i = this.left;
    for(; i < x.length; i += 4){          // keep every 4th sample of a smoothed copy
      let s = 0; for(let t = 0; t < 49; t++) s += SOFT[t] * a[i + t];
      if(this.n === this.y.length){ const keep = this.n - 1024; this.y.copyWithin(0, keep); this.n = 1024; this.at0 = (this.at0 || 0) + keep }
      this.y[this.n++] = s;
    }
    this.left = i - x.length;
    while((this.k * 40) - (this.at0 || 0) + SPAN + 64 <= this.n) this.frame();
  }
  frame(){
    const p = this.k * 40 - (this.at0 || 0), y = this.y; let e = 0, m = 0;
    for(let i = 0; i < SPAN + 64; i++) m += y[p + i]; m /= SPAN + 64;
    for(let i = 0; i < SPAN; i++) e += (y[p + i] - m) ** 2;
    let el = 0; for(let i = 9; i < 9 + SPAN; i++) el += (y[p + i] - m) ** 2;
    let best = -1; const r = this.r = this.r || new Float64Array(64);
    for(let l = 9; l < 64; l++){
      let s = 0; for(let i = 0; i < SPAN; i++) s += (y[p + i] - m) * (y[p + i + l] - m);
      r[l] = s / Math.sqrt(e * el + 1e-15); el += (y[p + l + SPAN] - m) ** 2 - (y[p + l] - m) ** 2;
    }
    const tops = [];
    for(let l = 10; l < 63; l++) if(r[l] > r[l - 1] && r[l] >= r[l + 1]){
      const d = (r[l - 1] - r[l + 1]) / (2 * (r[l - 1] - 2 * r[l] + r[l + 1]) - 1e-12), h = r[l] - .25 * (r[l - 1] - r[l + 1]) * d;
      tops.push([l + d, h]); if(h > best) best = h;
    }
    const w = this.recent; w.push(e); if(w.length > 500) w.shift();
    if(this.k % 20 === 0 || w.length < 20){ const s = Float64Array.from(w).sort(); this.floor = s[s.length * .1 | 0]; this.top = s[s.length * .95 | 0] }
    const loud = e > 5 * this.floor && e > .003 * this.top, t = best > .6 && loud && tops.find(t => t[1] >= .88 * best);
    this.hz.push(t ? 4000 / t[0] : 0); this.quiet.push(!loud); this.k++;
    if(this.hz.length > 6000){ this.hz.splice(0, 3000); this.quiet.splice(0, 3000); this.first += 3000 }
  }
  /* The stretches between two moments (seconds since the start): [{deep, from, to}] */
  split(from, to, him, steady = STEADY){                   // him(i): evidence that moment i (10 ms steps) is the recorded man; without it the two settings decide
    const a = Math.max(this.first, from * 100 | 0), b = Math.min(this.k, Math.ceil(to * 100)), n = b - a; if(n < 1) return [{deep: false, from, to}];
    const low = .5 / SHARE, high = .5 / (1 - SHARE), back = new Uint8Array(n * 2); let O = 0, D = 0;
    for(let i = 0; i < n; i++){
      const f = this.hz[a + i - this.first], q = this.quiet[a + i - this.first], c = q ? steady : INSIDE;
      let o = O, d = D, x = him ? (q ? 0 : him(a + i, f)) : f ? f < LINE ? low : -high : 0; if(D - c > O){ o = D - c; back[i * 2] = 1 } if(O - c > D){ d = O - c; back[i * 2 + 1] = 1 }
      O = o; D = d + x;
    }
    let s = D > O ? 1 : 0; const out = []; let end = n;
    for(let i = n - 1; i >= 0; i--) if(back[i * 2 + s]){ out.unshift({deep: !!s, from: (a + i) / 100, to: (a + end) / 100}); end = i; s ^= 1 }
    out.unshift({deep: !!s, from: a / 100, to: (a + end) / 100}); return out;
  }
  now(){                                  // for the settings screen: the voice heard last, its typical pitch and its share under the line
    const n = this.k / 100, v = this.split(n - 4, n).pop(), h = this.hz.slice(Math.max(0, (v.from * 100 | 0) - this.first)).filter(f => f); if(h.length < 20) return null;
    const s = h.slice().sort((x, y) => x - y); return {hz: s[s.length >> 1], share: h.filter(f => f < LINE).length / h.length, deep: v.deep};
  }
}
const SPAN = 160;
const SOFT = (() => { const k = Array.from({length: 49}, (_, i) => { const t = (i - 24) / 8; return (t ? Math.sin(Math.PI * t) / Math.PI / t : 1) * (.54 - .46 * Math.cos(Math.PI * i / 24)) }), s = k.reduce((a, b) => a + b); return k.map(v => v / s) })();
const CUT = [.5411961, 1.3065630].map(q => { const w = 2 * Math.PI * 75 / 16000, c = Math.cos(w), g = Math.sin(w) / (2 * q); return [(1 + c) / 2 / (1 + g), -2 * c / (1 + g), (1 - g) / (1 + g)] });
