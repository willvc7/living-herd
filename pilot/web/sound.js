// 動物作曲家：群體的起步、跟隨與行為直接變成聲音。沒有預錄音檔。
const SCALE = [0, 3, 5, 7, 10];                      // D 小調五聲音階，和下面四個和弦都合
const CHORDS = [[73.42, 146.83, 174.61, 220], [58.27, 146.83, 174.61, 233.08], [87.31, 130.81, 174.61, 220], [65.41, 130.81, 164.81, 196]];   // Dm、B♭、F、C，每兩小節換一個
const STEP = .15;                                    // 十六分音符，等於每分鐘 100 拍
class Composer {
  constructor() { this.on = false; this.vol = .6; }
  static note(id) { const k = (id * 7) % 15; return 146.83 * 2 ** ((SCALE[k % 5] + 12 * Math.floor(k / 5)) / 12); }   // 每隻固定一個音高
  start(ctx) {
    if (!this.ctx) {
      const c = this.ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
      const m = this.master = c.createGain(), k = c.createDynamicsCompressor(); k.threshold.value = -16; m.connect(k).connect(c.destination);
      const len = c.sampleRate * 2.2, ir = c.createBuffer(2, len, c.sampleRate); for (const q of [0, 1]) { const a = ir.getChannelData(q); for (let i = 0; i < len; i++) a[i] = (Math.random() * 2 - 1) * (1 - i / len) ** 3; }
      const v = c.createConvolver(); v.buffer = ir; this.wet = c.createGain(); this.wet.gain.value = .3; this.wet.connect(v).connect(m);
      this.padF = c.createBiquadFilter(); this.padF.frequency.value = 300; this.pad = c.createGain(); this.pad.gain.value = 0; this.padF.connect(this.pad); this.pad.connect(m); this.pad.connect(this.wet);
      this.voices = CHORDS[0].map((f, i) => { const o = c.createOscillator(); o.type = 'sawtooth'; o.frequency.value = f; o.detune.value = i * 4 - 6; o.connect(this.padF); o.start(); return o; });
      const n = this.noise = c.createBuffer(1, c.sampleRate * .06, c.sampleRate), a = n.getChannelData(0); for (let i = 0; i < a.length; i++) a[i] = (Math.random() * 2 - 1) * (1 - i / a.length) ** 3;
      this.zero = c.currentTime + .1; this.beat = 0; this.free = 0;
    }
    this.on = true; if (!ctx) this.ctx.resume(); this.volume(this.vol);
  }
  stop() { this.on = false; this.ctx?.suspend(); }
  volume(v) { this.vol = v; this.master?.gain.setTargetAtTime(v, this.ctx.currentTime, .05); }
  out(node, pan, wet) { const p = this.ctx.createStereoPanner(); p.pan.value = Math.max(-.9, Math.min(.9, pan)); node.connect(p); p.connect(this.master); if (wet) p.connect(this.wet); }
  tone(f, t, pan, gain, len, type = 'triangle', to = f) {
    const c = this.ctx, o = c.createOscillator(), g = c.createGain(); o.type = type; o.frequency.setValueAtTime(f, t); if (to !== f) o.frequency.exponentialRampToValueAtTime(to, t + len * .4);
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(gain, t + .006); g.gain.exponentialRampToValueAtTime(.0006, t + len); this.out(o.connect(g), pan, true); o.start(t); o.stop(t + len + .05);
  }
  hiss(t, pan, gain) { const s = this.ctx.createBufferSource(), g = this.ctx.createGain(); s.buffer = this.noise; g.gain.value = gain; this.out(s.connect(g), pan, false); s.start(t); }
  bell(f, t, pan, gain) { this.tone(f, t, pan, gain, 1.8, 'sine'); this.tone(f * 2, t, pan, gain * .45, 1.1, 'sine'); this.tone(f * 3, t, pan, gain * .2, .5, 'sine'); }
  // 每 0.2 秒呼叫一次；fresh 是這一步剛起步的個體
  tick(herd, fresh, scared, live = this.ctx?.state === 'running') {
    if (!this.on || !this.ctx || !live) return;
    const c = this.ctx, now = c.currentTime, pan = b => b.x / herd.w * 2 - 1, N = herd.all.length || 1;
    let mv = 0; const soc = [], eat = []; for (const b of herd.all) b.s === 1 ? mv++ : b.s === 3 ? soc.push(b) : b.s === 2 && eat.push(b);
    const go = Math.min(1, mv / N * 2.5);                                     // 四成在動就算全速
    this.pad.gain.setTargetAtTime(.05, now, .8); this.padF.frequency.setTargetAtTime(260 + 1300 * go, now, .8);
    // 拍子：固定的心跳；越多隻移動，節奏越密
    this.beat = Math.max(this.beat, Math.floor((now - this.zero) / STEP));
    for (; this.zero + this.beat * STEP < now + .4; this.beat++) {
      const t = this.zero + this.beat * STEP, s = this.beat % 16; if (t < now) continue;
      if (this.beat % 32 === 0) { const h = CHORDS[this.beat / 32 % 4]; this.root = h[0]; this.voices.forEach((o, i) => o.frequency.setTargetAtTime(h[i], t, .12)); }
      if (s % 8 === 0) this.tone(105, t, 0, .3 + .2 * go, .3, 'sine', 45);
      if (s % 8 === 4 && go > .25) this.hiss(t, .1, .1 + .15 * go);
      if (s % 4 === 2 && go > .1) this.hiss(t, -.2, .05 + .07 * go);
      if (this.root && (s === 0 || s === 6 || (go > .4 && s === 10) || (go > .7 && s === 14))) this.tone(this.root * (s === 14 ? 2 : 1), t, 0, .2, .5);
    }
    // 起步對齊拍子；各自起步是輕撥，接力是明亮的鐘聲：先帶頭、再跟隨
    let k = Math.max(this.free, Math.ceil((now + .02 - this.zero) / STEP));
    for (const b of [...fresh].sort((a, b) => !!b.by - !!a.by).slice(0, 4)) {
      const t = this.zero + k * STEP; if (t > now + 1) break;
      if (b.by) { this.bell(Composer.note(b.by.id) * 2, t, pan(b.by), .16); this.bell(Composer.note(b.id) * 2, t + 2 * STEP, pan(b), .24); this.bell(Composer.note(b.id) * 4, t + 3 * STEP, pan(b), .08); k += 2; }
      else { this.tone(Composer.note(b.id), t, pan(b), .1, .35); k++; }
    }
    this.free = k;
    if (soc.length && Math.random() < Math.min(.2, soc.length * .015)) { const b = soc[Math.floor(Math.random() * soc.length)]; this.tone(Composer.note(b.id) * 4, this.zero + k * STEP, pan(b), .02, .25, 'sine'); }
    if (eat.length && Math.random() < Math.min(.3, eat.length * .05)) { const b = eat[Math.floor(Math.random() * eat.length)]; this.hiss(this.zero + k * STEP, pan(b), .06); }
    if (scared) { this.tone(160, now + .02, 0, .7, 1.2, 'sine', 36); for (let i = 0; i < 8; i++) this.hiss(now + .05 + i * .05, i % 2 ? .6 : -.6, .3 - i * .03); }
  }
}
if (typeof module !== 'undefined') module.exports = { Composer };
