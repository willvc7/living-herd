// 動物作曲家：群體的起步、跟隨與行為直接變成聲音。沒有預錄音檔。
const SCALE = [0, 3, 5, 7, 10];                      // 小調五聲音階，任何兩音同時響都不刺耳
class Composer {
  constructor() { this.on = false; this.vol = .6; }
  static note(id) { const k = (id * 7) % 15; return 146.83 * 2 ** ((SCALE[k % 5] + 12 * Math.floor(k / 5)) / 12); }   // 每隻固定一個音高
  start() {
    if (!this.ctx) {
      const c = this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      const m = this.master = c.createGain(), k = c.createDynamicsCompressor(); m.connect(k).connect(c.destination);
      const d = c.createDelay(1), f = c.createGain(), lp = c.createBiquadFilter(); d.delayTime.value = .4; f.gain.value = .38; lp.frequency.value = 1800;
      this.wet = c.createGain(); this.wet.gain.value = .5; this.wet.connect(d); d.connect(lp).connect(f).connect(d); lp.connect(m);
      this.padF = c.createBiquadFilter(); this.padF.frequency.value = 200; this.pad = c.createGain(); this.pad.gain.value = 0; this.padF.connect(this.pad).connect(m);
      for (const q of [73.42, 73.7, 110]) { const o = c.createOscillator(); o.type = 'sawtooth'; o.frequency.value = q; o.connect(this.padF); o.start(); }
      const n = this.noise = c.createBuffer(1, c.sampleRate * .05, c.sampleRate), a = n.getChannelData(0); for (let i = 0; i < a.length; i++) a[i] = (Math.random() * 2 - 1) * (1 - i / a.length) ** 3;
    }
    this.on = true; this.ctx.resume(); this.volume(this.vol);
  }
  stop() { this.on = false; this.ctx?.suspend(); }
  volume(v) { this.vol = v; this.master?.gain.setTargetAtTime(v, this.ctx.currentTime, .05); }
  tone(f, t, pan, gain, len, type = 'triangle') {
    const c = this.ctx, o = c.createOscillator(), g = c.createGain(), p = c.createStereoPanner(); o.type = type; o.frequency.value = f; p.pan.value = Math.max(-.9, Math.min(.9, pan));
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(gain, t + .008); g.gain.exponentialRampToValueAtTime(.0008, t + len); o.connect(g).connect(p); p.connect(this.master); p.connect(this.wet); o.start(t); o.stop(t + len + .05);
  }
  // 每 0.2 秒呼叫一次；fresh 是這一步剛起步的個體
  tick(herd, fresh, scared) {
    if (!this.on || !this.ctx || this.ctx.state !== 'running') return;
    const c = this.ctx, t = Math.ceil((c.currentTime + .02) / .1) * .1, pan = b => b.x / herd.w * 2 - 1, N = herd.all.length || 1;   // 對齊 0.1 秒的格線
    let mv = 0; const soc = [], eat = []; for (const b of herd.all) b.s === 1 ? mv++ : b.s === 3 ? soc.push(b) : b.s === 2 && eat.push(b);
    this.pad.gain.setTargetAtTime(.05 + .05 * (1 - mv / N), c.currentTime, .8); this.padF.frequency.setTargetAtTime(180 + 1400 * mv / N, c.currentTime, .8);
    fresh.slice(0, 5).forEach((b, i) => {
      const at = t + i * .1;
      if (b.by) { this.tone(Composer.note(b.by.id), at, pan(b.by), .1, .5); this.tone(Composer.note(b.id), at + .2, pan(b), .2, 1.1); }
      else this.tone(Composer.note(b.id), at, pan(b), .2, 1.1);
    });
    if (soc.length && Math.random() < Math.min(.25, soc.length * .02)) { const b = soc[Math.floor(Math.random() * soc.length)]; this.tone(Composer.note(b.id) * 4, t, pan(b), .025, .25, 'sine'); }
    if (eat.length && Math.random() < Math.min(.4, eat.length * .06)) { const b = eat[Math.floor(Math.random() * eat.length)], s = c.createBufferSource(), g = c.createGain(), p = c.createStereoPanner(); s.buffer = this.noise; g.gain.value = .12; p.pan.value = Math.max(-.9, Math.min(.9, pan(b))); s.connect(g).connect(p).connect(this.master); s.start(t); }
    if (scared) this.tone(55, t, 0, .5, .9, 'sine');
  }
}
if (typeof module !== 'undefined') module.exports = { Composer };
