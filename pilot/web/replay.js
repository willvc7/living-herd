// 重播真實軌跡；介面與 Herd 相同（all、links、starts、step），隨時可以交給規則接手。
if (typeof require !== 'undefined' && typeof Herd === 'undefined') globalThis.Herd = require('./herd.js').Herd;
class Replay {
  constructor(clip) {
    Object.assign(this, { clip, w: clip.w, h: clip.h, t: 0, n: 0, links: [], starts: [], real: true });
    const b = Uint8Array.from(atob(clip.xy), c => c.charCodeAt(0));
    this.xy = new Int16Array(b.buffer); this.last = (clip.frames - 1) * 2;      // 每格 0.4 秒，每步 0.2 秒
    this.cast = Array.from({ length: clip.n }, (_, i) => ({ id: i + 1, x: 0, y: 0, a: i * 2.4 % 6.283, v: 0, s: 0, on: -99, alarm: 0, size: .85 + (i * 37 % 30) / 100, by: null, audience: new Set() }));
    this.cast.forEach((c, i) => {                                               // 一開始的朝向取自牠第一次明顯移動的方向
      let p = null; for (let f = 0; f < clip.frames; f++) { const q = this.at(i, f); if (!q) continue; if (!p) p = q; else if (Math.hypot(q[0] - p[0], q[1] - p[1]) > .5) { c.a = Math.atan2(q[1] - p[1], q[0] - p[0]); break; } }
    });
    this.place();
  }
  at(i, f) { const k = (Math.max(0, Math.min(this.clip.frames - 1, f)) * this.clip.n + i) * 2; return this.xy[k] < 0 ? null : [this.xy[k] / 100, this.xy[k + 1] / 100]; }
  place() {
    const f = this.n >> 1, half = this.n & 1; this.all = [];
    this.cast.forEach((c, i) => {
      const p = this.at(i, f), q = this.at(i, f + half); if (!p && !q) return;
      const u = p || q, v = q || p; c.x = (u[0] + v[0]) / 2; c.y = (u[1] + v[1]) / 2; c.s = +this.clip.s[f * this.clip.n + i];
      const r = this.at(i, f - 1) || u, z = this.at(i, f + 1) || v, dx = z[0] - r[0], dy = z[1] - r[1], d = Math.hypot(dx, dy); c.v = d / .8;
      if (c.s === 1 && d > .15) { const e = Math.atan2(dy, dx) - c.a; c.a += Math.atan2(Math.sin(e), Math.cos(e)) * .35; }
      this.all.push(c);
    });
  }
  get done() { return this.n >= this.last; }
  step() {
    if (this.done) return;
    this.n++; this.t += .2; this.place();
    for (const [t, j, lead] of this.clip.starts) if (t === this.n) {
      const b = this.cast[j], by = lead < 0 ? null : this.cast[lead]; b.on = this.t; b.by = by;
      b.audience = new Set(this.all.filter(o => o !== b && Math.hypot(o.x - b.x, o.y - b.y) < 3));
      this.starts.push({ t: this.t, follow: !!by }); if (by) this.links.push({ from: by, to: b, t: this.t });
    }
    this.links = this.links.filter(l => this.t - l.t < 5);
  }
  // 規則從此刻的位置、行為與剛起步的影響接手；dx、dy 是畫面留白造成的平移
  hand(follow, w, h, dx, dy, rand) {
    const H = new Herd(0, w, h, { up: this.clip.up, down: this.clip.down }, follow, rand);
    H.all = this.all; H.t = this.t; H.links = this.links; H.starts = this.starts;
    const mv = H.all.filter(b => b.s === 1); if (mv.length) H.dir = Math.atan2(mv.reduce((s, b) => s + Math.sin(b.a), 0), mv.reduce((s, b) => s + Math.cos(b.a), 0));
    for (const b of H.all) { b.x += dx; b.y += dy; b.v = b.s === 1 ? Math.min(3.55, Math.max(.15, b.v)) : 0; }
    return H;
  }
}
if (typeof module !== 'undefined') module.exports = { Replay };
