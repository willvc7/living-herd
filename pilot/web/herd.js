// 數位狒狒群的規則。狀態轉換來自影片標註（model.py），跟隨來自野外 GPS。每 0.2 秒更新一次，距離單位是體長。
const STATES = ['休息', '移動', '進食', '社交'];
const REL = [1, 0, 2.06, .49];                       // 各狀態的起步率（相對於休息）
const OTHER = [[0, 0, .0020, .0042], null, [.0344, 0, 0, .0012], [.0178, 0, .0001, 0]];
const STOP_TO = [.831, 0, .070, .099];
const SPEEDS = [.09, .22, .34, .45, .59, .77, .99, 1.29, 1.64, 2.81];
const DT = .2, NEAR = 3;                             // 影響範圍（體長）
const FADE = 5, LAST = 20;                           // 影響按 exp(-秒/5) 遞減，20 秒後忽略；依野外 GPS（cause_fit.py）

class Herd {
  constructor(n, w, h, scene, follow, rand = Math.random) {
    Object.assign(this, { w, h, rand, follow, t: 0, share: .25, links: [], starts: [] });
    this.setScene(scene);
    this.dir = rand() * 6.283;
    this.all = [];
    this.resize(n);
  }
  gauss() { return Math.sqrt(-2 * Math.log(1 - this.rand())) * Math.cos(6.283 * this.rand()); }
  setScene(s) { this.up = s.up; this.down = s.down; }
  resize(n) {
    if (!this.all.length) {
      const k = Math.max(3, Math.round(n / 7));
      this.spots = Array.from({ length: k }, () => [this.rand() * this.w, this.rand() * this.h]);
    }
    while (this.all.length < n) {
      const c = this.spots[Math.floor(this.rand() * this.spots.length)];
      const u = this.rand(), moving = this.up / (this.up + this.down);
      const b = { x: c[0] + this.gauss() * 2, y: c[1] + this.gauss() * 2, a: this.rand() * 6.283, v: 0,
        s: u < moving ? 1 : u < moving + .06 ? 2 : u < moving + .22 ? 3 : 0, on: -99, alarm: 0, size: .8 + this.rand() * .4, by: null };
      if (b.s === 1) this.head(b);
      this.wrap(b); this.all.push(b);
    }
    this.all.length = n;
    this.links = this.links.filter(l => this.all.includes(l.from) && this.all.includes(l.to));
  }
  head(b) {
    b.v = SPEEDS[Math.floor(this.rand() * 10)];
    b.a = this.rand() < .55 ? this.dir + this.gauss() * .6 : this.rand() * 6.283;
  }
  wrap(b) {
    const m = 1.2, W = this.w + 2 * m, H = this.h + 2 * m;
    b.x = ((b.x + m) % W + W) % W - m; b.y = ((b.y + m) % H + H) % H - m;
  }
  start(b, cause) {
    b.s = 1; this.head(b); b.on = this.t; b.by = cause;
    this.starts.push({ t: this.t, follow: !!cause });
    if (cause) this.links.push({ from: cause, to: b, t: this.t });
    // 記下起步當下誰在附近；之後牠們比較容易跟著動，影響隨時間遞減
    b.audience = new Set(this.all.filter(o => o !== b && Math.hypot(o.x - b.x, o.y - b.y) < NEAR));
  }
  startle(x, y, r = 4) {
    for (const b of this.all) if (Math.hypot(b.x - x, b.y - y) < r) b.alarm = this.t + 3;
  }
  separate() {                                       // 只為了畫面不重疊，不影響起步規則
    const A = this.all;
    for (let i = 0; i < A.length; i++) for (let j = i + 1; j < A.length; j++) {
      const dx = A[i].x - A[j].x, dy = A[i].y - A[j].y, d = Math.hypot(dx, dy) || .01;
      if (d < 1) { const k = (1 - d) * .12 / d; A[i].x += dx * k; A[i].y += dy * k; A[j].x -= dx * k; A[j].y -= dy * k; }
    }
  }
  step() {
    this.t += DT;
    this.dir += this.gauss() * .02;
    const leaders = this.all.filter(b => this.t - b.on > .39 && this.t - b.on < LAST + .01 && b.audience);
    const base = this.up / (1 + this.follow * this.share);
    let idle = 0, exposed = 0;
    const go = [];
    for (const b of this.all) {
      if (b.s === 1) {
        if (this.rand() < this.down * DT) {
          let u = this.rand(); b.s = u < STOP_TO[0] ? 0 : u < STOP_TO[0] + STOP_TO[2] ? 2 : 3; b.v = 0;
        }
        continue;
      }
      let lead = null;                                // 附近最近起步的同伴，影響最強
      for (const l of leaders) if (l.audience.has(b) && (!lead || l.on > lead.on)) lead = l;
      const pull = lead ? Math.exp((lead.on - this.t) / FADE) : 0;
      idle++; exposed += pull;
      const own = base * REL[b.s], extra = own * this.follow * pull, fear = b.alarm > this.t ? .25 : 0;
      const u = this.rand() / DT;
      if (u < own + extra + fear) {
        // 只有落在「多出來的機率」裡的起步，才算由同伴引起
        go.push([b, u >= own && u < own + extra ? lead : null]);
      } else {
        let v = this.rand(), c = 0;
        for (const k of [0, 2, 3]) { const r = OTHER[b.s][k] * DT; if (v >= c && v < c + r) { b.s = k; break; } c += r; }
      }
    }
    go.forEach(([b, by]) => this.start(b, by));
    if (idle) this.share += (exposed / idle - this.share) * .01;
    for (const b of this.all) if (b.s === 1) { b.x += Math.cos(b.a) * b.v * DT; b.y += Math.sin(b.a) * b.v * DT; }
    this.separate(); this.all.forEach(b => this.wrap(b));

    this.links = this.links.filter(l => this.t - l.t < 5);
    while (this.starts.length && this.t - this.starts[0].t > 60) this.starts.shift();
  }
}
if (typeof module !== 'undefined') module.exports = { Herd, STATES };
