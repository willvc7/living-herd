// 重播與接手的檢查：node web/replay_check.js
const fs = require('fs'), path = require('path'), assert = require('assert'); const { Replay } = require('./replay.js');
const CLIPS = new Function(fs.readFileSync(path.join(__dirname, 'clips.js'), 'utf8') + ';return CLIPS')();
for (const c of CLIPS) {
  const r = new Replay(c); let starts = 0, linked = 0, jump = 0; const p = new Map();
  while (!r.done) { r.step(); starts += r.all.filter(b => b.on === r.t).length; linked += r.links.filter(l => l.t === r.t).length;
    for (const b of r.all) { assert(b.x >= 0 && b.x <= c.w && b.y >= 0 && b.y <= c.h); const q = p.get(b.id); if (q && q[2] === r.n - 1) jump = Math.max(jump, Math.hypot(b.x - q[0], b.y - q[1])); p.set(b.id, [b.x, b.y, r.n]); } }
  assert.equal(starts, c.starts.length); assert.equal(linked, c.starts.filter(s => s[2] >= 0).length);
  const at = new Map(r.all.map(b => [b.id, [b.x, b.y, b.s]])); let seed = 1; const h = r.hand(1, c.w + 4, c.h, 2, 0, () => (seed = seed * 16807 % 2147483647) / 2147483647);
  for (const b of h.all) { const q = at.get(b.id); assert(Math.abs(b.x - q[0] - 2) < 1e-9 && b.y === q[1] && b.s === q[2]); }
  const n0 = h.starts.length, m0 = h.all.length; for (let i = 0; i < 300; i++) h.step(); assert.equal(h.all.length, m0); assert(h.all.every(b => Number.isFinite(b.x + b.y + b.a)));
  console.log(c.id, '起步', starts, '連線', linked, '每步最大位移(體長)', jump.toFixed(2), '接手', m0, '隻', '接手 60 秒後最近一分鐘起步', h.starts.filter(s => h.t - s.t <= 60).length, '原片前', n0);
}
