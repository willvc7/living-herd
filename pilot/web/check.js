// 把網頁規則的軌跡輸出成 GPS 格式（每秒一格、公尺），交給 web_check.py 用同一套檢驗核對。
const fs = require('fs'), { Herd } = require('./herd.js');
const [, , out, follow, seed0] = process.argv; let s = +seed0 * 7919 + 1;
const rand = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const M = 5 / 3, T = 10800, N = 26, h = new Herd(N, 34 / M, 34 / M, { up: .015, down: .12 }, +follow, rand), a = new Float32Array(T * N * 2);
for (let t = 0; t < T; t++) { h.all.forEach((b, i) => { a[(t * N + i) * 2] = b.x * M; a[(t * N + i) * 2 + 1] = b.y * M; }); for (let k = 0; k < 5; k++) h.step(); }
fs.writeFileSync(out, Buffer.from(a.buffer));
