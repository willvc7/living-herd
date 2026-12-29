"""事後檢查：套用真實各段起步數、移動時間與圍欄大小後，各規則有多常產生像真實這麼低的超額？"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys
import numpy as np
from scipy import stats
import pig, pig_power as pp
from contagion import analyse_video

RULES = {'各走各的': (0, 0), '跟隨5秒 3倍': (2, 5), '跟隨10秒 2倍': (1, 10), '跟隨10秒 3.5倍': (2.5, 10)}


def simulate(rng, up, down, pen, beta, last):
    dt, T, N = .5, 600, 8; S = np.zeros((T, N), int); P = np.empty((T, N, 2)); s = np.zeros(N, int)
    p = rng.random((N, 2)) * pen; v = np.zeros((N, 2)); rec = []; own = up * np.exp(rng.normal(0, .5, N))
    for t in range(T):
        S[t], P[t] = s, p; e = np.zeros(N, bool); rec = [r for r in rec if t - r[0] <= last * 2]
        for _, nb in rec: e |= nb
        u = rng.random(N); go = (s == 0) & (u < own * (1 + beta * e) * dt); halt = (s == 1) & (u < down * dt)
        for i in np.flatnonzero(go):
            nb = ((p - p[i]) ** 2).sum(1) < 2.25; nb[i] = False; rec.append((t, nb)); a = rng.uniform(0, 6.283); v[i] = .5 * np.cos(a), .5 * np.sin(a)
        s[go], s[halt] = 1, 0; p = p + v * (s == 1)[:, None] * dt
        out = (p < 0) | (p > pen); v[out] *= -1; p = np.clip(p, 0, pen)
    return S, P


def job(a):
    rule, c, (n, down, pen), reps = a; rng = np.random.default_rng([c, list(RULES).index(rule)])
    lo, hi = 0., .3                                        # 調整基礎率，使總起步數與真實相同
    for _ in range(7):
        m = (lo + hi) / 2
        k = np.mean([((q[1:] == 1) & (q[:-1] == 0)).sum() for q in (simulate(rng, m, down, pen, *RULES[rule])[0] for _ in range(6))])
        lo, hi = (m, hi) if k < n else (lo, m)
    out = []
    for _ in range(reps):
        q = simulate(rng, (lo + hi) / 2, down, pen, *RULES[rule]); r = []
        for w in (pig.MAIN, pig.LATE):
            x = analyse_video(*q, 1, w); r += [((x[:, 0] - x[:, 1]) - (x[:, 2] - x[:, 3])).sum(), len(x)]
        out.append(r)
    return out


if __name__ == '__main__':
    reps = int(sys.argv[1]); RUN = sys.argv[2:] or list(RULES); par, real = [], []
    for f in sorted(pig.OUT.glob('*output.json')):
        S, P, _ = pig.load(f); a, b = S[:-1], S[1:]
        n = ((a == 0) & (b == 1)).sum(); down = ((a == 1) & (b == 0)).sum() / max((a == 1).sum() * .5, 1)
        par.append((n, down, np.ptp(P.reshape(-1, 2), axis=0)))
        real.append([v for w in (pig.MAIN, pig.LATE) for x in [analyse_video(S, P, 1, w)] for v in (((x[:, 0] - x[:, 1]) - (x[:, 2] - x[:, 3])).sum(), len(x))])
    real = np.array(real); ex = lambda z: np.stack([z[..., 0].sum(-1) / z[..., 1].sum(-1), z[..., 2].sum(-1) / z[..., 3].sum(-1)], -1)
    r0 = ex(real); print('圍欄(體長)', np.median([p[2] for p in par], 0).round(1), '真實超額', r0.round(3))
    jobs = [(r, c, par[c], reps) for r in RUN for c in range(12)]
    with ProcessPoolExecutor(4) as e: res = np.array(list(e.map(job, jobs)))
    for i, r in enumerate(RUN):
        z = res[i * 12:(i + 1) * 12].transpose(1, 0, 2); e = ex(z); D = z[..., [0, 2]]
        t = D.mean(1) / (D.std(1, ddof=1) / 12 ** .5); sig = (t > stats.t.ppf(.95, 11)).mean(0)
        print(f'{r:12} 事件 {z[..., 1].sum(1).mean():.0f} 超額 {e.mean(0).round(3)} 判定率 {sig.round(2)} 低於或等於真實：主要 {(e[:, 0] <= r0[0]).mean():.3f} 延後 {(e[:, 1] <= r0[1]).mean():.3f} 兩者皆是 {(e <= r0).all(1).mean():.3f}')
