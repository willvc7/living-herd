"""看真實豬隻資料之前：12 段、每段 8 隻、5 分鐘、每秒 2 格的標註，分得出跟隨與受驚嗎？"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys
import numpy as np
from scipy import stats
from contagion import Config, analyse_video

HZ, T, N, PEN = 2, 600, 8, np.array([5.2, 1.7])          # 圍欄 5.8 x 1.9 m；體長以約 1.1 m 計
MAIN = Config(hz=HZ); LATE = replace(MAIN, recent=(5.5, 10.0))
RADII = (1.0, 1.5, 2.0)
RULES = {'各走各的': (0, 0, 0), '跟隨5秒 3倍': (2, 5, 0), '跟隨10秒 3.5倍': (2.5, 10, 0), '附近受驚 45%': (0, 0, .45)}


def simulate(rng, up, beta, last, phi, reach=1.5):
    dt = 1 / HZ; S = np.zeros((T, N), int); P = np.empty((T, N, 2))
    s = np.zeros(N, int); p = rng.random((N, 2)) * PEN; v = np.zeros((N, 2)); alarm = np.zeros(N)
    own = up * np.exp(rng.normal(0, .5, N)); rec = []
    for t in range(T):
        S[t], P[t] = s, p
        e = np.zeros(N, bool); rec = [r for r in rec if t - r[0] <= last * HZ]
        for _, nb in rec: e |= nb
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)
        if phi:                                           # 約一半被驚擾的個體會起步
            if rng.random() < phi * up * N * dt / (.53 * (d < reach).sum(1).mean()):
                alarm[d[rng.integers(N)] < reach] = t + 3 * HZ
        rate = own * (1 - phi) * (1 + beta * e) + .25 * (alarm > t)
        go = (s == 0) & (rng.random(N) < rate * dt); halt = (s == 1) & (rng.random(N) < .2 * dt)
        for i in np.flatnonzero(go):
            nb = d[i] < reach; nb[i] = False; rec.append((t, nb)); a = rng.uniform(0, 6.283); v[i] = .5 * np.cos(a), .5 * np.sin(a)
        s[go], s[halt] = 1, 0
        p = p + v * (s == 1)[:, None] * dt
        out = (p < 0) | (p > PEN); v[out] *= -1; p = np.clip(p, 0, PEN)
    return S, P


def job(a):
    rule, up, k = a
    q = simulate(np.random.default_rng([k, int(up * 1000), list(RULES).index(rule)]), up, *RULES[rule])
    return [analyse_video(*q, 1, replace(c, radius=r)) for r in RADII for c in (MAIN, LATE)]


def power(rows, size=12, studies=2000):
    D = np.array([((r[:, 0] - r[:, 1]) - (r[:, 2] - r[:, 3])).sum() for r in rows]); n = sum(map(len, rows))
    x = D[np.random.default_rng(1).integers(0, len(D), (studies, size))]
    t = x.mean(1) / np.maximum(x.std(1, ddof=1) / size ** .5, 1e-9)
    return f'{D.sum() / max(n, 1):+.3f}/{np.mean(t > stats.t.ppf(.95, size - 1)):4.0%}', n / len(rows) * size


if __name__ == '__main__':
    n = int(sys.argv[1]); jobs = [(r, u, k) for r in RULES for u in (.01, .03) for k in range(n)]
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, jobs, chunksize=10))
    print('每格：超額/判定率（12 段的研究）；主要窗 0.5-5 秒、延後窗 5.5-10 秒')
    for g in range(0, len(jobs), n):
        print(f'{jobs[g][0]} 起步率{jobs[g][1]}')
        for i, r in enumerate(RADII):
            a, b = (power([x[2 * i + j] for x in res[g:g + n]]) for j in (0, 1))
            print(f'   半徑{r}  主要 {a[0]}  延後 {b[0]}  12段事件數 {a[1]:.0f}')
