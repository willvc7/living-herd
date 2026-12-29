"""用已知答案的模擬群體檢查：沒有傳染時會不會誤報？有傳染時抓不抓得到？"""
import sys
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import stats
from contagion import Config, analyse_video, pairwise_near

CFG = Config()
SCENARIOS = {
    '完全獨立': {}, '全體同時受驚': dict(shock=1), '活躍者聚在一起': dict(hetero=1),
    '局部同時受驚': dict(local=1),
    '傳染 2 倍': dict(beta=1.), '傳染 3 倍': dict(beta=2.), '傳染 5 倍': dict(beta=4.),
    '傳染 3 倍＋活躍者聚集': dict(beta=2., hetero=1),
}


def simulate(rng, T=530, N=40, beta=0., shock=0, hetero=0, local=0):
    """b=1 為移動，會真的改變位置。基本開始率 1/40 秒，平均持續 12 秒。"""
    hz, dt = CFG.hz, 1 / CFG.hz
    K = 8
    centre = rng.uniform(0, 30, (K, 2)); g = rng.integers(0, K, N)
    pos = centre[g] + rng.normal(0, 2, (N, 2))
    rate = np.full(N, 1 / 40)
    if hetero:
        rate = rate * np.exp(rng.normal(0, 1, K))[g]
    s = rng.random(N) < .2
    v = rng.normal(size=(N, 2)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    S = np.zeros((T, N), int); P = np.zeros((T, N, 2)); on = np.zeros((T, N), bool)
    started = np.zeros((T, N, N), bool)
    boost = np.zeros((T + 50, N))
    lo, hi = [int(x * hz) for x in CFG.recent]
    for t in range(T):
        if shock and rng.random() < dt / 25:
            boost[t:t + 15] += .25
        if local and rng.random() < dt / 8:
            hit = np.linalg.norm(pos - pos[rng.integers(N)], axis=1) < 4
            boost[t:t + 15, hit] += .25
        h = rate.copy()
        if beta:
            e = started[max(0, t - hi):max(0, t - lo + 1)].any((0, 2))
            h = h * (1 + beta * e)
        start = ~s & (rng.random(N) < (h + boost[t]) * dt)
        stop = s & (rng.random(N) < dt / 12)
        if start.any():
            w = rng.normal(size=(N, 2)); w /= np.linalg.norm(w, axis=1, keepdims=True); v[start] = w[start]
        s = (s | start) & ~stop; on[t] = start
        if start.any():
            started[t] = pairwise_near(pos[None], CFG.radius)[0] & start
        P[t] = pos; S[t] = s
        pos = pos + v * s[:, None] * .7 * dt
    # 每隻只在部分時間出現，模擬進出畫面
    for i in range(N):
        a = rng.integers(0, T // 3) if rng.random() < .4 else 0
        S[:a, i] = -1
    return S, P


LATE = replace(CFG, recent=(3.5, 8.0))   # 延後窗：同時受驚的反應多半已結束


def one_video(a):
    name, seed = a
    rng = np.random.default_rng([seed, list(SCENARIOS).index(name)])
    S, P = simulate(rng, **SCENARIOS[name])
    return [analyse_video(S, P, 1, c) for c in (CFG, LATE)]


def report(name, vids, studies=2000, size=17):
    """偏差用整個影片池估計；判定率用重抽的 17 段影片研究估計。"""
    out = [name]
    rng = np.random.default_rng(1)
    for c in (0, 1):
        D = np.array([((r[:, 0] - r[:, 1]) - (r[:, 2] - r[:, 3])).sum() for r in (v[c] for v in vids)])
        n = np.array([len(v[c]) for v in vids])
        x = D[rng.integers(0, len(D), (studies, size))]
        t = x.mean(1) / (x.std(1, ddof=1) / size ** .5)
        out.append(f'{"主要窗" if c == 0 else "延後窗"} 超額 {D.sum()/n.sum():+.3f}±{D.std()*len(D)**.5/n.sum():.3f} 判定率 {np.mean(t > stats.t.ppf(.95, size-1)):.2f}')
    return '\t'.join(out + [f'每段事件 {n.mean():.0f}'])


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 160
    jobs = [(s, k) for s in SCENARIOS for k in range(n)]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one_video, jobs, chunksize=10))
    print(f'每種情境 {n} 段模擬影片；判定率 = 17 段影片的研究宣稱有傳染的比例（p<0.05）')
    for i, s in enumerate(SCENARIOS):
        print(report(s, res[i * n:(i + 1) * n]))
