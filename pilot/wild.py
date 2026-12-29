"""野外狒狒 GPS 的跟隨檢驗。
用法：python wild.py count｜python wild.py simulate 次數 情境...｜python wild.py run
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import stats

BINS = ((1, 5), (6, 10), (11, 15), (16, 20))     # 同伴起步在幾秒之前
REF = (60, 64)                                    # 對照窗
STILL, GO = .8, 1.5                               # 前 5 秒淨位移 < 0.8 m；之後兩個連續 3 秒各移動 >= 1.5 m


def onsets(P):
    """回傳 起步 on、可起步 still（皆為 [T, N]）。"""
    T = len(P); step = lambda a, b: np.linalg.norm(P[b] - P[a], axis=-1)
    still = np.zeros(P.shape[:2], bool); still[5:] = step(slice(0, T - 5), slice(5, T)) < STILL
    go = np.zeros_like(still); go[:T - 3] = step(slice(0, T - 3), slice(3, T)) >= GO
    raw = still.copy(); raw[:T - 3] &= go[:T - 3] & go[3:]; raw[T - 6:] = False
    known = np.zeros_like(still); known[:T - 6] = np.isfinite(P[:T - 6, :, 0] + P[3:T - 3, :, 0] + P[6:, :, 0])
    on = raw.copy()
    for k in range(1, 6): on[k:] &= ~raw[:-k]      # 5 秒內只算第一次
    return on, still & known & ~(raw & ~on)


def analyse(P, radius=5.):
    """每個起步一列：各時間窗的 個案 − 對照（最後一欄為對照窗）。"""
    on, still = onsets(P); T, N = on.shape; W = (*BINS, REF); H = REF[1]
    s, j = np.nonzero(on); seen = np.isfinite(P[..., 0])
    near = ((P[s] - P[s, j][:, None]) ** 2).sum(-1) < radius ** 2; near[np.arange(len(s)), j] = False
    rows = []
    for t in np.unique(s[(s >= H)]):
        full = seen[t - H:t + 1:4].all(0); risk = full & still[t]; case = np.flatnonzero(on[t] & risk)
        if not len(case) or risk.sum() < 3: continue
        cnt = []
        for u in (t - 10, t - 60):                 # 近期與對照時刻的鄰居數都要相同
            p = P[u]; q = ((p[:, None] - p[None]) ** 2).sum(-1) < radius ** 2; np.fill_diagonal(q, False)
            cnt.append(np.minimum((q & full).sum(1), 3))
        E = []
        for lo, hi in W:
            a, b = np.searchsorted(s, [t - hi, t - lo + 1]); k = full[j[a:b]]
            E.append(near[a:b][k].any(0))
        E = np.array(E, float)
        for i in case:
            c = risk & ~on[t] & (cnt[0] == cnt[0][i]) & (cnt[1] == cnt[1][i])
            if cnt[0][i] and cnt[1][i] and c.any(): rows.append([E[:, i], E[:, c].mean(1)])
    return np.array(rows, np.float32).reshape(-1, 2, len(W))


def judge(days):
    """以天為單位。A 有跟隨；B 持續到 6-10 秒；C 之後明顯下降（6-10 秒高於 16-20 秒）。"""
    d = np.array([(x[:, 0] - x[:, 1]).mean(0) for x in days]); e = d[:, :4] - d[:, 4:]
    p = lambda v: stats.ttest_1samp(v, 0, alternative='greater').pvalue
    return e, dict(A=p(e[:, 0]), B=p(e[:, 1]), C=p(e[:, 1] - e[:, 3]))


# ---- 模擬：與真實相近的密度、起步率、定位雜訊，並遮掉 3 成個體 ----
SCEN = {'各走各的': {}, '跟隨10秒3.5倍': dict(beta=2.5, last=10), '跟隨10秒1.5倍': dict(beta=.5, last=10), '跟隨60秒2倍': dict(beta=1, last=60),
        '附近受驚': dict(shock=.3), '地點活躍60秒': dict(patch=60), '地點活躍300秒': dict(patch=300)}


def simulate(rng, T=10800, N=26, up=.015, down=.12, box=34., reach=5., beta=0., last=10, shock=0., patch=0, flee=False, tau=0):
    p = rng.random((N, 2)) * box; v = np.zeros((N, 2)); s = np.zeros(N, bool); on = np.full((N, N), -999)
    e = np.zeros((N, 2)); src = np.zeros((N, 2)); alarm = np.zeros(N); heat = rng.normal(0, 1, (4, 4)); out = np.empty((T, N, 2), np.float32); base = up
    for t in range(T):
        out[t] = p + e; e = .985 * e + rng.normal(0, .06, (N, 2))
        r = np.full(N, base * (1 - shock))
        if beta:
            x = np.exp(-(t - on.max(0)) / tau) if tau else (t - on <= last).any(0); r *= 1 + beta * x    # tau：影響隨時間遞減
            base *= 1 + .002 * (1 - r[~s].mean() / up) if (~s).any() else 1    # 維持總起步率
        if patch:
            a = np.exp(-1 / patch); heat = a * heat + (1 - a * a) ** .5 * rng.normal(0, 1, (4, 4))
            g = np.minimum((p / box * 4).astype(int), 3); r *= np.exp(.9 * heat[g[:, 0], g[:, 1]] - .4)
        if shock:
            if rng.random() < shock * up * N / 1.5:
                c = p[rng.integers(N)]; hit = ((p - c) ** 2).sum(1) < reach ** 2; alarm[hit] = t + 3; src[hit] = c
            r += .25 * (alarm > t)
        go = ~s & (rng.random(N) < r); halt = s & (rng.random(N) < down)
        for i in np.flatnonzero(go):
            w = ((p - p[i]) ** 2).sum(1) < reach ** 2; w[i] = False; on[i] = np.where(w, t, on[i])
            a = rng.uniform(0, 6.283); v[i] = rng.lognormal(-.2, .4) * np.array([np.cos(a), np.sin(a)])
            if flee and alarm[i] > t:                    # 背向驚擾來源快跑
                q = p[i] - src[i]; v[i] = 2.5 * (q / np.linalg.norm(q) if q.any() else v[i])
        s = (s | go) & ~halt; p = p + v * s[:, None]
        o = (p < 0) | (p > box); v[o] *= -1; p = np.clip(p, 0, box)
    return out[:, rng.permutation(N)[:18]]


def sim_day(a):
    n, k = a; return analyse(simulate(np.random.default_rng([k, list(SCEN).index(n)]), **SCEN[n]))


def real_day(a):
    d, r = a; return analyse(np.load(f'data/gps/day{d:02d}.npy'), r)


if __name__ == '__main__':
    np.set_printoptions(precision=1, suppress=True); cmd = sys.argv[1]
    if cmd == 'count':
        for d in (1, 2, 3, 4):
            on, still = onsets(np.load(f'data/gps/day{d:02d}.npy')); print('日', d, '起步', on.sum(), '每秒起步率 %.4f' % (on.sum() / still.sum()), '靜止比例 %.2f' % still.mean())
        on, still = onsets(simulate(np.random.default_rng(0))); print('模擬 3 小時 起步', on.sum(), '率 %.4f' % (on.sum() / still.sum()), '靜止 %.2f' % still.mean())
    if cmd == 'simulate':
        n = int(sys.argv[2]); S = sys.argv[3:] or list(SCEN)
        with ProcessPoolExecutor(7) as ex: R = list(ex.map(sim_day, [(x, k) for x in S for k in range(n * 10)]))
        print('每次研究 = 10 個「天」，每天只模擬 3 小時。超額（百分點）：1-5, 6-10, 11-15, 16-20 秒')
        for i, x in enumerate(S):
            D = R[i * n * 10:(i + 1) * n * 10]; e, _ = judge(D); J = [judge(D[k * 10:k * 10 + 10])[1] for k in range(n)]
            print(f'{x:12}', e.mean(0) * 100, '事件/天', round(np.mean([len(q) for q in D])), {c: f'{sum(q[c] < .05 for q in J)}/{n}' for c in 'ABC'}, 'ABC 皆是', sum(max(q.values()) < .05 for q in J))
    if cmd == 'run':
        with ProcessPoolExecutor(5) as ex:
            for r in (5., 2.5, 10.):
                R = list(ex.map(real_day, [(d, r) for d in range(5, 15)])); e, j = judge(R); al = np.concatenate(R)
                print('半徑', r, '事件', len(al), '每日', [len(x) for x in R]); print('  個案 %', al[:, 0].mean(0) * 100, '對照 %', al[:, 1].mean(0) * 100)
                print('  超額', e.mean(0) * 100, 'p', {k: float(f'{v:.2g}') for k, v in j.items()}); print('  每日 1-5 秒', e[:, 0] * 100, ' 6-10 秒', e[:, 1] * 100)
