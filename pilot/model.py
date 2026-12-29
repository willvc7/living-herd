"""數位狒狒群：三種規則，用真實影片的起始狀態、活躍度和出入畫面時間重播。

independent 各走各的｜follow 附近同伴剛起步 → 起步率變 (1+beta) 倍｜startle 附近幾隻同時受驚
follow10 與 follow 相同，但影響持續 10 秒而非 5 秒（看過第一輪結果後才加入，屬事後探索）
"""
import json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from contagion import Config, find_onsets
from data import OUT
from herd import load_grouped

HZ, R = 5, 3.0
WINDOW = {'follow': 25, 'follow10': 50}                         # 跟隨影響持續的影格數
LAGS = ((.2, .4), (.6, 2), (2.2, 5), (5.2, 8), (8.2, 12))      # 秒；不含同一瞬間，否則個案自己會算進對照的鄰居
WIN = [(2, 25), (60, 82)]                                       # 與 contagion.Config 相同（影格）
REL = np.array([1., 0., 2.06, .49])                             # 各狀態起步率相對於休息
OTHER = np.array([[0, 0, .0020, .0042], [0, 0, 0, 0], [.0344, 0, 0, .0012], [.0178, 0, .0001, 0]])
STOP_TO = np.array([.0703, 0, .0059, .0084]); STOP_TO = STOP_TO / STOP_TO.sum()


def statistics(G, P):
    """一次算出試驗的四欄、不同時間差的個案/對照，以及起步在時間上的群聚。"""
    c = Config(); on = find_onsets(G, 1, c); seen = G >= 0; clear = seen & (G != 1)
    s, j = np.nonzero(on)
    near = np.zeros((len(s), G.shape[1]), bool)
    if len(s):
        near = (((P[s] - P[s, j][:, None]) ** 2).sum(-1) < R * R) & seen[s]
        near[np.arange(len(s)), j] = False
    rows, lag = [], []
    for t in np.unique(s[s >= 82]):
        full = seen[t - 82:t + 1].all(0); risk = full & clear[t - 5:t].all(0)
        cases = np.flatnonzero(on[t] & risk)
        if not len(cases): continue
        cnt = []
        for _, hi in WIN:
            q = P[t - hi]; near_n = ((q[:, None] - q[None]) ** 2).sum(-1) < R * R
            np.fill_diagonal(near_n, False); cnt.append(np.minimum((near_n & full).sum(1), 3))
        exp = lambda lo, hi: near[(s >= t - hi) & (s <= t - lo) & full[j]].any(0)
        w = [exp(*x) for x in WIN]; l = [exp(round(a * HZ), round(b * HZ)) for a, b in LAGS]
        for i in cases:
            k = risk & ~on[t] & (cnt[0] == cnt[0][i]) & (cnt[1] == cnt[1][i])
            if cnt[0][i] and cnt[1][i] and k.any():
                rows.append([v for e in w for v in (e[i], e[k].mean())])
                lag.append([e[i] - e[k].mean() for e in l])
    b = np.add.reduceat(on.sum(1), np.arange(0, len(on), 25))[:len(on) // 25]
    rows = np.array(rows, float).reshape(-1, 4); lag = np.array(lag, float).reshape(-1, len(LAGS))
    # 群聚：各 5 秒格起步數的平方偏差和 與 期望值（卜瓦松時兩者相等）
    return dict(n=len(rows), ex=((rows[:, 0] - rows[:, 1]) - (rows[:, 2] - rows[:, 3])).sum(), lag=lag.sum(0),
                ss=((b - b.mean()) ** 2).sum() * len(b) / max(len(b) - 1, 1), mu=b.sum(), onsets=int(on.sum()))


def prepare(path):
    G, P, V, cam = load_grouped(path)
    P = P.copy(); P[1:] -= np.nancumsum(cam, axis=0)[:, None]    # 去除鏡頭移動
    a, b = G[:-1], G[1:]; ok = (a >= 0) & (b >= 0)
    exposure = sum(((a == g) & ok).sum() * REL[g] for g in (0, 2, 3)) / HZ
    starts = ((a != 1) & (b == 1) & ok).sum(); walk = ((a == 1) & ok).sum() / HZ
    stops = ((a == 1) & (b != 1) & ok).sum()
    v = np.array([V[t:t + 5].sum(0) for t in range(len(V) - 4)])
    w = np.array([(G[t:t + 6] == 1).all(0) for t in range(len(V) - 4)])
    sp = np.linalg.norm(v, axis=-1)[w]; sp = np.clip(sp[np.isfinite(sp)][::5], .1, 4)
    return dict(name=path.stem, G=G, P=P, up=starts / exposure, down=(stops + 1) / (walk + 12), speed=sp if len(sp) else np.array([.9]))


def exposure_share(G, P, last=25):
    """未移動的個體中，附近剛有同伴起步的時間比例；用來維持總起步數不變。"""
    on = find_onsets(G, 1, Config()); s, j = np.nonzero(on); hit = np.zeros(G.shape, bool)
    for a, b in zip(s, j):
        nb = ((P[a] - P[a, b]) ** 2).sum(-1) < R * R; nb[b] = False
        hit[a + 2:a + last + 1, nb] = True
    idle = (G >= 0) & (G != 1)
    return (hit & idle).sum() / max(idle.sum(), 1)


def simulate(c, rng, kind, x):
    G0, P0 = c['G'], c['P']; T, N = G0.shape; seen = G0 >= 0; dt = 1 / HZ
    first = seen.argmax(0); live = seen.any(0)
    S = np.full((T, N), -1); Q = np.full((T, N, 2), np.nan)
    s = np.zeros(N, int); p = np.zeros((N, 2)); v = np.zeros((N, 2)); inn = np.zeros(N, bool)
    common = rng.uniform(0, 2 * np.pi); alarm = np.zeros(N); recent = []
    up = c['up'] * (1 - (x if kind == 'startle' else 0))
    if kind in WINDOW: up = up / (1 + x * c['exposed'][kind])
    n_on = c['up'] * x                                            # 受驚規則：占比 x 的起步由驚擾造成

    def heading(m):
        a = np.where(rng.random(m) < .55, common + rng.normal(0, .6, m), rng.uniform(0, 2 * np.pi, m))
        return rng.choice(c['speed'], m)[:, None] * np.c_[np.cos(a), np.sin(a)]
    for t in range(T):
        new = live & (first == t); s[new] = G0[t, new]; p[new] = P0[t, new]; inn |= new
        m = new & (s == 1); v[m] = heading(m.sum())
        rate = up * REL[s]
        if kind in WINDOW:
            recent = [r for r in recent if t - r[0] <= WINDOW[kind]]
            e = np.zeros(N, bool)
            for u, nb in recent:
                if t - u >= 2: e |= nb
            rate = rate * (1 + x * e)
        if kind == 'startle':
            still = np.flatnonzero(inn & (s != 1) & seen[t])
            if len(still):
                hit = ((p - p[rng.choice(still)]) ** 2).sum(1) < 16
                hit_still = max((hit[still]).sum(), 1)
                if rng.random() < n_on * REL[s[still]].sum() * dt / (.53 * hit_still):
                    alarm[hit] = t + 15
            rate = rate + .25 * (alarm > t)
        go = inn & (s != 1) & (rng.random(N) < rate * dt)
        halt = inn & (s == 1) & (rng.random(N) < c['down'] * dt)
        for g in (0, 2, 3):
            i = np.flatnonzero(inn & (s == g) & ~go); u = rng.random(len(i)); cum = 0
            for h in (0, 2, 3):
                r = OTHER[g, h] * dt; s[i[(u >= cum) & (u < cum + r)]] = h; cum += r
        s[halt] = rng.choice(4, halt.sum(), p=STOP_TO); s[go] = 1; v[go] = heading(go.sum())
        if kind in WINDOW:
            for i in np.flatnonzero(go & seen[t]):
                nb = ((p - p[i]) ** 2).sum(1) < R * R; nb[i] = False; recent.append((t, nb))
        vis = seen[t] & inn; S[t, vis] = s[vis]; Q[t, vis] = p[vis]
        p = p + v * (s == 1)[:, None] * dt
    return S, Q


CLIPS = None
CACHE = OUT / 'prepared.pkl'
def init():
    global CLIPS; CLIPS = pickle.loads(CACHE.read_bytes())    # 自己產生的快取
    for c in CLIPS: c['exposed'] = {k: exposure_share(c['G'], c['P'], v) for k, v in WINDOW.items()}


def job(a):
    kind, x, seed = a
    rng = np.random.default_rng([seed, int(x * 100), len(kind)])
    return kind, x, [statistics(*simulate(c, rng, kind, x)) for c in CLIPS]


def pool(st):
    n = max(sum(q['n'] for q in st), 1)
    return np.r_[sum(q['ex'] for q in st) / n, sum(q['lag'] for q in st) / n,
                 sum(q['ss'] for q in st) / sum(q['mu'] for q in st), sum(q['onsets'] for q in st), n]


if __name__ == '__main__':
    reps = int(sys.argv[1]); t0 = time.time()
    if not CACHE.exists():
        with ProcessPoolExecutor(6) as ex:
            CACHE.write_bytes(pickle.dumps(list(ex.map(prepare, sorted(OUT.glob('*.zip'))))))
    init()
    real = [statistics(c['G'], c['P']) for c in CLIPS]
    grid = [(k, float(x)) for k, x in (a.split(':') for a in sys.argv[2:])] or \
        [('independent', 0.)] + [('follow', b) for b in (.5, 1., 1.5, 2., 3.)] + \
        [('startle', b) for b in (.1, .2, .3, .45, .6)] + [('follow10', b) for b in (1., 1.5, 2.5)]
    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    print('欄位：超額｜時間差 .2-.4 .6-2 2.2-5 5.2-8 8.2-12 秒的個案-對照｜群聚｜起步數｜可用事件')
    print('真實', pool(real), f'{time.time() - t0:.0f}s', flush=True)
    with ProcessPoolExecutor(10, initializer=init) as ex:
        res = list(ex.map(job, [(k, x, r) for k, x in grid for r in range(reps)]))
    out = json.loads(Path('model_fit.json').read_text()) if len(sys.argv) > 2 else {}
    out |= {'real': pool(real).tolist()}
    for k, x in grid:
        A = np.array([pool(r[2]) for r in res if r[:2] == (k, x)]); out[f'{k}:{x}'] = A.tolist()
        print(k, x, A.mean(0), '\n      sd', A.std(0))
    Path('model_fit.json').write_text(json.dumps(out)); print(f'{time.time() - t0:.0f}s')
