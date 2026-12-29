"""跟隨還是同時受驚？看同伴起步後每一秒，近處（5 m 內）比遠處（12-40 m）多起步多少。
python cause.py sim 天數 情境...｜python cause.py run"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from wild import onsets, simulate

LAGS = (*range(0, 13), *range(60, 70)); K = 13; F = Path('data/gps/cause.json')
CLASS = ('全部', '慢走起步', '快速起步', '離開', '靠近')
SCEN = {'各走各的': {}, '跟隨5秒2倍': dict(beta=1, last=5), '跟隨8秒2倍': dict(beta=1, last=8), '受驚後亂走': dict(shock=.3), '受驚後逃開': dict(shock=.3, flee=True)}


def curves(P):
    """回傳 [類別, 近/遠, 起步數/可起步數, 時間差]。"""
    on, still = onsets(P); T, N = on.shape; s, j = np.nonzero(on); ok = (s < T - 75); s, j = s[ok], j[ok]
    me, after = P[s, j], P[s + 6, j]; v = np.linalg.norm(P[s + 3, j] - me, axis=1)
    d0 = np.linalg.norm(P[s] - me[:, None], axis=-1); move = np.linalg.norm(P[s] - after[:, None], axis=-1) - d0
    d0[np.arange(len(s)), j] = np.nan
    near, far = d0 < 5, (d0 > 12) & (d0 < 40); one = np.ones_like(near)
    cls = (one, one & (v < 3)[:, None], one & (v >= 4.5)[:, None], move > 1, move < -1)
    out = np.zeros((5, 2, 2, len(LAGS)))
    for l, L in enumerate(LAGS):
        a, r = on[s + L], still[s + L]
        for c, m in enumerate(cls):
            for g, z in enumerate((near, far)): out[c, g, :, l] = (a & r & z & m).sum(), (r & z & m).sum()
    return out


def lift(days):                              # 近/遠起步率比值，減去 60-69 秒後的同一比值；單位：倍
    x = np.sum(days, 0); q = x[:, 0, 0] / x[:, 0, 1] / (x[:, 1, 0] / x[:, 1, 1]); return q[:, :K] - q[:, K:].mean(1, keepdims=True)


def boot(days, n=1000):
    g = np.random.default_rng(0); d = np.array(days); return np.array([lift(d[g.integers(0, len(d), len(d))]) for _ in range(n)])


def sim(a): return curves(simulate(np.random.default_rng([11, a[1]]), **SCEN[a[0]])).tolist()
def real(d): return curves(np.load(f'data/gps/day{d:02d}.npy')).tolist()


def show(name, days):
    e, b = lift(days), boot(days); w = lambda x, lo, hi: x[..., lo:hi + 1].mean(-1)
    print(f'\n{name}（{len(days)} 天，起步 {int(np.sum(days, 0)[0, 0, 1, 0])} 對）\n  每秒 0-12', e[0].round(2), '\n  標準誤   ', b[:, 0].std(0).round(2))
    for c, n in enumerate(CLASS): print(f'  {n:5}', ' '.join(f'{lo}-{hi}秒 {w(e[c], lo, hi):+.2f}±{w(b[:, c], lo, hi).std():.2f}' for lo, hi in ((0, 1), (2, 5), (6, 10))))
    q = w(b[:, 3], 2, 5) - w(b[:, 4], 2, 5); print('  離開−靠近 2-5秒 %+.2f±%.2f' % (w(e[3], 2, 5) - w(e[4], 2, 5), q.std()))


if __name__ == '__main__':
    out = json.loads(F.read_text()) if F.exists() else {}
    with ProcessPoolExecutor(7) as ex:
        if sys.argv[1] == 'sim':
            n = int(sys.argv[2])
            for k in sys.argv[3:] or SCEN: out[k] = list(ex.map(sim, [(k, i) for i in range(n)])); F.write_text(json.dumps(out)); show(k, out[k])
        if sys.argv[1] == 'run': out['真實'] = list(ex.map(real, range(1, 15))); F.write_text(json.dumps(out)); show('真實', out['真實'])
        if sys.argv[1] in ('run', 'judge'):
            for k, d in out.items():
                e, b = lift(d)[0], boot(d)[:, 0]; w = lambda x, lo, hi: x[..., lo:hi + 1].mean(-1)
                for n, f in (('P', lambda x: w(x, 0, 1) - w(x, 2, 5)), ('Q', lambda x: w(x, 4, 6))): print(f'{k:8} {n} {f(e):+.2f}  95% [{np.percentile(f(b), 2.5):+.2f}, {np.percentile(f(b), 97.5):+.2f}]')
