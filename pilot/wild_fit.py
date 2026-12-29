"""調整跟隨規則，使模擬經過同一套 GPS 檢驗後最接近真實。
python wild_fit.py real｜python wild_fit.py sim 天數 持續秒:beta ...（結果累加到 data/gps/fit.json）｜python wild_fit.py check"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from wild import analyse, judge, simulate

F = Path('data/gps/fit.json'); RADII = (5., 2.5, 10.)
total = lambda r: [(r[:, 0] - r[:, 1]).sum(0).tolist(), len(r)]

def real(d): P = np.load(f'data/gps/day{d:02d}.npy'); return [total(analyse(P, r)) for r in RADII]
def sim(a): last, beta, k = a; P = simulate(np.random.default_rng([7, k]), beta=beta, last=last); return [total(analyse(P, r)) for r in RADII]
def excess(days):                                           # [天, 半徑, 5 窗] 加總後除以事件數
    s = np.array([[x[0] for x in d] for d in days]).sum(0) / np.array([[x[1] for x in d] for d in days]).sum(0)[:, None]
    return (s[:, :4] - s[:, 4:]) * 100
def boot(days, n=400):
    g = np.random.default_rng(0); return np.std([excess([days[i] for i in g.integers(0, len(days), len(days))]) for _ in range(n)], 0)

if __name__ == '__main__':
    np.set_printoptions(precision=2, suppress=True); out = json.loads(F.read_text()) if F.exists() else {}
    with ProcessPoolExecutor(6) as ex:
        if sys.argv[1] == 'real': out['real'] = list(ex.map(real, range(5, 15)))
        if sys.argv[1] == 'check': out['check'] = list(ex.map(real, range(1, 5)))
        if sys.argv[1] == 'sim':
            for c in sys.argv[3:]:
                l, b = map(float, c.split(':')); out[c] = list(ex.map(sim, [(l, b, k) for k in range(int(sys.argv[2]))])); F.write_text(json.dumps(out))
    F.write_text(json.dumps(out))
    R, S = excess(out['real']), boot(out['real'])
    print('真實 5/2.5/10 m\n', R, '\n標準誤\n', S)
    for k, v in out.items():
        if k == 'real': continue
        e, s = excess(v), boot(v); print(k, '天', len(v), '主要半徑', e[0], '±', s[0], ' 不符程度 主要 %.1f 三半徑 %.1f' % ((((e[0] - R[0]) ** 2) / (S[0] ** 2 + s[0] ** 2)).sum(), (((e - R) ** 2) / (S ** 2 + s ** 2)).sum()))
