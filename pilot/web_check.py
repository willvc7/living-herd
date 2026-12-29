"""網頁版（JavaScript）的規則，經過 GPS 檢驗後是否符合 cause_fit.py 的遞減規則？加入相同定位誤差、遮去 8 隻。"""
import json, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np
from cause import F, boot, curves, lift

def one(a):
    follow, k = a; f = Path(tempfile.gettempdir()) / f'herd_{follow}_{k}.bin'
    subprocess.run(['node', 'web/check.js', str(f), str(follow), str(k)], check=True); P = np.fromfile(f, np.float32).reshape(10800, 26, 2).copy(); f.unlink()
    g = np.random.default_rng(k); e = np.zeros((26, 2))
    for t in range(len(P)): e = .985 * e + g.normal(0, .06, (26, 2)); P[t] += e
    return curves(P[:, g.permutation(26)[:18]])

if __name__ == '__main__':
    n = int(sys.argv[1]); w = lambda x, lo, hi: x[..., lo:hi + 1].mean(-1)
    show = lambda k, d: print(k, lift(d)[0].round(2), ' '.join(f'{lo}-{hi}秒 {w(lift(d)[0], lo, hi):+.2f}±{w(boot(d, 300)[:, 0], lo, hi).std():.2f}' for lo, hi in ((0, 1), (2, 5), (6, 10))))
    with ProcessPoolExecutor(6) as ex:
        for f in (0, 1): show(f'網頁 跟隨 {f}', list(ex.map(one, [(f, k) for k in range(n)])))
    show('真實', json.loads(F.read_text())['真實'])
