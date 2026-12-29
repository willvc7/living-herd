"""事後探索：哪種規則能重現真實的逐秒曲線？"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cause import F, boot, curves, lift
from wild import simulate
C = {'跟隨5秒2倍': dict(beta=1, last=5), '跟隨5秒1.5倍': dict(beta=.5, last=5), '跟隨8秒1.5倍': dict(beta=.5, last=8), '只有受驚5%': dict(shock=.05), '只有受驚10%': dict(shock=.1),
     '遞減 1倍 3秒': dict(beta=1, tau=3), '遞減 1倍 5秒': dict(beta=1, tau=5), '遞減 1.5倍 3秒': dict(beta=1.5, tau=3), '遞減 0.7倍 6秒': dict(beta=.7, tau=6),
     '跟隨8秒1.35倍+受驚5%': dict(beta=.35, last=8, shock=.05), '遞減0.6倍5秒+受驚4%': dict(beta=.6, tau=5, shock=.04)}
def one(a): return curves(simulate(np.random.default_rng([21, a[1]]), **C[a[0]]))
if __name__ == '__main__':
    d = json.loads(F.read_text())['真實']; R, S = lift(d)[0], boot(d)[:, 0].std(0); n = 36; C = dict(list(C.items())[int(sys.argv[1])::3])
    with ProcessPoolExecutor(3) as ex: A = list(ex.map(one, [(k, i) for k in C for i in range(n)], chunksize=4))
    w = lambda x, lo, hi: x[lo:hi + 1].mean()
    for i, k in enumerate(C):
        D = A[i * n:(i + 1) * n]; e = lift(D)[0]; s = boot(D, 300)[:, 0].std(0)
        print(f'{k:16} 不符 {((e - R) ** 2 / (s ** 2 + S ** 2)).sum():6.1f}/13  P {w(e, 0, 1) - w(e, 2, 5):+.2f} Q {w(e, 4, 6):+.2f} ', e.round(2))
