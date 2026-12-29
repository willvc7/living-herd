"""用起步時間差的形狀（5 個時間段）比較各規則與真實資料。距離越小越像；最後兩欄是模擬中有多少比例比真實更偏離。"""
import json
import numpy as np
d = {k: np.array(v) for k, v in json.load(open('model_fit.json')).items()}
real = d.pop('real'); L = slice(1, 6)
C = np.mean([np.cov(v[:, L].T) for v in d.values()], 0); inv = np.linalg.inv(C)
dist = lambda x, m: np.einsum('...i,ij,...j', x - m, inv, x - m)
print('規則:強度        n  超額   距離  p(形狀)  p(超額)  群聚')
for k, v in d.items():
    m = v[:, L].mean(0); r = dist(real[L], m); s = dist(v[:, L], m)
    z = abs(v[:, 0] - v[:, 0].mean()) >= abs(real[0] - v[:, 0].mean())
    print(f'{k:15}{len(v):4} {v[:, 0].mean():6.3f} {r:6.1f} {(1 + (s >= r).sum()) / (1 + len(v)):7.2f} {(1 + z.sum()) / (1 + len(v)):7.2f} {v[:, 6].mean():7.2f}')
