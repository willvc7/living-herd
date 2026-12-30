"""UAS 結果的事後檢查：重算成績，並比較不同切分方式（探索用，不影響事先寫定的結論）。
python pilot/vision/uas_check.py   需先把 result_uas.zip 解壓到 pilot/data/vision/uas"""
import json
import numpy as np
import uas

R = uas.Path(__file__).parent.parent / 'data/vision/uas/result'
rows = json.loads((R / 'rows.json').read_text()); one = [r for r in rows if r[4] == 0]; m = np.array([r[4] == 0 for r in rows])
X = np.load(R / 'features.npy', mmap_mode='r')[0][m].astype(np.float32); z = np.load(R / 'pred.npz'); y, g = z['y'], z['g']
assert len(one) == len(y) and (y == [r[3] for r in one]).all() and np.isfinite(X).all() and (np.abs(X).sum(1) > 0).all()
print('重算：UAS %.3f、只看速度 %.3f' % tuple(uas.mca(y, z[k].argmax(1)) for k in ('p0', 'p2')))


def split(group):
    q = np.zeros(len(y), int)
    for h in np.unique(group):
        a = group != h; q[~a] = uas.fit(X[a], y[a], 1 / np.bincount(y[a], minlength=4)[y[a]], 1e-2, 'cpu')(X[~a]).argmax(1)
    return uas.mca(y, q)


rng = np.random.default_rng(0); who = np.unique([f'{r[0]}_{r[1]}' for r in one], return_inverse=True)[1]
for k, v in {'隨機切片段': rng.integers(0, 8, len(y)), '以個體切分': rng.integers(0, 8, who.max() + 1)[who], '以影片切分': np.unique(z['vid'], return_inverse=True)[1], '以場景切分': g}.items(): print(k, '%.3f' % split(v), flush=True)
