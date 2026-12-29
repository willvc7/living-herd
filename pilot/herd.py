"""把 13 種標註合併成 4 種狀態，並扣除無人機鏡頭移動。"""
import numpy as np
from data import OUT, load

STATES = ['休息', '移動', '進食', '社交']
GROUP = {'Sitting/Standing': 0, 'Sleeping': 0, 'Self-Grooming': 0, 'Walking/Running': 1, 'Infant-Carrying': 1,
         'Foraging': 2, 'Drinking': 2, 'Being Groomed': 3, 'Grooming Somebody': 3, 'Mutual Grooming': 3,
         'Fighting/Playing': 3, 'Mounting': 3}   # 追蹤失敗不列入 = 看不到


def load_grouped(path):
    S, P, names = load(path)
    m = np.array([GROUP.get(n, -1) for n in names] + [-1])
    G = m[S]
    d = np.diff(P, axis=0)
    cam = np.full((len(d), 2), np.nan)
    for t in range(len(d)):
        still = (G[t] == 0) & (G[t + 1] == 0) & np.isfinite(d[t, :, 0])
        if still.sum() >= 3:
            cam[t] = np.median(d[t, still], axis=0)
    return G, P, d - cam[:, None], cam
