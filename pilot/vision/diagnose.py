"""檢查偵測是認得狒狒，還是只記住補標註那 10 秒裡牠們待過的位置。不需要 GPU。
python vision/diagnose.py [結果資料夾，預設 data/vision/r2/result]"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pipeline import ADAPT, TEST, fill
from score import cam_at, iou, truth

data = Path(__file__).parent.parent / 'data'; res = Path(sys.argv[1]) if len(sys.argv) > 1 else data / 'vision/r2/result'
for v in TEST:
    g, act, _ = truth(data / f'{v}.zip')
    for s in ('general', 'adapted'):
        load = lambda n: np.loadtxt(res / s / f'{v}_{n}.csv', delimiter=',', skiprows=1); r, cam = fill(load('auto')), load('camera')
        def place(b):                      # 扣掉鏡頭移動後的中心
            M = cam_at(cam, b[:, 0]); return np.einsum('nij,nj->ni', M[:, :, :2], (b[:, 2:4] + b[:, 4:6]) / 2) + M[:, :, 2]
        G = g[g[:, 0] >= r[:, 0].min()]; hit = np.zeros(len(G), bool)
        for f in np.unique(G[:, 0]):
            i, q = G[:, 0] == f, r[r[:, 0] == f]
            if len(q): hit[i] = iou(G[i, 2:6], q[:, 2:6]).max(1) >= .5
        # 離「開頭 10 秒任何一隻待過的位置」最近幾個體長
        far = cKDTree(place(g[g[:, 0] < ADAPT])).query(place(G))[0] / np.median((G[:, 4:6] - G[:, 2:4]).max(1)); a = np.array([act.get((int(f), int(k)), '') for f, k in G[:, :2]])
        for name, m in (('全部', a == a), ('靜坐', a == 'Sitting/Standing'), ('走動', a == 'Walking/Running')):
            print(v, s, name, f'共 {hit[m].mean():.0%}', *(f'{t} {hit[m & c].mean():.0%}（{(m & c).sum()} 框）' for t, c in (('舊位置', far < .3), ('0.3–1 體長', (far >= .3) & (far < 1)), ('新位置', far >= 1))))
