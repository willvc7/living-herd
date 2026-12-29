"""事後穩健性檢查：不取代 run.py 的事先指定結果。"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from contagion import analyse_video, summarise
from data import OUT, load
from run import CHECKS, PRIMARY

CONFIGS = [CHECKS['主要窗'], CHECKS['延後窗']]


def one(path):
    S, P, names = load(path)
    out = []
    for hide in (False, True):
        A = S.copy()
        if hide and 'Tracking Failed' in names:
            A[A == names.index('Tracking Failed')] = -1
        out.append([analyse_video(A, P, names.index(PRIMARY), c) for c in CONFIGS])
    return path.stem, names, out


def effect(r):
    return ((r[:, 0] - r[:, 1]) - (r[:, 2] - r[:, 3])).sum()


def signflip(rows):
    """小樣本、分布偏斜時比 t 檢定可靠：列舉所有影片正負號組合。"""
    D = np.array([effect(r) for r in rows if len(r)])
    D = D[D != 0]
    return np.mean([(np.array(s) * D).sum() >= D.sum() - 1e-9 for s in product((1, -1), repeat=len(D))])


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, sorted(OUT.glob('*.zip'))))
    print('所有標籤', sorted({n for r in res for n in r[1]}))
    for h, title in enumerate(('原始（事先指定）', '追蹤失敗改為看不到')):
        for w, win in enumerate(('主要窗', '延後窗')):
            rows = [r[2][h][w] for r in res]
            s = summarise(rows)
            D = np.array([effect(r) for r in rows if len(r)])
            print(f'\n{title}｜{win} 事件 {s["events"]} 影片 {s["videos"]} 個案 {s["case_recent"]:.3f} 對照 {s["ctrl_recent"]:.3f} '
                  f'超額 {s["excess"]:+.3f} t檢定 p={s["p"]:.3f} 符號翻轉 p={signflip(rows):.3f} 正/負/零 {(D>0).sum()}/{(D<0).sum()}/{(D==0).sum()}')
            print('  逐一剔除影片：', ' '.join(f'{res[i][0]}:{(q := summarise(rows[:i] + rows[i+1:]))["excess"]:+.3f}(p={q["p"]:.2f})'
                                       for i in range(len(rows)) if len(rows[i])))
