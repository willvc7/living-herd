"""封閉欄追蹤：固定 8 隻、固定鏡頭，用保存的偵測框重新追蹤，不需要影片或 GPU。
python vision/pen_track.py 結果資料夾（內含 影片名_boxes.csv）；對調版的結果要先設 FOLD=2"""
import json, sys
from pathlib import Path
import numpy as np
import pig_pipeline as P
from score import iou, linear_sum_assignment

PIGS = 8
FEEDER = np.array([(380, 600), (480, 590), (735, 610), (735, 720), (380, 720)])   # 飼料槽；豬的中心不會在裡面
OUTSIDE = np.array([(1180, 560), (1280, 540), (1280, 720), (1100, 720)])           # 右下角圍欄外


def inside(poly, c):
    a, b = poly, np.roll(poly, -1, 0); d = (b - a)[None]; v = c[:, None] - a[None]; s = d[..., 0] * v[..., 1] - d[..., 1] * v[..., 0]
    return (s >= 0).all(1) | (s <= 0).all(1)


def clean(d):
    """d: [x1 y1 x2 y2 信心]。去掉欄外、飼料槽，以及大半落在另一個較可信框裡的重複框。"""
    c = (d[:, :2] + d[:, 2:4]) / 2; d = d[~inside(FEEDER, c) & ~inside(OUTSIDE, c)]; d = d[np.argsort(-d[:, 4])]; keep = []
    for k in range(len(d)):
        q = d[keep]; w = np.clip(np.minimum(d[k, 2:4], q[:, 2:4]) - np.maximum(d[k, :2], q[:, :2]), 0, None).prod(1) / (d[k, 2:4] - d[k, :2]).prod()
        if not (w > .8).any(): keep.append(k)
    return d[keep]


def track(boxes, n=PIGS):
    """每隻一個固定編號，永不新增。先配信心高的框，再用剩下的低信心框補；跟丟越久，允許的距離越大。"""
    B = np.full((n, 4), np.nan); V = np.zeros((n, 4)); lost = np.zeros(n); out = []
    for f in range(P.FRAMES):
        d = clean(boxes[boxes[:, 0] == f][:, 1:6]); free = np.ones(len(d), bool); done = np.zeros(n, bool); was = B.copy()
        for lo in (.5, .25):
            j = np.flatnonzero(free & (d[:, 4] >= lo)); i = np.flatnonzero(~done & np.isfinite(B[:, 0]))
            if len(i) and len(j):
                p = B[i] + V[i] * np.minimum(lost[i] + 1, 3)[:, None]; size = np.maximum(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
                far = np.linalg.norm((p[:, None, :2] + p[:, None, 2:] - d[None, j, :2] - d[None, j, 2:4]) / 2, axis=-1) / size[:, None]
                cost = 1 - iou(p, d[j, :4]) + far; cost[far > .5 + .1 * lost[i][:, None]] = 1e3
                for a, b in zip(*linear_sum_assignment(cost)):
                    if cost[a, b] < 1e3: k = i[a]; V[k] = .5 * V[k] + .5 * (d[j[b], :4] - B[k]) / (lost[k] + 1); B[k] = d[j[b], :4]; done[k] = True; free[j[b]] = False
        for k, b in zip(np.flatnonzero(np.isnan(B[:, 0])), np.flatnonzero(free & (d[:, 4] >= .5))): B[k] = d[b, :4]; done[k] = True     # 尚未啟用的編號
        lost = np.where(done, 0, lost + 1); V[lost > 6] = 0; out += [[f, k, *B[k]] for k in np.flatnonzero(done)]
    return np.array(out)


def smooth(r, gap=30):
    """補上最多 5 秒的空缺，再取前後各 1 格的中位數，減少框的抖動。"""
    r = P.fill(r, gap=gap); out = r.copy()
    for k in np.unique(r[:, 1]):
        i = np.flatnonzero(r[:, 1] == k); i = i[np.argsort(r[i, 0])]; q = r[i, 2:6]; out[i[1:-1], 2:] = np.median(np.stack([q[:-2], q[1:-1], q[2:]]), 0)
    return out


def rescore(d, names):
    R = {}
    for n in names: R[n] = P.evaluate(n, smooth(track(np.loadtxt(Path(d) / f'{n}_boxes.csv', delimiter=',', skiprows=1)))); print('pen', n, R[n], flush=True)
    R['判定'] = P.verdict(R); return R


if __name__ == '__main__': print(json.dumps(rescore(sys.argv[1], P.TEST)['判定'], ensure_ascii=False, indent=1))
