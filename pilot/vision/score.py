"""替自動流程對答案：偵測、身分、起步時間。不需要 GPU。
軌跡格式：陣列 [影格, 編號, x1, y1, x2, y2]；人工標註取自 BaboonLand 的 zip。
python vision/score.py baseline            用人工框＋速度判斷起步（完美偵測與追蹤時的上限）
python vision/score.py 影片名 軌跡.csv [起始影格 結束影格]"""
import json, sys, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

MOVE = {'Walking/Running', 'Infant-Carrying'}; HIDDEN = {'Out of Frame', 'Occluded', 'Tracking Failed'}
HZ = 5


def truth(path):
    """回傳 框 [影格, 編號, 四角]、行為 {(影格, 編號): 名稱}、影格率。"""
    with zipfile.ZipFile(path) as z:
        fps = json.loads(z.read('meta.json'))['fps']; rows, act = [], {}
        for tr in ET.fromstring(z.read('tracks.xml')).iter('track'):
            k = int(tr.get('id')); b = [[int(x.get('frame')), k] + [float(x.get(c)) for c in ('xtl', 'ytl', 'xbr', 'ybr')] for x in tr.iter('box') if x.get('outside') == '0']
            rows += b
            if f'actions/{k}.xml' in z.namelist():
                a = {int(p.get('frame')): p.findtext('attribute') for p in ET.fromstring(z.read(f'actions/{k}.xml')).iter('points') if p.get('outside') == '0'}
                act.update({(b[n][0], k): v for n, v in a.items() if n < len(b)})    # 行為檔第 n 格＝該個體第 n 個框
    return np.array(rows), act, fps


def iou(a, b):
    w = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None).prod(-1)
    s = lambda x: (x[:, 2:] - x[:, :2]).prod(-1); return w / (s(a)[:, None] + s(b)[None] - w)


def tracking(gt, pr, thr=.5):
    """每影格配對後計算偵測與身分指標，並回傳全域身分對應 {預測編號: 真實編號}。"""
    G, gi = np.unique(gt[:, 1], return_inverse=True); Q, qi = np.unique(pr[:, 1], return_inverse=True)
    both = np.zeros((len(G), len(Q))); tp = switch = 0; last = {}
    g0 = {f: np.flatnonzero(gt[:, 0] == f) for f in np.unique(gt[:, 0])}; p0 = {f: np.flatnonzero(pr[:, 0] == f) for f in np.unique(pr[:, 0])}
    for f, a in g0.items():
        b = p0.get(f)
        if b is None: continue
        m = iou(gt[a, 2:6], pr[b, 2:6]); np.add.at(both, (gi[a][:, None], qi[b][None]), m >= thr)
        for i, j in zip(*linear_sum_assignment(-np.where(m >= thr, m, 0))):
            if m[i, j] < thr: continue
            tp += 1; k, v = gi[a[i]], qi[b[j]]; switch += k in last and last[k] != v; last[k] = v
    r, c = linear_sum_assignment(-both); idtp = both[r, c].sum()
    return dict(recall=tp / len(gt), precision=tp / max(len(pr), 1), IDF1=2 * idtp / (len(gt) + len(pr)), switches=int(switch), per_animal=switch / len(G)), {Q[j]: G[i] for i, j in zip(r, c) if both[i, j] > 0}


def grid(rows, fps, F0, F1):
    """每秒 5 格的中心與框長。"""
    at = np.round(np.arange(F0, F1, fps / HZ)).astype(int); ids = np.unique(rows[:, 1]); C = np.full((len(at), len(ids), 2), np.nan); L = np.full((len(at), len(ids)), np.nan)
    row = {f: n for n, f in enumerate(at)}
    for f, k, x1, y1, x2, y2 in rows[:, :6]:
        if (n := row.get(int(f))) is not None: j = np.searchsorted(ids, k); C[n, j] = (x1 + x2) / 2, (y1 + y2) / 2; L[n, j] = max(x2 - x1, y2 - y1)
    return at, ids, C, L


def speed_onsets(C, L, go=.5, still=.3, cam=None):
    """扣掉鏡頭移動後，由靜止轉為移動。單位：體長/秒。
    cam：每格的 2x3 矩陣（換算到第一格座標，由背景畫面估計）。沒有時改用所有個體位移的中位數，但半數以上一起走時會誤判。"""
    size = np.nanmedian(L)
    if cam is None:
        D = np.diff(C, axis=0, prepend=C[:1] * np.nan); enough = np.isfinite(D[..., 0]).sum(1) >= 4
        X = (C - np.cumsum(np.nan_to_num(np.where(enough[:, None], np.nanmedian(D, axis=1), 0)), 0)[:, None]) / size
    else: X = (np.einsum('tij,tkj->tki', cam[:, :, :2], C) + cam[:, None, :, 2]) / size
    T = len(X); on = np.zeros(L.shape, bool)
    d = lambda a, b: np.linalg.norm(X[b] - X[a], axis=-1)
    if T < 2 * HZ + 1: return on
    t = np.arange(HZ, T - HZ); raw = np.zeros(L.shape, bool); raw[t] = (d(t - HZ, t) < still) & (d(t, t + HZ) >= go)
    for k in range(raw.shape[1]):
        q = -99
        for n in np.flatnonzero(raw[:, k]):
            if n - q > HZ: on[n, k] = True
            q = n
    return on


def cam_at(cam, at):
    """cam: [影格, a, b, tx, c, d, ty]，線性內插到指定影格。"""
    return np.stack([np.interp(at, cam[:, 0], cam[:, i]) for i in range(1, 7)], 1).reshape(-1, 2, 3)


def label_onsets(act, at, ids):
    S = np.array([[(-1 if (a := act.get((f, k))) is None or a in HIDDEN else int(a in MOVE)) for k in ids] for f in at]); on = np.zeros(S.shape, bool)
    for t in range(HZ, len(S) - HZ): on[t] = (S[t:t + HZ] == 1).all(0) & (S[t - HZ:t] == 0).all(0)
    return on, S


def match(a, b, tol):
    """兩組起步（[(時刻, 個體)]）一對一配對，回傳時間差（秒）。"""
    out = []
    for k in {k for _, k in a}:
        x = np.array([t for t, i in a if i == k]); y = np.array([t for t, i in b if i == k])
        if len(y):
            m = np.abs(x[:, None] - y[None]) / HZ; r, c = linear_sum_assignment(np.where(m <= tol, m, 1e3)); out += [(y[j] - x[i]) / HZ for i, j in zip(r, c) if m[i, j] <= tol]
    return out


def onsets_score(gt, act, fps, rows, same, F0, F1, tol=1., cam=None, **kw):
    at, ids, _, _ = grid(gt, fps, F0, F1); on, S = label_onsets(act, at, ids); _, q, C, L = grid(rows, fps, F0, F1); sp = speed_onsets(C, L, cam=None if cam is None else cam_at(cam, at), **kw)
    a = [(t, ids[k]) for t, k in np.argwhere(on)]; col = {k: n for n, k in enumerate(ids)}
    b = [(t, same.get(q[k], -1)) for t, k in np.argwhere(sp)]; b = [(t, k) for t, k in b if k in col and S[t, col[k]] >= 0]
    return len(a), len(b), match(a, b, tol)


def summary(n, m, d): return f'人工 {n} 自動 {m} 找到 {len(d) / max(n, 1):.0%} 正確 {len(d) / max(m, 1):.0%} 時間差中位數 {np.median(np.abs(d)) if d else float("nan"):.1f} 秒'


if __name__ == '__main__':
    data = Path(__file__).parent.parent / 'data'
    if sys.argv[1] == 'baseline':
        Z = {p.stem: truth(p) for p in sorted(data.glob('?-????.zip'))}
        for p, (g, a, fps) in Z.items():
            n, m, d = onsets_score(g, a, fps, g, {k: k for k in np.unique(g[:, 1])}, 0, g[:, 0].max()); print(p, f'{g[:, 0].max() / fps:4.0f} 秒 {len(np.unique(g[:, 1])):3} 隻 框長 {np.median((g[:, 4:6] - g[:, 2:4]).max(1)):4.0f} px ', summary(n, m, d), flush=True)
        for go in (.3, .5, .8, 1.2):
            for still in (.15, .3, .5):
                r = [onsets_score(g, a, f, g, {k: k for k in np.unique(g[:, 1])}, 0, g[:, 0].max(), go=go, still=still) for g, a, f in Z.values()]; print('門檻', go, still, summary(sum(x[0] for x in r), sum(x[1] for x in r), sum((x[2] for x in r), [])), flush=True)
    else:
        g, a, fps = truth(data / f'{sys.argv[1]}.zip'); r = np.loadtxt(sys.argv[2], delimiter=',', ndmin=2, skiprows=1); F0, F1 = map(int, sys.argv[3:5]) if len(sys.argv) > 4 else (0, int(g[:, 0].max()))
        cut = lambda x: x[(x[:, 0] >= F0) & (x[:, 0] <= F1)]; t, same = tracking(cut(g), cut(r)); print({k: round(float(v), 3) for k, v in t.items()}); print(summary(*onsets_score(cut(g), a, fps, cut(r), same, F0, F1)))
