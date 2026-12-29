"""豬隻標註：只從 annotated.tar 讀出 24 個小檔。用法：python pig.py fetch｜python pig.py run"""
from dataclasses import replace
from pathlib import Path
import json, sys, tarfile, urllib.request
import numpy as np
from contagion import Config, analyse_video, summarise

URL = 'https://drive.usercontent.google.com/download?id=1awlVJav7nRWnxHVNSCdnQXinQgbxGEdd&export=download&confirm=t'
OUT = Path(__file__).parent / 'data' / 'pigs'
MOVE = {'walk', 'run', 'chase'}
MAIN = Config(hz=2, radius=1.5)
LATE = replace(MAIN, recent=(5.5, 10.0))


def read(a, n):
    q = urllib.request.Request(URL, headers={'Range': f'bytes={a}-{a + n - 1}'})
    with urllib.request.urlopen(q, timeout=60) as r:
        assert r.status == 206, '伺服器未回傳分段內容'
        return r.read()


def fetch():
    OUT.mkdir(parents=True, exist_ok=True); p = total = 0
    while (h := read(p, 512)) != bytes(512):
        t = tarfile.TarInfo.frombuf(h, 'utf8', 'surrogateescape')
        parts = t.name.split('/')
        if parts[-1] in ('output.json', 'times.txt') and t.size < 2e6:
            (OUT / '_'.join(parts[-3:])).write_bytes(read(p + 512, t.size)); total += t.size
        p += 512 + (t.size + 511) // 512 * 512
    print(f'{len(list(OUT.iterdir()))} 個檔案，{total / 1e6:.1f} MB')


def load(path, T=600):
    """框在兩次標註間內插，行為沿用上一次標註（依資料說明）。回傳 移動 S[T,N]（-1 看不到）、位置 P（體長）、原始標籤。"""
    pigs = json.loads(path.read_text())['objects']; N = len(pigs)
    B = np.full((T, N, 4), np.nan); lab = np.full((T, N), '', object)
    for i, o in enumerate(pigs):
        f = sorted((x for x in o['frames'] if 0 <= x['frameNumber'] < T), key=lambda x: x['frameNumber'])
        if not f: continue
        k = np.array([x['frameNumber'] for x in f]); box = np.array([[x['bbox'][c] for c in ('x', 'y', 'width', 'height')] for x in f], float)
        at = np.arange(k[0], T); prev = np.searchsorted(k, at, 'right') - 1
        for c in range(4): B[at, i, c] = np.interp(at, k, box[:, c])
        for t, j in zip(at, prev): lab[t, i] = (f[j].get('behaviour') or '') if f[j].get('visible', True) else ''
    S = np.where(lab == '', -1, np.isin(lab.astype(str), list(MOVE)).astype(int))
    size = np.nanmedian(np.maximum(B[..., 2], B[..., 3]))
    P = (B[..., :2] + B[..., 2:] / 2) / size; P[S < 0] = np.nan
    return S, P, lab


def run():
    files = sorted(OUT.glob('*output.json')); clips = [load(p) for p in files]
    for name, c in [('主要窗', MAIN), ('延後窗', LATE)]:
        for r in (1.5, 1., 2.):
            rows = [analyse_video(S, P, 1, replace(c, radius=r)) for S, P, _ in clips]
            print(name, '半徑', r, {k: round(float(v), 4) for k, v in summarise(rows).items()}, '各段事件', [len(x) for x in rows])


if __name__ == '__main__':
    {'fetch': fetch, 'run': run}[sys.argv[1]]()
