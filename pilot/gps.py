"""把 Movebank 狒狒 GPS 轉成每日陣列：P[秒, 隻, 2]（公尺；缺值 NaN）。用法：python gps.py"""
import time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).parent / 'data' / 'gps'
LAT, LON = 0.35, 36.92

def convert():
    z = zipfile.ZipFile(D / 'baboons.zip'); name = next(n for n in z.namelist() if n.endswith('.csv') and 'MACOSX' not in n)
    c = ['timestamp', 'location-long', 'location-lat', 'individual-local-identifier']
    parts = []
    for x in pd.read_csv(z.open(name), usecols=c, chunksize=2_000_000, dtype={c[3]: str}):
        parts.append(pd.DataFrame(dict(s=(pd.to_datetime(x[c[0]], format='ISO8601').to_numpy('datetime64[s]').astype(np.int64)), x=(x[c[1]] - LON) * 111320 * np.cos(np.radians(LAT)), y=(x[c[2]] - LAT) * 110574, i=x[c[3]])))
    d = pd.concat(parts); ids = sorted(d.i.unique()); d['k'] = d.i.map({v: n for n, v in enumerate(ids)})
    day = (d.s + 3 * 3600) // 86400                          # 肯亞時間
    for n, (k, g) in enumerate(d.groupby(day)):
        s0 = k * 86400 - 3 * 3600 + 6 * 3600; t = (g.s - s0).to_numpy(); ok = (t >= 0) & (t < 43200)
        P = np.full((43200, len(ids), 2), np.nan, np.float32); P[t[ok], g.k.to_numpy()[ok]] = g[['x', 'y']].to_numpy()[ok]
        np.save(D / f'day{n + 1:02d}.npy', P)
        print(n + 1, pd.Timestamp(k * 86400, unit='s').date(), '隻', int(np.isfinite(P[..., 0]).any(0).sum()), '涵蓋 %.2f' % np.isfinite(P[..., 0]).mean(), '當日範圍外', int((~ok).sum()), flush=True)

if __name__ == '__main__':
    t = time.time(); convert(); print(round(time.time() - t), '秒')
