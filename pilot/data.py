"""BaboonLand 標註：只從 61.7 GB 的分割壓縮檔取出標註（壓縮後約 35 MB），不下載影片。

python data.py fetch [影片名 ...]   下載標註到 data/（不給名稱 = 全部 17 段）
"""
import bisect, io, json, struct, sys, urllib.request, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

REPO = 'imageomics/BaboonLand'
OUT = Path(__file__).parent / 'data'
HIDDEN = {'Out of Frame', 'Occluded'}
UA = {'User-Agent': 'python-client'}


def get(url, rng=None):
    h = dict(UA, Range=f'bytes={rng[0]}-{rng[1]}') if rng else UA
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
        if rng and r.status != 206:
            raise IOError('伺服器不支援分段讀取，停止以免下載整個檔案')
        return r.read()


class SplitZip(io.RawIOBase):
    """把多個分割檔當成一個可隨機讀取的檔案。"""
    def __init__(self, block=1 << 19):
        info = json.loads(get(f'https://huggingface.co/api/datasets/{REPO}'))
        self.sha = info['sha']
        tree = json.loads(get(f'https://huggingface.co/api/datasets/{REPO}/tree/{self.sha}/BaboonLand?limit=1000'))
        parts = sorted((x['path'], x['size']) for x in tree if '/dataset.zip.part' in x['path'])
        self.urls = [f'https://huggingface.co/datasets/{REPO}/resolve/{self.sha}/{p}' for p, _ in parts]
        self.off = [0]
        for _, n in parts:
            self.off.append(self.off[-1] + n)
        self.pos, self.block, self.cache, self.net = 0, block, {}, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o + (0, self.pos, self.off[-1])[w]
        return self.pos

    def _block(self, b):
        if b not in self.cache:
            a, end, out = b * self.block, min((b + 1) * self.block, self.off[-1]), b''
            while a < end:
                i = bisect.bisect_right(self.off, a) - 1
                hi = min(end, self.off[i + 1])
                out += get(self.urls[i], (a - self.off[i], hi - self.off[i] - 1))
                a = hi
            self.net += len(out)
            if len(self.cache) > 32:
                self.cache.pop(next(iter(self.cache)))
            self.cache[b] = out
        return self.cache[b]

    def readinto(self, buf):
        b, o = divmod(self.pos, self.block)
        d = self._block(b)[o:o + len(buf)] if self.pos < self.off[-1] else b''
        buf[:len(d)] = d
        self.pos += len(d)
        return len(d)


def video_fps(f):
    """從 MP4 檔頭取得影格率。"""
    f.seek(0, 2); size = f.tell(); pos = 0
    while pos < size:
        f.seek(pos); n, k = struct.unpack('>I4s', f.read(8)); head = 8
        if n == 1: n = struct.unpack('>Q', f.read(8))[0]; head = 16
        if k == b'moov':
            m = f.read(n - head); break
        pos += n
    i = 0
    while (i := m.find(b'mdhd', i)) >= 0:
        v = m[i + 4]
        scale, dur = struct.unpack('>II', m[i + 16:i + 24]) if v == 0 else struct.unpack('>IQ', m[i + 24:i + 36])
        h = m.find(b'hdlr', i)
        if m[h + 12:h + 16] == b'vide':
            z = m.find(b'stsz', h)
            return struct.unpack('>I', m[z + 12:z + 16])[0] / (dur / scale)
        i += 4
    raise ValueError('找不到影像軌')


def fetch(names=()):
    raw = SplitZip()
    z = zipfile.ZipFile(io.BufferedReader(raw, 1 << 16))
    clips = {}
    for i in z.infolist():
        clips.setdefault(i.filename.split('/')[1], []).append(i)
    OUT.mkdir(exist_ok=True)
    for name, items in sorted(clips.items()):
        if not name or (names and name not in names) or (OUT / f'{name}.zip').exists():
            continue
        # 原影片在壓縮檔內無法跳讀；改讀最小的裁切片。
        # 注意：作者程式把裁切片寫死為 29.97 fps，並非由原影片獨立確認
        mp4 = min((i for i in items if '/mini-scenes/' in i.filename and i.filename.endswith('.mp4')),
                  key=lambda i: i.compress_size)
        fps = video_fps(io.BytesIO(z.read(mp4)))
        tmp = OUT / f'{name}.part'
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as o:
            o.writestr('meta.json', json.dumps(dict(fps=fps, revision=raw.sha)))
            for i in items:
                if i.filename.endswith('.xml'):
                    o.writestr(i.filename.split(name + '/', 1)[1], z.read(i))
        tmp.replace(OUT / f'{name}.zip')
        print(f'{name} fps={fps:.3f} 累計下載 {raw.net / 1e6:.1f} MB', flush=True)


def load(path, hz=5, pixels=False):
    """回傳 S[T, N]、P[T, N, 2]（體長；每格以當時的體型中位數換算）、行為名稱。pixels=True 時 P 為像素，另回傳整段的體長。"""
    with zipfile.ZipFile(path) as z:
        fps = json.loads(z.read('meta.json'))['fps']
        tracks = {}
        for tr in ET.fromstring(z.read('tracks.xml')).iter('track'):
            tracks[tr.get('id')] = np.array([[float(b.get(k)) for k in ('frame', 'xtl', 'ytl', 'xbr', 'ybr')]
                                             for b in tr.iter('box') if b.get('outside') == '0'])
        acts = {}
        for n in z.namelist():
            if n.startswith('actions/'):
                acts[n[8:-4]] = {int(p.get('frame')): p.findtext('attribute')
                                 for p in ET.fromstring(z.read(n)).iter('points') if p.get('outside') == '0'}
    ids = [k for k in tracks if k in acts and len(tracks[k])]
    names = sorted({a for k in ids for a in acts[k].values() if a} - HIDDEN)
    F = int(max(tracks[k][-1, 0] for k in ids)) + 1
    S = np.full((F, len(ids)), -1); C = np.full((F, len(ids), 2), np.nan); L = np.full((F, len(ids)), np.nan)
    for j, k in enumerate(ids):
        b = tracks[k]; f = b[:, 0].astype(int)
        C[f, j] = (b[:, 1:3] + b[:, 3:5]) / 2
        L[f, j] = (b[:, 3:5] - b[:, 1:3]).max(1)
        # 行為檔的第 n 格 = 該個體第 n 個有框的影格，不是原影片影格
        S[f, j] = [names.index(a) if (a := acts[k].get(n)) in names else -1 for n in range(len(f))]
    pick = np.round(np.arange(0, F - 1, fps / hz)).astype(int)
    scale = np.nanmedian(np.where(np.isfinite(L), L, np.nan), axis=1)[pick]
    if pixels: return S[pick], C[pick], names, float(np.nanmedian(scale))
    return S[pick], C[pick] / scale[:, None, None], names


if __name__ == '__main__' and sys.argv[1:2] == ['fetch']:
    fetch(sys.argv[2:])
