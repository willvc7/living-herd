"""影像流程試跑：YOLOv9 偵測 → StrongSORT 追蹤 → 與人工標註對答案。設計在 Kaggle GPU 上執行。
python pipeline.py check|fetch|train|test 暫存資料夾 輸出資料夾 [裝置]   每步都是全新程序，避免與筆記本核心已載入的舊套件混用"""
import json, os, sys, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import http.client, io
import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import data
from score import iou, onsets_score, summary, tracking, truth

TRAIN, TEST = ('1-0024', '1-0130', '1-0076'), ('1-0043', '1-0071')   # 最後一段訓練影片只用來驗證；測試影片一易一難
TILE, OVER, EVERY, STRIDE = 960, 200, 15, 2          # 切片邊長、重疊；訓練每 15 格取 1 格；推論每 2 格取 1 格


def fetch_video(name, out, member='video.mp4', workers=6, step=8 << 20):
    """只下載一段原影片：平行讀取壓縮檔中的對應範圍並即時解壓。"""
    out = Path(out)
    if out.exists(): return out
    raw = data.SplitZip(); i = next(x for x in zipfile.ZipFile(io.BufferedReader(raw, 1 << 16)).infolist() if x.filename.endswith(f'/{name}/{member}'))
    def read(a, b):
        d = b''
        while a < b:                                   # 範圍可能跨兩個分割檔
            k = data.bisect.bisect_right(raw.off, a) - 1; hi = min(b, raw.off[k + 1]); d += data.get(raw.urls[k], (a - raw.off[k], hi - raw.off[k] - 1)); a = hi
        return d
    def part(a):
        for t in range(6):
            try: return read(a, min(a + step, e))
            except (OSError, http.client.HTTPException): time.sleep(3 * (t + 1))
        raise IOError('下載失敗')
    h = i.header_offset; s = h + 30 + sum(data.struct.unpack('<HH', read(h + 26, h + 30))); e = s + i.compress_size
    z = zlib.decompressobj(-15) if i.compress_type == 8 else None; crc = 0; tmp = out.with_suffix('.part'); at = list(range(s, e, step))
    with ThreadPoolExecutor(workers) as ex, open(tmp, 'wb') as f:
        for n in range(0, len(at), workers * 2):       # 分批，避免佔滿記憶體
            for d in ex.map(part, at[n:n + workers * 2]):
                d = z.decompress(d) if z else d; crc = zlib.crc32(d, crc); f.write(d)
        if z: d = z.flush(); crc = zlib.crc32(d, crc); f.write(d)
    assert crc == i.CRC, '校驗碼不符'
    tmp.replace(out); return out


def tiles(w, h):
    g = lambda n: [0] if n <= TILE else [*range(0, n - TILE, TILE - OVER), n - TILE]
    return [(x, y) for y in g(h) for x in g(w)]


def make_dataset(videos, root, every=EVERY):
    """把大畫面切片；框至少六成在切片內才算。最後一段影片當驗證集。"""
    root = Path(root); rng = np.random.default_rng(0); count = {}
    for v, (name, file) in enumerate(videos.items()):
        part = 'val' if v == len(videos) - 1 else 'train'; g, _, _ = truth(data.OUT / f'{name}.zip')
        for d in ('images', 'labels'): (root / d / part).mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(file)); f = 0
        while cap.grab():
            if f % every == 0:
                b = g[g[:, 0] == f][:, 2:6]
                if len(b):
                    im = cap.retrieve()[1]
                    for x, y in tiles(im.shape[1], im.shape[0]):
                        c = np.clip(b - [x, y, x, y], 0, TILE); full = (b[:, 2:] - b[:, :2]).prod(1); c = c[(c[:, 2:] - c[:, :2]).prod(1) > .6 * full]
                        if not len(c) and rng.random() > .1: continue
                        s = f'{name}_{f}_{x}_{y}'; cv2.imwrite(str(root / 'images' / part / f'{s}.jpg'), im[y:y + TILE, x:x + TILE])
                        (root / 'labels' / part / f'{s}.txt').write_text('\n'.join('0 ' + ' '.join(f'{q / TILE:.6f}' for q in ((a + p) / 2, (r + o) / 2, p - a, o - r)) for a, r, p, o in c)); count[part] = count.get(part, 0) + 1
            f += 1
    (root / 'data.yaml').write_text(f'path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames: [baboon]\n'); return count


def nms(b, s, thr=.5):
    keep = []; o = np.argsort(-s)
    while len(o): keep.append(o[0]); o = o[1:][iou(b[o[:1]], b[o[1:]])[0] < thr] if len(o) > 1 else o[1:]
    return np.array(keep, int)


def detect(model, im, conf=.25, batch=8, **kw):
    """切片偵測後合併；被切片內側邊界截斷的框由相鄰切片負責。回傳 [x1 y1 x2 y2 分數 類別]。"""
    H, W = im.shape[:2]; at = tiles(W, H); out = []
    for n in range(0, len(at), batch):
        q = at[n:n + batch]
        for (x, y), r in zip(q, model.predict([im[y:y + TILE, x:x + TILE] for x, y in q], imgsz=TILE, conf=conf, verbose=False, **kw)):
            d = r.boxes.data.cpu().numpy()[:, :6]
            cut = ((d[:, 0] < 3) & (x > 0)) | ((d[:, 1] < 3) & (y > 0)) | ((d[:, 2] > TILE - 3) & (x + TILE < W)) | ((d[:, 3] > TILE - 3) & (y + TILE < H))
            d = d[~cut]; d[:, :4] += [x, y, x, y]; out.append(d)
    d = np.concatenate(out) if out else np.empty((0, 6)); return d[nms(d[:, :4], d[:, 4])] if len(d) else d.reshape(0, 6)


class Camera:
    """用背景特徵點（遮住動物）估計鏡頭的平移、旋轉與縮放，累積換算到第一格。"""
    def __init__(self, width=1320): self.width, self.prev, self.M, self.rows, self.lost = width, None, np.eye(3), [], 0
    def update(self, f, im, boxes):
        s = self.width / im.shape[1]; g = cv2.cvtColor(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = np.full(g.shape, 255, np.uint8)
        for x1, y1, x2, y2 in np.asarray(boxes)[:, :4] * s: mask[max(int(y1) - 4, 0):int(y2) + 5, max(int(x1) - 4, 0):int(x2) + 5] = 0
        if self.prev is not None:
            A = None; p0 = cv2.goodFeaturesToTrack(self.prev[0], 800, .01, 12, mask=self.prev[1])
            if p0 is not None:
                p1, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev[0], g, p0, None, winSize=(21, 21), maxLevel=3); ok = ok.ravel() == 1
                if ok.sum() >= 20: A, _ = cv2.estimateAffinePartial2D(p1[ok] / s, p0[ok] / s, ransacReprojThreshold=2 / s)
            if A is None: self.lost += 1
            else: self.M = self.M @ np.vstack([A, [0, 0, 1]])
        self.prev = g, mask; self.rows.append([f, *self.M[:2].ravel()])


def follow(file, boxes, tracker, stride=STRIDE, limit=None):
    """逐格追蹤；boxes(影格, 畫面) 回傳偵測框。回傳 [影格 編號 x1 y1 x2 y2]。"""
    cap = cv2.VideoCapture(str(file)); f = 0; out = []
    while cap.grab() and (limit is None or f < limit):
        if f % stride == 0:
            im = cap.retrieve()[1]; t = np.asarray(tracker.update(boxes(f, im).astype(np.float32), im))
            out += [[f, r[4], *r[:4]] for r in t.reshape(-1, t.shape[-1] if t.size else 8)]
        f += 1
    return np.array(out, float).reshape(-1, 6)


def fill(rows, gap=15):
    """補上略過的影格與短暫遺失（線性內插，最多 gap 格）。"""
    out = []
    for k in np.unique(rows[:, 1]):
        r = rows[rows[:, 1] == k]; r = r[np.argsort(r[:, 0])]
        for a, b in zip(r[:-1], r[1:]):
            n = int(b[0] - a[0]); out += [a + (b - a) * i / n for i in range(n)] if 0 < n <= gap else [a]
        out.append(r[-1])
    return np.array(out)


def evaluate(name, rows, last, cam=None):
    g, act, fps = truth(data.OUT / f'{name}.zip'); g = g[g[:, 0] <= last]; r = fill(rows); r = r[r[:, 0] <= last]; t, same = tracking(g, r)
    return dict({k: round(float(v), 3) for k, v in t.items()}, onset=summary(*onsets_score(g, act, fps, r, same, 0, last, cam=cam)))


def strongsort(device):
    from boxmot.reid.specs import ReIDConfig
    from boxmot.trackers.strongsort.config import StrongSortConfig
    from boxmot.trackers.strongsort.tracker import StrongSort
    return StrongSort(StrongSortConfig(min_conf=.25, max_age=45), reid=ReIDConfig(device=device))


def run(name, file, model, out, device):
    """跑一段測試影片。人工框＋同一個追蹤器是對照：兩者的差距來自偵測。"""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); g, act, fps = truth(data.OUT / f'{name}.zip'); last = int(g[:, 0].max()); shown = {STRIDE * (last * k // (4 * STRIDE)) for k in (1, 2, 3)}
    by = {f: g[g[:, 0] == f][:, 2:6] for f in range(0, last + 1, STRIDE)}
    def auto(f, im):
        d = detect(model, im, device=device); C.update(f, im, d)
        if f in shown:
            v = im.copy()
            for b, c in ((by[f], (0, 200, 0)), (d, (0, 0, 255))):          # 綠＝人工，紅＝自動
                for q in b: cv2.rectangle(v, tuple(map(int, q[:2])), tuple(map(int, q[2:4])), c, 3)
            cv2.imwrite(str(out / f'{name}_{f}.jpg'), cv2.resize(v, None, fx=.4, fy=.4))
        return d
    human = lambda f, im: np.c_[by[f], np.full(len(by[f]), .9), np.zeros(len(by[f]))]
    result = {}; C = Camera(); cam = None
    for k, boxes in (('自動偵測＋追蹤', auto), ('人工框＋追蹤', human)):
        t = time.time(); r = follow(file, boxes, strongsort(device), limit=last + 1); np.savetxt(out / f'{name}_{"auto" if boxes is auto else "human"}.csv', r, '%.1f', ',', header='frame,id,x1,y1,x2,y2', comments='')
        if cam is None: cam = np.array(C.rows); np.savetxt(out / f'{name}_camera.csv', cam, '%.6f', ',', header='frame,a,b,tx,c,d,ty', comments='')
        result[k] = dict(evaluate(name, r, last, cam), seconds=round(time.time() - t)) if len(r) else '沒有任何軌跡'
    same = {k: k for k in np.unique(g[:, 1])}; n = onsets_score(g, act, fps, g, same, 0, last, cam=cam); result['起步上限（人工框與身分）'] = summary(*n); result['鏡頭估計失敗格數'] = C.lost
    (out / f'{name}.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf8'); return result


def check(tmp, device):
    """下載影片前，先用假資料走過訓練、偵測與追蹤，及早發現套件問題。"""
    import scipy, torch, ultralytics
    print('numpy', np.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__, 'cv2', cv2.__version__, flush=True)
    rng = np.random.default_rng(0); im = rng.integers(0, 255, (1000, 1000, 3), np.uint8); root = tmp / 'check'
    for d in ('images', 'labels'): (root / d).mkdir(parents=True, exist_ok=True)
    for i in range(4): cv2.imwrite(str(root / 'images' / f'{i}.jpg'), im[:320, :320]); (root / 'labels' / f'{i}.txt').write_text('0 .5 .5 .3 .3')
    (root / 'data.yaml').write_text(f'path: {root.resolve().as_posix()}\ntrain: images\nval: images\nnames: [baboon]\n')
    ultralytics.YOLO('yolov9s.pt').train(data=str(root / 'data.yaml'), epochs=1, imgsz=320, batch=2, device=device, project=str(root / 'run'), name='x', exist_ok=True, verbose=False)
    detect(ultralytics.YOLO(str(root / 'run/x/weights/best.pt')), im, device=device)
    k = strongsort(device)
    for _ in range(5): r = k.update(np.array([[100, 100, 200, 200, .9, 0], [500, 500, 600, 600, .9, 0]], np.float32), im)
    assert len(r) == 2, r; print('檢查通過：訓練、偵測、追蹤都能執行')


def main(step, tmp, out, device='cuda:0'):
    tmp, out = Path(tmp).resolve(), Path(out).resolve(); tmp.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True); os.chdir(tmp)
    V = {n: tmp / f'{n}.mp4' for n in TRAIN + TEST}
    if step == 'check': check(tmp, device)
    elif step == 'fetch':
        data.fetch(TRAIN + TEST)
        for n, f in V.items(): t = time.time(); fetch_video(n, f); print(n, round(f.stat().st_size / 1e6), 'MB', round(time.time() - t), '秒', flush=True)
    elif step == 'train':
        from ultralytics import YOLO
        print(make_dataset({n: V[n] for n in TRAIN}, tmp / 'ds'), flush=True)
        YOLO('yolov9s.pt').train(data=str(tmp / 'ds/data.yaml'), epochs=30, patience=8, imgsz=TILE, batch=8, device=device, project=str(out / 'yolo'), name='baboon', exist_ok=True)
    elif step == 'test':
        from ultralytics import YOLO
        m = YOLO(str(out / 'yolo/baboon/weights/best.pt'))
        for n in TEST: print(n, json.dumps(run(n, V[n], m, out / 'result', device), ensure_ascii=False, indent=1), flush=True)
    else: raise SystemExit(f'沒有這個步驟：{step}')


if __name__ == '__main__': main(*sys.argv[1:])
