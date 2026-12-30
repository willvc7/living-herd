"""影像流程試跑：YOLOv9 偵測 → StrongSORT 追蹤 → 與人工標註對答案。設計在 Kaggle GPU 上執行。
python pipeline.py check|fetch|train|test|adapt|test2 暫存資料夾 輸出資料夾 [裝置]   每步都是全新程序，避免與筆記本核心已載入的舊套件混用"""
import json, os, shutil, sys, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import http.client, io
import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import data
from score import HIDDEN, iou, onsets_score, summary, tracking, truth

TRAIN, VAL, TEST = ('1-0003', '1-0023', '1-0024', '1-0090', '1-0101', '1-0130'), ('1-0076',), ('1-0043', '1-0071')
ADAPT = 300        # 測試影片前 300 格（10 秒）只供第二階段補標註；兩個階段都只用第 330 格以後計分
START = 330
TILE, OVER, STRIDE = 960, 200, 2          # 切片邊長、重疊；推論每 2 格取 1 格


def fetch_video(name, out, member='video.mp4', workers=12, step=8 << 20):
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
        for t in range(9):                             # 最多約 6 分鐘，足以等過伺服器的限流
            try: return read(a, min(a + step, e))
            except (OSError, http.client.HTTPException): time.sleep(min(60, 4 * 2 ** t))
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


def cut_tiles(root, part, name, file, every, end):
    """把一段影片第 end 格以前的大畫面切片；框至少六成在切片內才算。沒有狒狒的切片保留三成當背景。
    看不到的個體（被遮住、出畫面）與切到只剩一小塊的不標註，並塗灰，避免被當成狒狒或背景來學。"""
    rng = np.random.default_rng(0); n = 0; g, act, _ = truth(data.OUT / f'{name}.zip'); last = min(end - 1, int(g[:, 0].max())); cap = cv2.VideoCapture(str(file)); f = 0
    while f <= last and cap.grab():
        if f % every == 0:
            q = g[g[:, 0] == f]; b = q[:, 2:6]; seen = np.array([act.get((f, int(k))) not in HIDDEN for k in q[:, 1]], bool)
            if len(b):
                im = cap.retrieve()[1]
                if f == 0: (root / 'scenes').mkdir(exist_ok=True); cv2.imwrite(str(root / 'scenes' / f'{part}_{name}.jpg'), cv2.resize(im, None, fx=.25, fy=.25))
                for x, y in tiles(im.shape[1], im.shape[0]):
                    c = np.clip(b - [x, y, x, y], 0, TILE); full = (b[:, 2:] - b[:, :2]).prod(1); a = (c[:, 2:] - c[:, :2]).prod(1); keep = seen & (a > .6 * full)
                    if not keep.any() and ((a > 0).any() or rng.random() > .3): continue      # 只露出一點的不當背景
                    t0 = im[y:y + TILE, x:x + TILE]; t1 = t0.copy(); box = lambda z: (slice(int(z[1]), int(np.ceil(z[3]))), slice(int(z[0]), int(np.ceil(z[2]))))
                    for z in c[~keep & (a > 0)]: t1[box(z)] = 114
                    for z in c[keep]: t1[box(z)] = t0[box(z)]
                    s = f'{name}_{f}_{x}_{y}'; cv2.imwrite(str(root / 'images' / part / f'{s}.jpg'), t1); n += 1
                    (root / 'labels' / part / f'{s}.txt').write_text('\n'.join('0 ' + ' '.join(f'{q / TILE:.6f}' for q in ((l + p) / 2, (t + o) / 2, p - l, o - t)) for l, t, p, o in c[keep]))
        f += 1
    assert f > last - 5, f'{name} 只讀到第 {f} 格，應到 {last}；影片可能損壞'
    return f'{part} {name}: {n} 張'


def make_dataset(root, jobs):
    """jobs: [(train 或 val, 影片名, 檔案, 每幾格取一格, 結束影格)]"""
    root = Path(root)
    for part in ('train', 'val'):
        for d in ('images', 'labels'): (root / d / part).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as ex: print(*ex.map(lambda j: cut_tiles(root, *j), jobs), sep='\n', flush=True)
    (root / 'data.yaml').write_text(f'path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames: [baboon]\n'); return root / 'data.yaml'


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


def follow(file, boxes, tracker, stride=STRIDE, limit=None, first=0):
    """逐格追蹤；boxes(影格, 畫面) 回傳偵測框。回傳 [影格 編號 x1 y1 x2 y2]。"""
    cap = cv2.VideoCapture(str(file)); f = 0; out = []
    while cap.grab() and (limit is None or f < limit):
        if f >= first and f % stride == 0:
            im = cap.retrieve()[1]; t = np.asarray(tracker.update(boxes(f, im).astype(np.float32), im))
            out += [[f, r[4], *r[:4]] for r in t.reshape(-1, t.shape[-1] if t.size else 8)]
        f += 1
    assert limit is None or f >= limit - 5, f'{file} 只讀到第 {f} 格，應到 {limit}；影片可能損壞'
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


def evaluate(name, rows, last, cam=None, first=0):
    g, act, fps = truth(data.OUT / f'{name}.zip'); keep = lambda x: x[(x[:, 0] >= first) & (x[:, 0] <= last)]; g, r = keep(g), keep(fill(rows)); t, same = tracking(g, r)
    return dict({k: round(float(v), 3) for k, v in t.items()}, onset=summary(*onsets_score(g, act, fps, r, same, first, last, cam=cam)))


def strongsort(device, **kw):
    from boxmot.reid.specs import ReIDConfig
    from boxmot.trackers.strongsort.config import StrongSortConfig
    from boxmot.trackers.strongsort.tracker import StrongSort
    return StrongSort(StrongSortConfig(min_conf=.25, max_age=45, **kw), reid=ReIDConfig(device=device))


def run(name, file, model, out, device, first=START):
    """跑一段測試影片，只計 first 以後的影格。"""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); g, act, fps = truth(data.OUT / f'{name}.zip'); last = int(g[:, 0].max()); shown = {STRIDE * ((first + (last - first) * k // 4) // STRIDE) for k in (1, 2, 3)}; C = Camera()
    def auto(f, im):
        d = detect(model, im, device=device); C.update(f, im, d)
        if f in shown:
            v = im.copy()
            for b, c in ((g[g[:, 0] == f][:, 2:6], (0, 200, 0)), (d, (0, 0, 255))):          # 綠＝人工，紅＝自動
                for q in b: cv2.rectangle(v, tuple(map(int, q[:2])), tuple(map(int, q[2:4])), c, 3)
            cv2.imwrite(str(out / f'{name}_{f}.jpg'), cv2.resize(v, None, fx=.4, fy=.4))
        return d
    t = time.time(); r = follow(file, auto, strongsort(device), limit=last + 1, first=first); cam = np.array(C.rows)
    np.savetxt(out / f'{name}_auto.csv', r, '%.1f', ',', header='frame,id,x1,y1,x2,y2', comments=''); np.savetxt(out / f'{name}_camera.csv', cam, '%.6f', ',', header='frame,a,b,tx,c,d,ty', comments='')
    result = {'自動偵測＋追蹤': dict(evaluate(name, r, last, cam, first), seconds=round(time.time() - t)) if len(r) else '沒有任何軌跡'}
    g = g[g[:, 0] >= first]; same = {k: k for k in np.unique(g[:, 1])}; result['起步上限（人工框與身分）'] = summary(*onsets_score(g, act, fps, g, same, first, last, cam=cam)); result['鏡頭估計失敗格數'] = C.lost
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
    tmp, out = Path(tmp).resolve(), Path(out).resolve(); tmp.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True); os.chdir(tmp); t0 = time.time()
    V = {n: tmp / f'{n}.mp4' for n in TRAIN + VAL + TEST}; best = out / 'yolo/general/weights/best.pt'; tuned = out / 'yolo/adapted/weights/last.pt'
    def test(weights, name):
        from ultralytics import YOLO
        m = YOLO(str(weights))
        for n in TEST: print(name, n, json.dumps(run(n, V[n], m, out / 'result' / name, device), ensure_ascii=False, indent=1), flush=True)
    if step == 'check': check(tmp, device)
    elif step == 'fetch':
        data.fetch(TRAIN + VAL + TEST)
        for n, f in V.items(): t = time.time(); fetch_video(n, f); print(n, round(f.stat().st_size / 1e6), 'MB', round(time.time() - t), '秒', flush=True)
    elif step == 'train':                 # 第一階段：多場景，完全不看測試影片
        from ultralytics import YOLO
        d = make_dataset(tmp / 'ds', [('train', n, V[n], 20, 10 ** 9) for n in TRAIN] + [('val', n, V[n], 60, 10 ** 9) for n in VAL])
        shutil.copytree(tmp / 'ds/scenes', out / 'result/scenes', dirs_exist_ok=True)      # 供檢查訓練與測試場景是否相似
        YOLO('yolov9s.pt').train(data=str(d), epochs=20, patience=6, imgsz=TILE, batch=8, device=device, project=str(out / 'yolo'), name='general', exist_ok=True)
    elif step == 'test': test(best, 'general')
    elif step == 'adapt':                 # 第二階段：每段測試影片只加開頭 10 秒的標註；輪數事先固定，不用測試段挑選
        from ultralytics import YOLO
        d = make_dataset(tmp / 'ds2', [('train', n, V[n], 10, ADAPT) for n in TEST] + [('val', n, V[n], 120, 10 ** 9) for n in VAL])
        shutil.copytree(tmp / 'ds2/scenes', out / 'result/scenes', dirs_exist_ok=True)
        YOLO(str(best)).train(data=str(d), epochs=12, patience=0, imgsz=TILE, batch=8, device=device, project=str(out / 'yolo'), name='adapted', exist_ok=True)
    elif step == 'test2': test(tuned, 'adapted')
    else: raise SystemExit(f'沒有這個步驟：{step}')
    print(f'步驟 {step} 共 {(time.time() - t0) / 60:.1f} 分鐘', flush=True)


if __name__ == '__main__': main(*sys.argv[1:])
