"""豬舍影像流程：YOLOv9 偵測 → StrongSORT 追蹤 → 與 Edinburgh Pig 人工標註對答案。設計在 Kaggle GPU 上執行。
python pig_pipeline.py check|fetch|train|control|test|pen 暫存資料夾 輸出資料夾 [裝置]
環境變數 FOLD=2：訓練與測試對調，用來驗證看過第一次結果後才寫的封閉欄追蹤（pen_track.py）"""
import http.client, json, os, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import pig, score
from pipeline import check, fill, follow, strongsort

# 依日期切分：用較早的日期訓練，用較晚的日期測試
TRAIN = ('2019_11_05_000002', '2019_11_05_000009', '2019_11_11_000016', '2019_11_11_000028', '2019_11_11_000036', '2019_11_15_000033')
VAL = ('2019_11_22_000010',)
TEST = ('2019_11_28_000113', '2019_12_02_000005', '2019_12_02_000208', '2019_12_10_000060', '2019_12_10_000078')
if os.environ.get('FOLD') == '2': TRAIN, TEST = TEST, TRAIN
FRAMES, FPS, SIZE, EPOCHS = 1800, 6, 1280, 40
NEXT_PEN = np.array([(440, 0), (1280, 0), (1280, 210)])          # 圍欄上緣外側是隔壁欄，那裡的豬沒有標註
GO, STILL = .3, .3                                               # 起步：1 秒內移動 ≥ 0.3 體長，之前 1 秒 < 0.3
score.HZ = 2                                                     # 標註每秒 2 格；計分一律用標註格號 n


def frame(n): return 3 * n - 1                                   # 標註第 n 格對應影片第 3n-1 格（以移動中的豬核對，見 VISION.md）


def hide(im): return cv2.fillPoly(im.copy(), [NEXT_PEN], (114, 114, 114))


def truth(name):
    """框 [n, 編號, 四角]（標註之間線性內插）、行為 {(n, 編號): 名稱}。"""
    rows, act = [], {}
    for k, o in enumerate(json.loads((pig.OUT / f'{name}_output.json').read_text())['objects']):
        f = sorted((x for x in o['frames'] if 0 <= x['frameNumber'] < FRAMES // 3), key=lambda x: x['frameNumber']); at = [x['frameNumber'] for x in f]; t = np.arange(at[0], FRAMES // 3)
        b = np.array([[x['bbox'][c] for c in ('x', 'y', 'width', 'height')] for x in f], float); b[:, 2:] += b[:, :2]
        q = np.stack([np.interp(t, at, b[:, c]) for c in range(4)], 1); rows += [[n, k, *z] for n, z in zip(t, q)]
        act.update({(int(n), k): f[j].get('behaviour') or '' for n, j in zip(t, np.searchsorted(at, t, 'right') - 1)})
    rows = np.array(rows, float); return rows[rows[:, 0] >= 1], act


def fetch(videos):
    """依壓縮檔目錄只取 12 段彩色影片與標註。"""
    def read(a, n):
        for t in range(9):                                       # 最多約 6 分鐘，足以等過短暫限流
            try:
                d = pig.read(a, n); assert len(d) == n; return d
            except (OSError, AssertionError, http.client.HTTPException) as e: err = e; time.sleep(min(60, 4 * 2 ** t))
        raise IOError(f'Google Drive 下載失敗（可能超過當日流量，請隔天再試）：{err}')
    pig.OUT.mkdir(parents=True, exist_ok=True); p, todo, step = 0, [], 8 << 20
    while (h := read(p, 512)) != bytes(512):
        i = tarfile.TarInfo.frombuf(h, 'utf8', 'surrogateescape'); q = i.name.split('/'); name = '_'.join(q[-3:-1])
        if q[-1] == 'output.json': (pig.OUT / f'{name}_output.json').write_bytes(read(p + 512, i.size))
        elif q[-1] == 'color.mp4': todo.append((name, p + 512, i.size))
        p += 512 + (i.size + 511) // 512 * 512
    assert {n for n, *_ in todo} == set(TRAIN + VAL + TEST), todo
    for name, a, size in todo:
        out = videos / f'{name}.mp4'; t = time.time()
        if out.exists(): continue
        at = list(range(0, size, step)); tmp = out.with_suffix('.part')
        with ThreadPoolExecutor(6) as ex, open(tmp, 'wb') as f:
            for n in range(0, len(at), 12):
                for d in ex.map(lambda b: read(a + b, min(step, size - b)), at[n:n + 12]): f.write(d)
        cap = cv2.VideoCapture(str(tmp)); n = 0
        while cap.grab(): n += 1
        cap.release(); assert n == FRAMES, f'{name} 應有 {FRAMES} 格，讀到 {n} 格；影片可能損壞'
        tmp.replace(out); print(name, round(size / 1e6), 'MB', round(time.time() - t), '秒', flush=True)


def make_dataset(root, videos, every=5):
    for part, names in (('train', TRAIN), ('val', VAL)):
        for d in ('images', 'labels'): (root / d / part).mkdir(parents=True, exist_ok=True)
        for name in names:
            g, _ = truth(name); cap = cv2.VideoCapture(str(videos / f'{name}.mp4')); f = k = 0
            while cap.grab():
                n = (f + 1) // 3
                if (f + 1) % (3 * every) == 0 and n < FRAMES // 3:
                    im = hide(cap.retrieve()[1]); H, W = im.shape[:2]; b = np.clip(g[g[:, 0] == n][:, 2:6], 0, [W, H, W, H]) / [W, H, W, H]; k += 1
                    cv2.imwrite(str(root / 'images' / part / f'{name}_{n}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    (root / 'labels' / part / f'{name}_{n}.txt').write_text('\n'.join(f'0 {(l + r) / 2:.6f} {(t + o) / 2:.6f} {r - l:.6f} {o - t:.6f}' for l, t, r, o in b))
                f += 1
            assert f >= FRAMES - 5, f'{name} 只讀到第 {f} 格'; print(part, name, k, '張', flush=True)
    (root / 'data.yaml').write_text(f'path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames: [pig]\n'); return root / 'data.yaml'


def onsets(rows):
    """軌跡以速度規則判定的起步 [(n, 編號)]。鏡頭固定，不需估計。"""
    at, ids, C, L = score.grid(rows, 2, 1, FRAMES // 3); still = np.tile(np.eye(3)[:2], (len(at), 1, 1))
    return [(t, ids[k]) for t, k in np.argwhere(score.speed_onsets(C, L, go=GO, still=STILL, cam=still))]


def evaluate(name, rows):
    """rows 以影片格號記錄；只在有標註的格計分。回傳各項計數，供合併多段影片。"""
    g, act = truth(name); r = fill(rows, gap=FPS); r = r[(r[:, 0] + 1) % 3 == 0]; r[:, 0] = (r[:, 0] + 1) / 3; r = r[(r[:, 0] >= 1) & (r[:, 0] < FRAMES // 3)]
    t, same = score.tracking(g, r); hit = np.zeros(len(g), bool)
    for n in np.unique(g[:, 0]):
        a, b = np.flatnonzero(g[:, 0] == n), r[r[:, 0] == n]
        if len(b): m = score.iou(g[a, 2:6], b[:, 2:6]); i, j = score.linear_sum_assignment(-np.where(m >= .5, m, 0)); hit[a[i]] = m[i, j] >= .5
    walk = np.array([act[int(n), int(k)] in pig.MOVE for n, k in g[:, :2]]); a = onsets(g); b = [(n, same.get(k, -1)) for n, k in onsets(r)]
    return dict({k: round(float(v), 3) for k, v in t.items()}, walk=[int(hit[walk].sum()), int(walk.sum())], onset=[len(a), len(b), len(score.match(a, b, 1.))], tracks=len(np.unique(r[:, 1])))


def run(name, video, boxes, out, device):
    """boxes(影格, 畫面) → [x1 y1 x2 y2 分數 類別]；同時保存追蹤前的框，供區分偵測與追蹤的錯誤。"""
    out.mkdir(parents=True, exist_ok=True); g, _ = truth(name); raw = []; t = time.time()
    def auto(f, im):
        d = boxes(f, im); raw.extend([f, *q[:5]] for q in d)
        if f in (frame(150), frame(300), frame(450)):
            v = im.copy()
            for bs, c in ((g[g[:, 0] == (f + 1) // 3][:, 2:6], (0, 200, 0)), (d, (0, 0, 255))):
                for q in bs: cv2.rectangle(v, tuple(map(int, q[:2])), tuple(map(int, q[2:4])), c, 2)
            cv2.imwrite(str(out / f'{name}_{f}.jpg'), v)
        return d
    r = follow(video, auto, strongsort(device, use_cmc=False), stride=1, limit=FRAMES)      # 鏡頭固定；內建的鏡頭補償在合成測試中會誤判而讓全部個體同時斷軌
    np.savetxt(out / f'{name}_boxes.csv', np.array(raw).reshape(-1, 6), '%.3f', ',', header='frame,x1,y1,x2,y2,conf', comments='')
    np.savetxt(out / f'{name}_auto.csv', r, '%.1f', ',', header='frame,id,x1,y1,x2,y2', comments='')
    s = dict(evaluate(name, r), seconds=round(time.time() - t)) if len(r) else None; print(out.name, name, s, flush=True); return s


def verdict(R):
    """合格標準在執行前訂定，見 VISION.md。"""
    S = [x for x in R.values() if x]; frac = lambda k, a, b: sum(x[k][a] for x in S) / max(sum(x[k][b] for x in S), 1); full = len(S) == len(TEST)
    items = {'每段：找到與正確都 ≥ 85%': full and all(min(x['recall'], x['precision']) >= .85 for x in S), '每段：IDF1 ≥ 0.80': full and all(x['IDF1'] >= .8 for x in S), '每段：每隻互換 ≤ 1 次／5 分鐘': full and all(x['per_animal'] <= 1 for x in S),
             '合計：走動中的豬找到 ≥ 85%': full and frac('walk', 0, 1) >= .85, '合計：起步找到與正確都 ≥ 80%': full and min(frac('onset', 2, 0), frac('onset', 2, 1)) >= .8}
    return {'走動中找到': round(frac('walk', 0, 1), 3), '起步找到': round(frac('onset', 2, 0), 3), '起步正確': round(frac('onset', 2, 1), 3), **{k: '合格' if v else '不合格' for k, v in items.items()}, '總結': '合格' if all(items.values()) else '不合格'}


def human(name):
    """對照組：人工框（內插到每一格）。若這組也不合格，問題在追蹤而非偵測。"""
    g, _ = truth(name); B = {k: g[g[:, 1] == k] for k in np.unique(g[:, 1])}
    def boxes(f, im):
        n = (f + 1) / 3; return np.array([[*(np.interp(n, q[:, 0], q[:, c]) for c in range(2, 6)), .9, 0] for q in B.values() if n >= q[0, 0]]).reshape(-1, 6)
    return boxes


def main(step, tmp, out, device='cuda:0'):
    tmp, out = Path(tmp).resolve(), Path(out).resolve(); tmp.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True); os.chdir(tmp); t0 = time.time(); V = lambda n: tmp / f'{n}.mp4'
    if step == 'check': check(tmp, device)
    elif step == 'fetch': fetch(tmp)
    elif step == 'train':
        from ultralytics import YOLO
        YOLO('yolov9s.pt').train(data=str(make_dataset(tmp / 'pigs', tmp)), epochs=EPOCHS, patience=10, imgsz=SIZE, batch=8, device=device, project=str(out / 'yolo'), name='pig', exist_ok=True)
    elif step in ('control', 'test'):
        if step == 'test':
            from ultralytics import YOLO
            m = YOLO(str(out / 'yolo/pig/weights/best.pt')); find = lambda n: lambda f, im: m.predict(hide(im), imgsz=SIZE, conf=.25, verbose=False, device=device)[0].boxes.data.cpu().numpy()[:, :6]
        else: find = human
        R = {n: run(n, V(n), find(n), out / 'result' / step, device) for n in TEST}; R['判定'] = verdict(R)
        (out / 'result' / f'{step}.json').write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding='utf8'); print(json.dumps(R['判定'], ensure_ascii=False, indent=1))
    elif step == 'pen':                   # 同一批偵測框改用封閉欄追蹤
        import pen_track
        R = pen_track.rescore(out / 'result/test', TEST); (out / 'result/pen.json').write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding='utf8'); print(json.dumps(R['判定'], ensure_ascii=False, indent=1))
    else: raise SystemExit(f'沒有這個步驟：{step}')
    print(f'步驟 {step} 共 {(time.time() - t0) / 60:.1f} 分鐘', flush=True)


if __name__ == '__main__': main(*sys.argv[1:])
