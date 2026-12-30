"""UAS（Universal Action Space）單獨測試：用人工框裁出每隻狒狒，凍結的 Video Swin-B 只取特徵，再訓練一層線性分類器。
不經過偵測與追蹤，只回答「給正確的框，UAS 能不能認出動作」。設計與合格標準見 UAS.md。
python uas.py check|features|score 暫存目錄 輸出目錄"""
import functools, hashlib, http.client, io, json, os, subprocess, sys, time, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import data, score
from herd import GROUP, STATES

# 同一組的場景相似或連續拍攝，測試時整組一起排除
SETS = (('1-0003', '1-0043', '2-0043'), ('1-0023', '1-0024', '2-0023', '2-0024', '2-0025'), ('1-0071', '1-0130', '2-0128'), ('1-0090', '2-0082'), ('1-0047',), ('1-0076',), ('1-0095',), ('1-0101',))
NAMES = ('河床', '樹叢', '深色岩壁', '淺色岩壁', '乾地', '褐土', '1-0095', '1-0101')
SET = {n: i for i, g in enumerate(SETS) for n in g}
DENSE = ('1-0043', '1-0071')             # 逐時預測，拿來判斷起步
LEN, CAP, HOP = 32, 250, 6                # 32 格約 1.07 秒，與 UAS 的 ChimpBehave 設定相同；每段影片每類最多 250 個；逐時預測每 0.2 秒一次
URL = 'https://github.com/franktpmvu/Universal-Action-Space/releases/download/Pre-train/swin_base_patch244_window877_kinetics%s_22k.pth'
SHA = {'600': '908cf24cfe5ef1b71ebe16bc98391a66f90d5a2ef48e424da0345d8dc8847e8f', '400': '6848f60df7ae32dec7a0a167e61fab66b2e67f65147d0c05a9bc3196c677ea33'}


class Clips:
    """平行讀取資料集附的個體短片（mini-scenes）；影片只留在記憶體。"""
    def __init__(self):
        self.raw = data.SplitZip(); self.z = zipfile.ZipFile(io.BufferedReader(self.raw, 1 << 16)); self.info = {}
        for i in self.z.infolist():
            if '/mini-scenes/' in i.filename and i.filename.endswith('.mp4'): p = i.filename.split('/'); self.info[p[1], int(p[-1][:-4])] = i

    def read(self, a, b):
        d = b''; r = self.raw
        while a < b:                                   # 範圍可能跨兩個分割檔
            k = data.bisect.bisect_right(r.off, a) - 1; hi = min(b, r.off[k + 1])
            for t in range(9):
                try: d += data.get(r.urls[k], (a - r.off[k], hi - r.off[k] - 1)); break
                except (OSError, http.client.HTTPException):
                    if t == 8: raise
                    time.sleep(min(60, 4 * 2 ** t))
            a = hi
        return d

    def get(self, key):
        i = self.info[key]; d = self.read(i.header_offset, i.header_offset + 30 + len(i.filename.encode()) + 512 + i.compress_size)   # 多讀一點，省去另外查檔頭長度
        s = 30 + sum(data.struct.unpack('<HH', d[26:30])); d = d[s:s + i.compress_size]
        d = zlib.decompress(d, -15) if i.compress_type == 8 else d
        assert zlib.crc32(d) == i.CRC, f'{key} 校驗碼不符'
        return d


@functools.lru_cache(None)
def tracks(name):
    """每隻個體的影格編號、框、每格狀態（-1＝看不到）。行為檔第 n 格＝該個體第 n 個框＝短片第 n 格。"""
    g, act, fps = score.truth(data.OUT / f'{name}.zip'); T = {}
    for b in np.split(g, np.flatnonzero(np.diff(g[:, 1])) + 1):       # 標註檔依個體排列
        k = int(b[0, 1]); assert k not in T; f = b[:, 0].astype(int); T[k] = f, b[:, 2:6], np.array([GROUP.get(act.get((n, k)), -1) for n in f])
    return T, g, act, fps


def plan(videos=None):
    """要取特徵的片段：[影片, 個體, 起始格, 狀態, 種類(0 單一行為, 1 逐時), 時刻]。"""
    out, total = [], {}
    for n in videos or sorted(SET):
        T, g, act, fps = tracks(n); W = [[] for _ in STATES]
        for k, (f, b, s) in T.items():
            for i in range(0, len(s) - LEN + 1, LEN):
                if s[i] >= 0 and (s[i:i + LEN] == s[i]).all(): W[s[i]].append((n, k, i, int(s[i]), 0, -1))
        for c, w in enumerate(W):
            total[n, c] = len(w); out += [w[j] for j in np.unique(np.linspace(0, len(w) - 1, min(CAP, len(w))).round().astype(int))] if w else []
        if n in DENSE:
            at = np.round(np.arange(0, int(g[:, 0].max()), fps / score.HZ)).astype(int)
            for k, (f, b, s) in T.items():
                w = {x: i for i, x in enumerate(f)}; out += [(n, k, w[x] - LEN // 2, int(s[w[x]]), 1, t) for t, x in enumerate(at) if x in w and s[w[x]] >= 0]
    return out, total


def crops(mp4, jobs, box):
    """依序解碼，產生 (工作, 裁切方式, 32x224x224x3)。裁切大小在片段內固定，避免畫面忽大忽小。"""
    import av, cv2
    n = len(box); need = {}
    for j, i in jobs:
        ix = np.clip(np.arange(i, i + LEN), 0, n - 1); need[j] = ix
    order = sorted(need, key=lambda j: need[j][-1]); keep = {}; q = 0; low = {}; m = 10 ** 9
    for j in reversed(order): m = min(m, need[j][0]); low[j] = m
    def cut(j):
        ix = need[j]; side = np.median((box[ix, 2:] - box[ix, :2]).max(1)) * 1.5
        for v, s in enumerate((min(side, 300), 300)):
            if v and j in only: continue
            s = max(24, int(s)); y, x = (300 - s) // 2, (400 - s) // 2
            yield j, v, np.stack([cv2.resize(keep[f][y:y + s, x:x + s], (224, 224), interpolation=cv2.INTER_LINEAR) for f in ix])
    only = {j for j, i in jobs if j in crops.dense}
    last = None; f = -1
    with av.open(io.BytesIO(mp4)) as c:
        c.streams.video[0].thread_type = 'AUTO'
        for f, fr in enumerate(c.decode(video=0)):
            if q == len(order): return
            if f >= low[order[q]]: keep[f] = last = fr.to_ndarray(format='rgb24')
            while q < len(order) and need[order[q]][-1] <= f:
                yield from cut(order[q]); q += 1
                if q < len(order): keep = {a: b for a, b in keep.items() if a >= low[order[q]]}
    if q < len(order):                                 # 短片與框最多差一兩格，用最後一格補
        assert n - f <= 4, f'短片 {f + 1} 格、框 {n} 個，對不上'
        for a in range(f + 1, n): keep[a] = last
        for j in order[q:]: yield from cut(j)
crops.dense = set()


def download(k, out):
    if not out.exists() or hashlib.sha256(out.read_bytes()).hexdigest() != SHA[k]:
        urllib.request.urlretrieve(URL % k, out)
        assert hashlib.sha256(out.read_bytes()).hexdigest() == SHA[k], '權重檔校驗碼不符'
    return out


def rename(k):
    """UAS（mmaction 版 Video Swin）的參數名稱 → torchvision 版。"""
    k = k.removeprefix('backbone.'); p = k.split('.')
    if p[0] == 'layers':
        l = int(p[1]); r = '.'.join(p[4:] if p[2] == 'blocks' else p[3:])
        k = f'features.{2 * l}.{p[3]}.' + r.replace('mlp.fc1', 'mlp.0').replace('mlp.fc2', 'mlp.3') if p[2] == 'blocks' else f'features.{2 * l + 1}.{r}'
    return k


def convert(state, model):
    """嚴格對應：每個參數都要用到，位置索引也要相同。"""
    import torch
    own = model.state_dict(); new = {}
    for k, v in state.items():
        if k.startswith('cls_head'): continue
        k = rename(k)
        if k.endswith('relative_position_index'):
            assert torch.equal(v.flatten().long(), own[k].flatten().long()), f'{k} 排列不同'; continue
        new[k] = v
    miss = {k for k in own if not k.startswith('head') and not k.endswith('relative_position_index')} ^ set(new)
    assert not miss, f'參數對不上：{sorted(miss)[:5]}'
    model.load_state_dict(new, strict=False); return model


def backbone(weights):
    import torch, torchvision
    m = torchvision.models.video.swin3d_b(weights=None)
    if weights: s = torch.load(weights, map_location='cpu', weights_only=False); convert(s.get('state_dict', s), m)      # 官方檔案，已核對校驗碼
    m.head = torch.nn.Identity(); return m.eval().requires_grad_(False)


def embed(m, x, device):
    import torch
    x = torch.from_numpy(x).to(device).permute(0, 4, 1, 2, 3).float()
    x = (x - torch.tensor([123.675, 116.28, 103.53], device=device)[:, None, None, None]) / torch.tensor([58.395, 57.12, 57.375], device=device)[:, None, None, None]
    with torch.inference_mode(), torch.autocast(device.split(':')[0], torch.float16, enabled=device != 'cpu'): return m(x).float().cpu().numpy()


def extract(rows, m, device, out, batch=8, workers=6, clips=None):
    import queue, threading
    clips = clips or Clips(); Q = queue.Queue(48); jobs = {}; boxes = {n: tracks(n)[0] for n in {r[0] for r in rows}}
    for j, r in enumerate(rows):
        if r is not None: jobs.setdefault(r[:2], []).append((j, r[2]))
    crops.dense = {j for j, r in enumerate(rows) if r[4] == 1}; F = {0: {}, 1: {}}; stop = threading.Event(); bad = []
    def work(key):
        if stop.is_set(): return
        try:
            for z in crops(clips.get(key), jobs[key], boxes[key[0]][key[1]][1]):
                while not stop.is_set():
                    try: Q.put(z, timeout=1); break
                    except queue.Full: pass
                if stop.is_set(): return
        except BaseException as e: bad.append(e); stop.set(); raise                     # 任何一段失敗就立刻停，不浪費額度
    def feed():
        try:
            with ThreadPoolExecutor(workers) as ex:
                for f in [ex.submit(work, k) for k in jobs]: f.result()
            Q.put(None)
        except BaseException as e: stop.set(); Q.put(bad[0] if bad else e)
    threading.Thread(target=feed, daemon=True).start(); t = time.time(); done = 0; B = []; total = sum(1 if r[4] else 2 for r in rows)
    def flush():
        for (j, v, _), e in zip(B, embed(m, np.stack([b[2] for b in B]), device)): F[v][j] = e
    while True:
        z = Q.get()
        if bad: raise bad[0]
        if isinstance(z, BaseException): raise z
        if z is not None: B.append(z)
        if len(B) == batch or (z is None and B):
            flush(); done += len(B); B = []
            if done // 400 != (done - batch) // 400: s = time.time() - t; print(f'{device} {done}/{total} 已用 {s / 60:.0f} 分，預計還要 {s / done * (total - done) / 60:.0f} 分', flush=True)
        if z is None: break
    assert len(F[0]) == len(rows) and len(F[0]) + len(F[1]) == total, '有片段沒有取到特徵'
    out.parent.mkdir(parents=True, exist_ok=True); e = np.zeros((2, len(rows), 1024), np.float16)
    for v in F:
        for j, x in F[v].items(): e[v, j] = x
    assert np.isfinite(e).all(), '特徵含無效值'
    np.save(out, e)


def speed(rows):
    """對照組：只看框的移動與形狀。鏡頭移動取其他「休息中」個體位移的中位數；這借用了人工標註，所以對照組占便宜。"""
    X = np.zeros((len(rows), 10)); by = {}
    for j, r in enumerate(rows): by.setdefault(r[0], []).append(j)
    for n, J in by.items():
        T, g, _, _ = tracks(n); ids = list(T); col = {k: i for i, k in enumerate(ids)}; F = int(g[:, 0].max()) + 1
        C = np.full((F, len(ids), 2), np.nan, np.float32); S = np.full((F, len(ids)), -1, np.int8); Z = np.full((F, len(ids)), np.nan, np.float32)
        for k, (f, b, s) in T.items(): C[f, col[k]] = (b[:, :2] + b[:, 2:]) / 2; S[f, col[k]] = s; Z[f, col[k]] = (b[:, 2:] - b[:, :2]).max(1)
        def move(a, b, i):
            d = C[b] - C[a]; ok = np.isfinite(d[:, 0]); ok[i] = False; rest = ok & (S[a] == 0) & (S[b] == 0)
            use = rest if rest.sum() >= 3 else ok; return d[i] - (np.median(d[use], 0) if use.any() else 0)
        for j in J:
            _, k, i, *_ = rows[j]; f, b, _ = T[k]; q = f[np.clip(np.linspace(i, i + LEN - 1, 5).round().astype(int), 0, len(f) - 1)]; w = b[np.clip(np.arange(i, i + LEN), 0, len(f) - 1)]; wh = w[:, 2:] - w[:, :2]; L = np.median(wh.max(1))
            path = sum(np.hypot(*move(q[u], q[u + 1], col[k])) for u in range(4)) / L; net = np.hypot(*move(q[0], q[-1], col[k])) / L; v = [np.log(net + .02), np.log(path + .02)]
            asp = np.log(np.median(wh[:, 0] / wh[:, 1])); size = np.log(L / np.nanmedian(Z[q[2]])); wob = np.log(np.std(wh[:, 0] / wh[:, 1]) + .01)
            X[j] = [*v, v[0] ** 2, v[1] ** 2, v[0] * v[1], asp, asp ** 2, size, wob, np.log(np.std(wh.max(1)) / L + .01)]
    return X


def fit(X, y, w, lam, device):
    """標準化後的加權邏輯迴歸，等同在凍結特徵上訓練一層分類器。"""
    import torch
    mu, sd = X.mean(0), X.std(0) + 1e-6; A = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device); Y = torch.tensor(y, device=device); w = torch.tensor(w / w.sum(), dtype=torch.float32, device=device)
    W = torch.zeros(A.shape[1], len(STATES), device=device, requires_grad=True); b = torch.zeros(len(STATES), device=device, requires_grad=True)
    o = torch.optim.LBFGS([W, b], max_iter=150, history_size=10, line_search_fn='strong_wolfe')
    def loss(): o.zero_grad(); l = (torch.nn.functional.cross_entropy(A @ W + b, Y, reduction='none') * w).sum() + lam * (W ** 2).sum(); l.backward(); return l
    o.step(loss); W, b = W.detach().cpu().numpy(), b.detach().cpu().numpy()
    def prob(Q): z = (Q - mu) / sd @ W + b; z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)
    return prob


def mca(y, p): return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def folds(X, y, g, w, device, lams=(1e-4, 1e-3, 1e-2, 1e-1)):
    """整組場景輪流排除；正則化強度只用其餘場景再切分來挑。回傳每個場景的模型與被排除時的預測。"""
    P = np.zeros((len(y), len(STATES))); M = {}
    def ww(i): return w[i] if w is not None else 1 / np.bincount(y[i], minlength=len(STATES))[y[i]]      # w 為空＝各類等重
    for h in np.unique(g):
        tr = np.flatnonzero(g != h); inner = np.array([x % 4 for x in np.unique(g[tr], return_inverse=True)[1]]); s = []
        for lam in lams:
            q = np.zeros(len(tr), int)
            for u in range(4): a, b = tr[inner != u], inner == u; q[b] = fit(X[a], y[a], ww(a), lam, device)(X[tr[b]]).argmax(1)
            s.append(mca(y[tr], q))
        M[h] = fit(X[tr], y[tr], ww(tr), lams[int(np.argmax(s))], device); P[g == h] = M[h](X[g == h])
    return P, M


def onsets(S):
    H = score.HZ; on = np.zeros(S.shape, bool)
    for t in range(H, len(S) - H): on[t] = (S[t:t + H] == 1).all(0) & ((S[t - H:t] >= 0) & (S[t - H:t] != 1)).all(0)
    return on


def evaluate(rows, total, E, out, device):
    kind = np.array([r[4] for r in rows]); m = kind == 0; R = [r for r in rows if r[4] == 0]; y = np.array([r[3] for r in R]); vid = np.array([r[0] for r in R]); g = np.array([SET[v] for v in vid]); res = {}
    V = speed(R); XS = {'UAS 只裁個體（主要）': E[0][m], 'UAS 含周圍': E[1][m], '只看移動速度': V, 'UAS＋速度': np.hstack([E[0][m], V])}; P = {}
    for k, X in XS.items():
        P[k], _ = folds(X.astype(np.float32), y, g, None, device); p = P[k].argmax(1); cm = np.array([[int(((y == a) & (p == b)).sum()) for b in range(4)] for a in range(4)])
        res[k] = dict(平均每類正確率=mca(y, p), 整體正確率=float((p == y).mean()), 每類找到率={s: float(cm[i, i] / cm[i].sum()) for i, s in enumerate(STATES)}, 混淆矩陣=cm.tolist(), 各場景={NAMES[h]: [mca(y[g == h], p[g == h]), int((g == h).sum())] for h in np.unique(g)})
    a, b = (P[k].argmax(1) for k in ('UAS 只裁個體（主要）', '只看移動速度')); rng = np.random.default_rng(0); G = [np.flatnonzero(g == h) for h in np.unique(g)]; d = []
    for _ in range(2000):
        i = np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))])
        if len(np.unique(y[i])) == 4: d.append(mca(y[i], a[i]) - mca(y[i], b[i]))
    main = res['UAS 只裁個體（主要）']; diff = main['平均每類正確率'] - res['只看移動速度']['平均每類正確率']; lo, hi = np.percentile(d, [2.5, 97.5])
    res['比速度好多少'] = [diff, float(lo), float(hi)]
    ok = {'平均每類正確率 ≥ 70%': main['平均每類正確率'] >= .7, '每一類找到率 ≥ 50%': min(main['每類找到率'].values()) >= .5, '比速度高 10 個百分點以上且區間大於 0': bool(diff >= .1 and lo > 0)}
    # 起步：權重還原成各影片原本的行為比例
    w = np.array([total[v, c] for v, c in zip(vid, y)], float) / np.array([((vid == v) & (y == c)).sum() for v, c in zip(vid, y)]); _, M = folds(E[0][m].astype(np.float32), y, g, w, device); hit = np.zeros(3, int); fast = np.zeros(3, int); res['起步'] = {}
    for n in DENSE:
        J = [j for j, r in enumerate(rows) if r[0] == n and r[4] == 1]
        if not J: continue
        q = M[SET[n]](E[0][J].astype(np.float32)); ids = sorted({rows[j][1] for j in J}); T = max(rows[j][5] for j in J) + 1; pr = np.full((T, len(ids), 4), np.nan); S = np.full((T, len(ids)), -1)
        for j, z in zip(J, q): pr[rows[j][5], ids.index(rows[j][1])] = z; S[rows[j][5], ids.index(rows[j][1])] = rows[j][3]
        pad = np.pad(pr, ((1, 1), (0, 0), (0, 0)), constant_values=np.nan); s = np.stack([pad[:-2], pad[1:-1], pad[2:]]); c = np.isfinite(s).sum(0); s = np.nansum(s, 0) / np.maximum(c, 1); Q = np.where(S >= 0, s.argmax(-1), -1)
        A, B = np.argwhere(onsets(S)), np.argwhere(onsets(Q)); r = [len(A), len(B), len(score.match(A.tolist(), B.tolist(), 1.))]; hit += r
        gt, act, fps = score.truth(data.OUT / f'{n}.zip'); x = score.onsets_score(gt, act, fps, gt, {k: k for k in np.unique(gt[:, 1])}, 0, int(gt[:, 0].max())); x = [x[0], x[1], len(x[2])]; fast += x
        v = S >= 0; res['起步'][n] = dict(UAS=r, 速度規則=x, 逐時移動_找到_正確=[float(((Q == 1) & (S == 1)).sum() / max(1, (S == 1).sum())), float(((Q == 1) & (S == 1)).sum() / max(1, (Q == 1).sum()))])
    if hit[0]:
        res['起步']['合計'] = dict(UAS_找到_正確=[hit[2] / hit[0], hit[2] / max(1, hit[1])], 速度規則_找到_正確=[fast[2] / fast[0], fast[2] / max(1, fast[1])]); res['起步合格（找到與正確都 ≥ 70%）'] = bool(hit[2] >= .7 * hit[0] and hit[2] >= .7 * max(1, hit[1]))
    res['主要標準'] = {k: bool(v) for k, v in ok.items()}; res['結論'] = '合格' if all(ok.values()) else '不合格'
    out.mkdir(parents=True, exist_ok=True); (out / 'uas.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf8'); np.savez_compressed(out / 'pred.npz', y=y, g=g, vid=vid, **{f'p{i}': p.astype(np.float16) for i, p in enumerate(P.values())}); print(json.dumps(res, ensure_ascii=False, indent=1), flush=True); return res


def main(step, tmp, out, *a):
    tmp, out = Path(tmp), Path(out); pt = tmp / 'uas600.pth'
    if step == 'check':
        import torch, torchvision
        assert torch.cuda.is_available(), '沒有 GPU：請在右側把 Accelerator 設為 GPU T4 x2'
        data.fetch(); rows, _ = plan(); (tmp / 'rows.json').write_text(json.dumps([[int(x) if isinstance(x, np.integer) else x for x in r] for r in rows])); print('片段', len(rows))
        x = convert(torch.load(download('400', tmp / 'uas400.pth'), map_location='cpu', weights_only=False)['state_dict'], torchvision.models.video.swin3d_b()).state_dict()      # 對應是否正確：和 torchvision 官方移植版逐一比較
        y = torchvision.models.get_model_weights('swin3d_b')['KINETICS400_IMAGENET22K_V1'].get_state_dict(progress=False); e = max((x[k].float() - y[k].float()).abs().max().item() for k in y if not k.startswith('head')); print('與 torchvision 移植版的最大差異', e); assert e < 1e-4
        m = backbone(download('600', pt)).cuda(); few = [r for r in rows if r[0] == '1-0095'][:8]; extract(few, m, 'cuda:0', tmp / 'few.npy', workers=2)
        z = np.zeros((8, LEN, 224, 224, 3), np.uint8); embed(m, z, 'cuda:0'); t = time.time(); [embed(m, z, 'cuda:0') for _ in range(4)]; n = torch.cuda.device_count(); s = (time.time() - t) / 32; N = sum(1 if r[4] else 2 for r in rows); print(f'檢查通過。{n} 張 GPU，取特徵約 {N * s / n / 60:.0f} 分鐘（下載與解碼較慢時會更久）')
    if step == 'features':
        import torch
        n = torch.cuda.device_count(); q = [subprocess.Popen([sys.executable, '-u', __file__, 'part', str(tmp), str(out), str(i), str(n)]) for i in range(n)]
        while any(p.poll() is None for p in q):
            if any(p.poll() for p in q): [p.kill() for p in q]; break
            time.sleep(2)
        assert not any(p.wait() for p in q), '取特徵失敗，錯誤在上方'
    if step == 'part':
        i, n = map(int, a); rows = [tuple(r) for r in json.loads((tmp / 'rows.json').read_text())]; load = {}
        for r in rows: load[r[:2]] = load.get(r[:2], 0) + (1 if r[4] else 2)
        side = [0] * n; own = {}
        for k in sorted(load, key=lambda k: (-load[k], k)): own[k] = int(np.argmin(side)); side[own[k]] += load[k]
        j = [x for x, r in enumerate(rows) if own[r[:2]] == i]; f = tmp / f'feat{i}.npy'; extract([rows[x] for x in j], backbone(pt).to(f'cuda:{i}'), f'cuda:{i}', f); np.save(tmp / f'row{i}.npy', j)
    if step == 'score':
        import torch
        rows = [tuple(r) for r in json.loads((tmp / 'rows.json').read_text())]; E = np.zeros((2, len(rows), 1024), np.float16); seen = np.zeros(len(rows), int)
        for f in sorted(tmp.glob('row*.npy')): j = np.load(f); E[:, j] = np.load(tmp / f.name.replace('row', 'feat')); seen[j] += 1
        assert (seen == 1).all(), '特徵不完整'
        res = out / 'result'; res.mkdir(parents=True, exist_ok=True); np.save(res / 'features.npy', E); (res / 'rows.json').write_text((tmp / 'rows.json').read_text()); evaluate(rows, plan()[1], E, res, 'cuda:0' if torch.cuda.is_available() else 'cpu')


if __name__ == '__main__': main(*sys.argv[1:])
