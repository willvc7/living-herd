"""把真實狒狒影片標註轉成網頁用的軌跡 web/clips.js。python web/export.py"""
import base64, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from contagion import Config, find_onsets
from data import OUT
from herd import load_grouped

HZ, KEEP = 5, 2                                  # 標註每秒 5 格；網頁每 2 格存 1 格，其餘內插
REL = np.array([1, 0, 2.06, .49])                # 各狀態起步率，與 herd.js 相同
CLIPS = (('2-0082', '休息中的猴群', 60), ('1-0043', '河床上的猴群', 40), ('2-0128', '起步最多的一段', 60))


def export(name, title, sec):
    S, P, _, cam = load_grouped(OUT / f'{name}.zip'); P = P.copy(); P[1:] -= np.nancumsum(cam, axis=0)[:, None]; P[~np.isfinite(P[..., 0])] = np.nan
    on = find_onsets(S, 1, Config()); W = min(sec * HZ, len(S)); a = int(np.argmax([on[t:t + W].sum() for t in range(0, len(S) - W + 1, HZ)])) * HZ     # 起步最多的一段
    full_on, S, P, on = on, S[a:a + W], P[a:a + W], on[a:a + W]; seen = np.isfinite(P[..., 0]); who = np.flatnonzero(seen.sum(0) >= HZ); S, P, on, seen = S[:, who], P[:, who], on[:, who], seen[:, who]
    Q = np.nanmean(np.stack([np.roll(P, k, 0) for k in (-2, -1, 0, 1, 2)]), 0); Q[:2], Q[-2:] = P[:2], P[-2:]; Q[~seen] = np.nan      # 只去除標註抖動
    lo, hi = np.nanmin(Q, (0, 1)) - .8, np.nanmax(Q, (0, 1)) + .8; starts = []
    on[0] = False; on[(len(on) - 1) // KEEP * KEEP + 1:] = False                  # 只留重播範圍內的起步
    for t, j in np.argwhere(on):
        lead = -1
        for u, k in np.argwhere(on[max(t - 25, 0):t - 2])[::-1]:                    # 0.5–5 秒前最近起步、當時在 3 體長內的同伴
            u += max(t - 25, 0)
            if k != j and np.linalg.norm(P[u, k] - P[u, j]) < 3: lead = int(k); break
        starts.append([int(t), int(j), lead])
    x, y = S[:-1], S[1:]; ok = (x >= 0) & (y >= 0); up = ((x != 1) & (y == 1) & ok).sum() / (sum(((x == g) & ok).sum() * REL[g] for g in (0, 2, 3)) / HZ); down = ((x == 1) & (y != 1) & ok).sum() / (((x == 1) & ok).sum() / HZ)
    q = np.where(np.isfinite(Q), np.round((Q - lo) * 100), -1).astype('<i2')[::KEEP]
    # 看得到但行為未標（追蹤失敗）時沿用休息的外觀；S=-1 且無框者由座標 -1 表示不畫
    s = ''.join(str(max(v, 0)) for v in S[::KEEP].ravel())
    print(name, f'{a / HZ:.0f}–{(a + W) / HZ:.0f} 秒', '隻', len(who), '同時', int(np.median(seen.sum(1))), '範圍', (hi - lo).round(1), '起步', len(starts), '附近有同伴剛起步', sum(z[2] >= 0 for z in starts), 'up/down', round(up, 4), round(down, 4))
    return dict(id=name, title=title, from_=a / HZ, n=len(who), frames=len(q), w=round(float(hi[0] - lo[0]), 2), h=round(float(hi[1] - lo[1]), 2), up=round(float(up), 4), down=round(float(down), 4), starts=starts, xy=base64.b64encode(q.tobytes()).decode(), s=s)


if __name__ == '__main__':
    d = [export(*c) for c in CLIPS]; f = Path(__file__).with_name('clips.js')
    f.write_text('// 由 export.py 產生：BaboonLand（CC0）標註的真實軌跡。座標單位 0.01 體長，每 0.4 秒一格，-1 為看不到。\nconst CLIPS = ' + json.dumps(d, ensure_ascii=False, separators=(',', ':')) + ';\n', encoding='utf8'); print(round(f.stat().st_size / 1e3), 'KB')
