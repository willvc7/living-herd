"""行為傳染試驗：分析核心。

一段影片 = S[T, N] 行為代碼（-1 為看不到）+ P[T, N, 2] 位置（單位：體長）。
問題：個體開始做行為 b 時，牠附近「剛剛」有同伴開始做 b 的比例，
是否高於同一時刻、同樣還沒做 b、鄰居數相近的其他個體？
再減去「較早之前」時間窗的同一數值，扣掉活躍個體聚在一起的影響。
"""
from dataclasses import dataclass
import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Config:
    hz: int = 5                  # 分析取樣率
    radius: float = 3.0          # 「附近」的定義（體長）
    recent: tuple = (0.5, 5.0)   # 剛剛：事件前幾秒
    reference: tuple = (12.0, 16.5)  # 對照：同樣長度、但較早
    dwell: float = 1.0           # 行為前後至少穩定幾秒才算一次開始


def find_onsets(S, b, cfg):
    """布林陣列 [T, N]：該時刻是否為 b 的有效開始。"""
    d = int(cfg.dwell * cfg.hz)
    on = np.zeros(S.shape, bool)
    is_b, clear = S == b, (S >= 0) & (S != b)
    for t in range(d, len(S) - d):
        on[t] = is_b[t:t + d].all(0) & clear[t - d:t].all(0)
    return on


def pairwise_near(P, radius):
    P = P.astype(np.float32)
    x, y = P[..., 0], P[..., 1]
    d2 = (x[:, :, None] - x[:, None, :]) ** 2 + (y[:, :, None] - y[:, None, :]) ** 2
    out = d2 < radius ** 2
    i = np.arange(P.shape[1]); out[:, i, i] = False
    return out


def analyse_video(S, P, b, cfg=Config()):
    """回傳每個可用事件一列：[個案_剛剛, 對照_剛剛, 個案_較早, 對照_較早]。"""
    on = find_onsets(S, b, cfg)
    windows = [tuple(int(round(x * cfg.hz)) for x in w) for w in (cfg.recent, cfg.reference)]
    look = windows[1][1]
    d = int(cfg.dwell * cfg.hz)
    seen, clear = S >= 0, (S >= 0) & (S != b)
    # near[t, k, j]：t 時刻 j 在 k 附近；started 再加上 j 正好在 t 開始做 b
    # 距離取「同伴開始當下」，否則走遠的同伴會被漏算，造成假的時間差
    near = pairwise_near(P, cfg.radius) & seen[:, :, None] & seen[:, None, :]
    started = near & on[:, None, :]
    rows = []
    for t in np.flatnonzero(on.any(1)):
        if t < look:
            continue
        full = seen[t - look:t + 1].all(0)
        risk = full & clear[t - d:t].all(0)
        cases = np.flatnonzero(on[t] & risk)
        if not len(cases):
            continue
        exp, cnt = [], []
        for lo, hi in windows:
            # 同伴須整段回看期都看得到，否則較早的開始會漏記
            e = (started[t - hi:t - lo + 1].any(0) & full).any(1)
            n = (near[t - hi] & full).sum(1)
            exp.append(e)
            cnt.append(np.minimum(n, 3))   # 0, 1, 2, 3+
        # 個案與對照必須在兩個時間窗的鄰居數都相同；只配對一邊會產生系統性偏差
        for i in cases:
            ctrl = risk & ~on[t] & (cnt[0] == cnt[0][i]) & (cnt[1] == cnt[1][i])
            if cnt[0][i] and cnt[1][i] and ctrl.any():
                rows.append([float(exp[0][i]), exp[0][ctrl].mean(),
                             float(exp[1][i]), exp[1][ctrl].mean()])
    return np.array(rows).reshape(-1, 4)


def summarise(per_video):
    """以影片為獨立單位檢定。per_video：analyse_video 結果的串列。"""
    used = [r for r in per_video if len(r)]
    if len(used) < 3:
        return dict(events=sum(map(len, used)), videos=len(used), p=np.nan)
    allr = np.concatenate(used)
    D = np.array([((r[:, 0] - r[:, 1]) - (r[:, 2] - r[:, 3])).sum() for r in used])
    R = np.array([(r[:, 0] - r[:, 1]).sum() for r in used])
    m = allr.mean(0)
    one = lambda x: stats.ttest_1samp(x, 0, alternative='greater').pvalue if x.std() > 0 else np.nan
    return dict(events=len(allr), videos=len(used), case_recent=m[0], ctrl_recent=m[1],
                case_ref=m[2], ctrl_ref=m[3], excess=(m[0] - m[1]) - (m[2] - m[3]),
                p=one(D), p_naive=one(R))
