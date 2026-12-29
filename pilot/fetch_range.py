"""分塊下載並以 MD5 核對；中斷的塊整塊重抓。用法：python fetch_range.py 網址 輸出檔 大小 md5 [起點 終點]"""
import hashlib, http.client, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
url, out, size, md5 = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
a, b = (int(x) for x in sys.argv[5:7]) if len(sys.argv) > 5 else (0, size)
STEP = 1 << 19

def get(s):
    e = min(s + STEP, b)
    for _ in range(12):
        try:
            q = urllib.request.Request(url, headers={'Range': f'bytes={s}-{e - 1}', 'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(q, timeout=40) as r:
                d = r.read()
                if r.status == 206 and len(d) == e - s: return s, d
        except urllib.error.HTTPError as x:                    # 被限流時依伺服器要求等待
            if x.code != 429: raise
            time.sleep(int(x.headers.get('Retry-After', 5)) + 1)
        except (OSError, http.client.HTTPException): pass
    raise SystemExit(f'{s} 下載失敗')

with ThreadPoolExecutor(1) as ex, open(out, 'r+b' if a else 'wb') as f:
    for s, d in ex.map(get, range(a, b, STEP)): f.seek(s); f.write(d)
h = hashlib.md5(open(out, 'rb').read()).hexdigest(); print('MD5', '相符' if h == md5 else '不符 ' + h)
