"""把各個 js 併入 index.html，產生可單獨開啟的專案首頁 index.html（GitHub Pages 直接使用）。"""
import re
from pathlib import Path
d = Path(__file__).parent
h, n = re.subn(r'<script src="(\w+\.js)"></script>', lambda m: '<script>\n' + (d / m[1]).read_text(encoding='utf8') + '</script>', (d / 'index.html').read_text(encoding='utf8'))
assert n == 4, n
(d.parent.parent / 'index.html').write_text(h, encoding='utf8')
