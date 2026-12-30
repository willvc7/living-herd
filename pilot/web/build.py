"""把各個 js 併入 index.html，產生可單獨開啟的 ../herd.html。"""
import re
from pathlib import Path
d = Path(__file__).parent
h, n = re.subn(r'<script src="(\w+\.js)"></script>', lambda m: '<script>\n' + (d / m[1]).read_text(encoding='utf8') + '</script>', (d / 'index.html').read_text(encoding='utf8'))
assert n == 4, n
(d.parent / 'herd.html').write_text(h, encoding='utf8')
