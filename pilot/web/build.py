"""把 herd.js 併入 index.html，產生可單獨開啟的 ../herd.html。"""
from pathlib import Path
d = Path(__file__).parent
h = (d / 'index.html').read_text(encoding='utf8')
js = (d / 'herd.js').read_text(encoding='utf8')
assert h.count('<script src="herd.js"></script>') == 1
(d.parent / 'herd.html').write_text(h.replace('<script src="herd.js"></script>', f'<script>\n{js}</script>'), encoding='utf8')
