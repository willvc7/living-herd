"""把 data.py、score.py、pipeline.py 包成一本可直接上傳 Kaggle 的筆記本。python vision/build_kaggle.py"""
import json
from pathlib import Path
H = Path(__file__).parent; cells = []
def add(kind, text): cells.append(dict(cell_type=kind, metadata={}, source=text.splitlines(True), **({} if kind == 'markdown' else dict(outputs=[], execution_count=None)), id=f'c{len(cells)}'))
add('markdown', '# 狒狒影像流程試跑\nYOLOv9 偵測 → StrongSORT 追蹤 → 起步時間，與 BaboonLand 人工標註對答案。\n\n右側設定：**Accelerator = GPU T4 x2**、**Internet = On**，然後 **Run All**。會在 Kaggle 上下載 9 段影片（約 9.8 GB，來源 Hugging Face `imageomics/BaboonLand`，CC0）。')
add('code', "!pip install -q ultralytics==8.4.265 boxmot==26.0.0\n!nvidia-smi -L\nimport os; os.makedirs('/kaggle/tmp/code', exist_ok=True)")
for f in (H.parent / 'data.py', H / 'score.py', H / 'pipeline.py'): add('code', f'%%writefile /kaggle/tmp/code/{f.name}\n' + f.read_text(encoding='utf8'))
add('code', """# 每一步都用全新程序執行；失敗就停在該步，不會繼續花額度
import subprocess, sys
def step(name, must=True):
    q = subprocess.Popen([sys.executable, '-u', '/kaggle/tmp/code/pipeline.py', name, '/kaggle/tmp', '/kaggle/working'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf8', 'PYTHONWARNINGS': 'ignore', 'MPLBACKEND': 'agg'})
    for line in q.stdout:
        if 'ECC' not in line and 'identity warp' not in line: print(line, end='')
    if not q.wait(): return True
    if must: raise RuntimeError(f'步驟 {name} 失敗，錯誤在上方')
    print(f'步驟 {name} 失敗，錯誤在上方；保留先前結果')
step('check')""")
for k in ("step('fetch')", "step('train')", "step('test')", "if step('adapt', must=False): step('test2', must=False)     # 第二階段失敗不影響第一階段的結果"): add('code', k)
add('code', "from IPython.display import Image, display\nfrom pathlib import Path\nfor f in sorted(Path('/kaggle/working/result').glob('*/*.jpg')): print(f.parent.name, f.name, '綠＝人工 紅＝自動'); display(Image(str(f), width=1000))\n!cd /kaggle/working && zip -qr result.zip result yolo/*/results.csv yolo/general/weights/best.pt yolo/adapted/weights/last.pt; ls -lh result.zip")
(H / 'baboon_kaggle.ipynb').write_text(json.dumps(dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5), ensure_ascii=False, indent=1), encoding='utf8')
