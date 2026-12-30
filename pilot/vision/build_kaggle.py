"""把程式包成可直接上傳 Kaggle 的筆記本。python vision/build_kaggle.py"""
import json
from pathlib import Path
H = Path(__file__).parent; R = H.parent


def build(out, intro, files, script, steps, pack, env='', pip='ultralytics==8.4.265 boxmot==26.0.0'):
    cells = []
    def add(kind, text): cells.append(dict(cell_type=kind, metadata={}, source=text.splitlines(True), **({} if kind == 'markdown' else dict(outputs=[], execution_count=None)), id=f'c{len(cells)}'))
    add('markdown', intro)
    add('code', f"!pip install -q {pip}\n!nvidia-smi -L\nimport os; os.makedirs('/kaggle/tmp/code', exist_ok=True)")
    for f in files: add('code', f'%%writefile /kaggle/tmp/code/{f.name}\n' + f.read_text(encoding='utf8'))
    add('code', """# 每一步都用全新程序執行；失敗就停在該步，不會繼續花額度
import subprocess, sys
def step(name, must=True):
    q = subprocess.Popen([sys.executable, '-u', '/kaggle/tmp/code/SCRIPT', name, '/kaggle/tmp', '/kaggle/working'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf8', errors='replace', env={**os.environ, ENV'PYTHONIOENCODING': 'utf8', 'PYTHONWARNINGS': 'ignore', 'MPLBACKEND': 'agg'})
    for line in q.stdout:
        if 'ECC' not in line and 'identity warp' not in line: print(line, end='')
    if not q.wait(): return True
    if must: raise RuntimeError(f'步驟 {name} 失敗，錯誤在上方')
    print(f'步驟 {name} 失敗，錯誤在上方；保留先前結果')
step('check')""".replace('SCRIPT', script).replace('ENV', env))
    for k in steps: add('code', k)
    add('code', "from IPython.display import Image, display\nfrom pathlib import Path\nfor f in sorted(Path('/kaggle/working/result').glob('*/*.jpg')): print(f.parent.name, f.name, '綠＝人工 紅＝自動'); display(Image(str(f), width=1000))\n!cd /kaggle/working && " + pack)
    (H / out).write_text(json.dumps(dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5), ensure_ascii=False, indent=1), encoding='utf8')


HOW = '右側設定：**Accelerator = GPU T4 x2**、**Internet = On**，然後 **Run All**。'
build('baboon_kaggle.ipynb', f'# 狒狒影像流程試跑\nYOLOv9 偵測 → StrongSORT 追蹤 → 起步時間，與 BaboonLand 人工標註對答案。\n\n{HOW}會在 Kaggle 上下載 9 段影片（約 9.8 GB，來源 Hugging Face `imageomics/BaboonLand`，CC0）。',
      (R / 'data.py', H / 'score.py', H / 'pipeline.py'), 'pipeline.py',
      ("step('fetch')", "step('train')", "step('test')", "if step('adapt', must=False): step('test2', must=False)     # 第二階段失敗不影響第一階段的結果"),
      'zip -qr result.zip result yolo/*/results.csv yolo/general/weights/best.pt yolo/adapted/weights/last.pt; ls -lh result.zip')
PIG = (R / 'data.py', R / 'contagion.py', R / 'pig.py', H / 'score.py', H / 'pipeline.py', H / 'pig_pipeline.py', H / 'pen_track.py')
build('pig_kaggle.ipynb', f'# 豬舍影像流程試跑\nYOLOv9 偵測 → StrongSORT 追蹤 → 起步時間，與 Edinburgh Pig 人工標註對答案。用 11/5–11/15 訓練，測試 11/28–12/10。\n\n{HOW}會在 Kaggle 上下載 12 段影片（約 3.1 GB，來源愛丁堡大學 https://homepages.inf.ed.ac.uk/rbf/PIGDATA/ ）。',
      PIG, 'pig_pipeline.py',
      ("step('fetch')", "step('train')", "step('test')", "step('control', must=False)     # 人工框對照，分辨問題在偵測還是追蹤"),
      'zip -qr result_pig.zip result yolo/*/results.csv yolo/pig/weights/best.pt; ls -lh result_pig.zip')
build('pig2_kaggle.ipynb', f'# 豬舍影像流程：對調驗證\n用 11/28–12/10 訓練，測試 11/5–11/15。偵測後分別用 StrongSORT 與封閉欄追蹤（固定 8 隻）對答案；主要看後者。\n\n{HOW}會在 Kaggle 上下載 12 段影片（約 3.1 GB，來源愛丁堡大學 https://homepages.inf.ed.ac.uk/rbf/PIGDATA/ ）。',
      PIG, 'pig_pipeline.py', ("step('fetch')", "step('train')", "step('test')", "step('pen')     # 主要結果"),
      'zip -qr result_pig2.zip result yolo/*/results.csv yolo/pig/weights/best.pt; ls -lh result_pig2.zip', env="'FOLD': '2', ")
build('uas_kaggle.ipynb', f'# UAS 動作辨識單獨測試\n用 BaboonLand 人工框裁出的個體短片，測試凍結的 UAS（Video Swin-B）加一層分類器能不能認出休息、移動、進食、社交。\n\n{HOW}會在 Kaggle 上讀取約 16.8 GB 個體短片（來源 Hugging Face `imageomics/BaboonLand`，CC0）與 UAS 官方權重（Apache-2.0）。',
      (R / 'data.py', R / 'herd.py', H / 'score.py', H / 'uas.py'), 'uas.py', ("step('features')", "step('score')"),
      'zip -qr result_uas.zip result; ls -lh result_uas.zip', pip='av')
