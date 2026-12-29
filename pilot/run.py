"""正式試驗：對 data/ 內所有影片執行事先固定的分析。"""
from dataclasses import replace
import numpy as np
from contagion import Config, analyse_video, summarise
from data import OUT, load

PRIMARY = 'Walking/Running'
MAIN = Config()
CHECKS = {'主要窗': MAIN, '延後窗': replace(MAIN, recent=(3.5, 8.0)),
          '半徑 2 體長': replace(MAIN, radius=2.), '半徑 5 體長': replace(MAIN, radius=5.)}

if __name__ == '__main__':
    clips = [load(p) for p in sorted(OUT.glob('*.zip'))]
    print(f'影片 {len(clips)} 段，個體 {sum(c[0].shape[1] for c in clips)}')
    for label, cfg in CHECKS.items():
        rows = [analyse_video(S, P, names.index(PRIMARY), cfg) if PRIMARY in names else np.empty((0, 4))
                for S, P, names in clips]
        print(label, {k: round(float(v), 4) for k, v in summarise(rows).items()})
