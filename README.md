# 群體生命引擎 Living Herd

![真實狒狒軌跡與傳染圖](docs/preview.png)

先重播一群野外狒狒的真實軌跡，再由從資料估計的規則接手，讓牠們繼續活下去。畫面旁的傳染圖顯示誰起步後、附近誰接著動；每一次起步都會即時變成一個音。

**直接看：** 下載後用瀏覽器開啟 `index.html`，不用安裝，也不需要網路。

> **English summary.** An interactive piece that starts from real tracks of wild baboons (human annotations of drone video), then hands the troop over to a stochastic model estimated from data, so it keeps living. A contagion graph shows who moved shortly after whom, and behaviour is turned into live music. The repository also keeps the full experiment log, including negative results: neither the baboon nor the pig YOLOv9 → StrongSORT pipeline passed its criteria, and frozen UAS features reached 51% mean class accuracy on unseen scenes (86% under a leaky random split). Code: MIT. Data shown in the piece: CC0.

## 可以做什麼
- 看三段真實影片的軌跡，播完或隨時按下「現在就接手」，由規則延續每隻的位置與行為。
- 調整跟隨強度與數量，或點地面嚇牠們，觀察起步怎麼擴散。
- 開啟聲音：每隻有自己的音高，帶動同伴時會連響兩個音。

## 哪些是真的，哪些是設定
| 內容 | 來源 |
|---|---|
| 重播的位置與行為 | BaboonLand 人工標註，**不是**程式自動辨識 |
| 休息、移動、進食、社交的轉換 | 由 17 段影片估計 |
| 跟隨規則（10 秒內遞減） | 由野外 GPS 選出；只有一個猴群，且是看過資料後選的，仍需新資料確認 |
| 方向、間距、受驚反應、外形 | 為了畫面而設定 |

重播時的虛線只表示「附近同伴先起步」，可能是巧合；接手後的實線才是規則中確實發生的帶動。

## 實驗紀錄
標準都在執行前寫定，未通過的也照實保留。

| 問題 | 結果 | 紀錄 |
|---|---|---|
| 狒狒影片中有沒有跟隨？ | 通過門檻，但證據偏弱 | [設計](pilot/DESIGN.md)、[結果](pilot/RESULTS.md) |
| 圈養豬隻也有嗎？ | 沒有重現，無法判定 | [PIGS](pilot/PIGS.md) |
| 野外 GPS 支持嗎？ | 5 秒內傾向一起起步；更久的影響未達標準 | [WILD](pilot/WILD.md) |
| 是跟隨，還是同時受驚？ | 兩種成分都有；單純同時受驚無法解釋，但不能證明因果 | [CAUSE](pilot/CAUSE.md) |
| 狒狒影片能自動追蹤嗎？ | 不合格；改用人工框時追蹤合格 | [VISION](pilot/VISION.md) |
| 豬舍影片能自動追蹤嗎？ | 位置可用；長時間身分與起步不合格 | [PIGVISION](pilot/PIGVISION.md) |
| UAS 能認出狒狒動作嗎？ | 不合格：新場景 51%，隨機切分卻會得到 86% | [UAS](pilot/UAS.md) |

## 程式
- `pilot/web/`：網頁原始碼。規則 `herd.js`、重播與接手 `replay.js`、聲音 `sound.js`、軌跡 `clips.js`。修改後執行 `python pilot/web/build.py` 重新產生 `index.html`。
- `pilot/*.py`：跟隨分析與規則估計。`pilot/vision/`：影像流程與 Kaggle 筆記本。
- 檢查：`node pilot/web/replay_check.js`；`python pilot/web_check.py 6`（需 GPS 資料）。

需要 Python 3.13、numpy、scipy、pandas。資料不放在版本庫；在 `pilot/` 內執行 `python data.py fetch`（狒狒標註）、`python pig.py fetch`（豬隻標註）。GPS 檔用 `fetch_range.py` 下載為 `data/gps/baboons.zip`，再執行 `python gps.py`，網址見 [WILD](pilot/WILD.md)。

## 授權與引用
本專案程式採 [MIT](LICENSE)。以下不在 MIT 範圍內：

- **BaboonLand**（CC0，作品中的軌跡）：Duporge et al., *BaboonLand Dataset: Tracking Primates in the Wild and Automating Behaviour Recognition from Drone Videos*. [doi:10.57967/hf/7470](https://doi.org/10.57967/hf/7470)
- **野外狒狒 GPS**（CC0）：Crofoot, Kays & Wikelski (2015). Movebank Data Repository. [doi:10.5441/001/1.kn0816jn](https://doi.org/10.5441/001/1.kn0816jn)；論文 Strandburg-Peshkin et al. (2015), *Science* 348, 1358–1361. [doi:10.1126/science.aaa5099](https://doi.org/10.1126/science.aaa5099)
- **Edinburgh Pig Behavior Video Dataset**（CC BY-NC，僅用於實驗，本庫不含其資料）：Bergamini et al. (2021), VISAPP. [doi:10.5220/0010288405240533](https://doi.org/10.5220/0010288405240533)
- **UAS**（Apache-2.0，執行時才下載權重）：Chang et al., *A Universal Action Space for General Behavior Analysis*. [arXiv:2602.09518](https://arxiv.org/abs/2602.09518)
- **Ultralytics、BoxMOT**（AGPL-3.0，只有影像實驗會安裝）：若要把 `pilot/vision/` 的偵測追蹤流程做成產品或服務，須遵守 AGPL 或另行取得授權。網頁作品沒有使用它們。
