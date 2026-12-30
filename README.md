# 群體生命引擎

先重播真實狒狒影片的軌跡，再由從資料得到的規則接手，讓牠們繼續活下去；同時畫出傳染圖，並把行為即時譜成音樂。

- 互動網頁：`pilot/herd.html`（直接用瀏覽器開啟；由 `pilot/web/` 經 `python pilot/web/build.py` 產生）
  - 規則 `herd.js`、重播與接手 `replay.js`、聲音 `sound.js`、真實軌跡 `clips.js`（由 `export.py` 從 BaboonLand 人工標註產生，不是自動辨識）
  - 檢查：`node pilot/web/replay_check.js`、`python pilot/web_check.py 6`
- 狒狒影片試驗：`pilot/DESIGN.md`、`pilot/RESULTS.md`
- 圈養豬隻驗證：`pilot/PIGS.md`
- 野外狒狒 GPS 驗證：`pilot/WILD.md`
- 跟隨與同時受驚的區分：`pilot/CAUSE.md`
- 狒狒影像流程試跑（Kaggle 筆記本；兩次都未合格）：`pilot/VISION.md`
- 豬舍影像流程試跑（Kaggle 筆記本；位置可用，長時間身分與起步不合格）：`pilot/PIGVISION.md`
- UAS 動作辨識單獨測試（已執行，不合格：換場景後四類平均 51%，只比看速度高 7 個百分點）：`pilot/UAS.md`

需要 Python 3.13、numpy、scipy、pandas。資料不放在版本庫；`pilot/` 內執行 `python data.py fetch`（狒狒影片標註）、`python pig.py fetch`（豬隻標註）。GPS 檔用 `fetch_range.py` 下載為 `data/gps/baboons.zip`，再執行 `python gps.py`；網址見 `WILD.md`。

資料來源：BaboonLand（CC0）；Edinburgh Pig Behavior Video Dataset（Bergamini et al. 2021）；Movebank doi:10.5441/001/1.kn0816jn（CC0，Crofoot, Kays, Wikelski 2015）。
