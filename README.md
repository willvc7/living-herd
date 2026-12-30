# 群體生命引擎

從真實動物的行為資料找出群體規則，用來驅動可互動的數位狒狒群，之後再加上關係圖與聲音。

- 互動網頁：`pilot/herd.html`（直接用瀏覽器開啟；由 `pilot/web/` 經 `python pilot/web/build.py` 產生）
- 狒狒影片試驗：`pilot/DESIGN.md`、`pilot/RESULTS.md`
- 圈養豬隻驗證：`pilot/PIGS.md`
- 野外狒狒 GPS 驗證：`pilot/WILD.md`
- 跟隨與同時受驚的區分：`pilot/CAUSE.md`
- 狒狒影像流程試跑（Kaggle 筆記本；兩次都未合格）：`pilot/VISION.md`
- 豬舍影像流程試跑（Kaggle 筆記本；位置可用，長時間身分與起步不合格）：`pilot/PIGVISION.md`

需要 Python 3.13、numpy、scipy、pandas。資料不放在版本庫；`pilot/` 內執行 `python data.py fetch`（狒狒影片標註）、`python pig.py fetch`（豬隻標註）。GPS 檔用 `fetch_range.py` 下載為 `data/gps/baboons.zip`，再執行 `python gps.py`；網址見 `WILD.md`。

資料來源：BaboonLand（CC0）；Edinburgh Pig Behavior Video Dataset（Bergamini et al. 2021）；Movebank doi:10.5441/001/1.kn0816jn（CC0，Crofoot, Kays, Wikelski 2015）。
