# 台北捷運全網短期站點人流預測與擁擠預警

第 10 組資料科學導論期末專題（陳聖勳、簡筠方、翁祺鈞）。

本專案預測台北捷運 122 個站名未來 1–2 小時的進站量與目的地旅次，比較 LightGBM、GRU、TCN、STGCN 與 Graph WaveNet，並把預測結果轉成擁擠預警。

- 論文：[report/v2_manuscript.pdf](report/v2_manuscript.pdf)
- 互動儀表板：[線上版](https://chijiun.github.io/taipei-mrt-crowd-forecast/)，或用瀏覽器開啟 [dashboard/index.html](dashboard/index.html)

## 影片與論文的預警時間差異

原錄影以小時索引差計算提前時間。論文表 10 與簡報以整個觀測小時結束後立即發報為準。以 08:00–09:00 的觀測為例，09:00 發出的第一個時段預測與目標同時開始，第二個時段預測可提前一小時。G5 在事件開始前發出預警的比例為 71.59%（相對）與 71.45%（雙門檻）。影片的約 87% 包含事件開始當下才發出的告警。逐時評分與主模型預測均未改動。

## 主要結果

訓練期為 2025-10 至 2026-07，8 月用於驗證與選模，9 月為測試月，只評估一次。數值為進站與目的地旅次、t+1 與 t+2 四個任務的等權 MAE（人次／小時，越低越好）。

| 模型 | 9 月 MAE |
|---|---:|
| G5：LightGBM，空間特徵＋殘差目標 | **65.82** |
| G3：LightGBM，空間特徵 | 67.61 |
| G0b：LightGBM，僅單站特徵 | 69.78 |
| Graph WaveNet，自適應圖（3 個種子） | 76.46 ± 2.41 |
| STGCN，OD 圖（3 個種子） | 86.32 ± 3.50 |
| history-only：LightGBM，僅用近期進站歷史 | 128.62 |

完整結果與討論見論文 3.4 節與第 4 章。

## 1. 安裝環境

需要 Python 3.11。所有指令都在專案根目錄（本檔所在的資料夾）執行。

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

**macOS／Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export PYTHONPATH=src
```

安裝約需 10 分鐘，視網路速度而定。`PYTHONPATH` 只在目前的終端機有效，重開終端機後要再設定一次。

補充說明：

- **GPU（選用）：** 只有重新訓練深度模型時需要。有 NVIDIA 顯示卡的電腦，在上述步驟後改裝 CUDA 版 PyTorch：

  ```bash
  python -m pip install --force-reinstall --no-deps torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
  ```

- **重出論文 PDF（選用）：** 另需安裝 [pandoc](https://pandoc.org/installing.html) 與 Google Chrome。
- **本研究使用的環境：** Windows 11、Ryzen 5 7535HS、16 GB 記憶體、RTX 2050（4 GB）、Python 3.11.5。`requirements.txt` 會安裝較新的相容版本；若要使用與本研究相同的主要套件版本，再執行：

  ```bash
  python -m pip install pandas==2.2.3 numpy==2.1.3 scikit-learn==1.6.1 statsmodels==0.14.4 lightgbm==4.5.0 torch==2.9.0
  ```

  使用 GPU 時，請先執行這一行，再安裝上面的 CUDA 版 PyTorch。

## 2. 資料

執行所需的資料已附在專案中，不必另外下載。

| 檔案 | 內容 |
|---|---|
| `data/processed/panel_station_hour.parquet` | 各站每小時進站量與目的地旅次 |
| `data/processed/od_hourprofile_monthly.parquet` | 各月分時起訖站旅次 |
| `data/processed/v2/station_mapping.csv` | 站名對應與有效方向 |
| `data/external/` | 日曆、路線站序、天氣、活動與颱風資料 |

原始資料為臺北大眾捷運公司的「[臺北捷運各站分時進出量統計](https://data.gov.tw/dataset/128506)」。若要從原始檔重建面板，依序執行 `src/01_download_od.py` 與 `src/02_build_panel.py`；每個月的原始檔約 300 MB。重建會覆寫附上的面板，一般不需要執行。

## 3. 執行程式

先用這兩個指令確認環境正常，合計不到一分鐘：

```bash
python -m v2.check_manuscript_numbers --root .
python -m v2.j_figures --root .
```

第一個指令核對論文的關鍵數字與結果檔，最後一行應為 `0 failed`。第二個指令重畫論文的 4 張圖，輸出到 `report/figures/`。

模型訓練也有快速測試模式，只用少量資料跑一輪，用來確認程式可執行，分數沒有參考意義。每個約需 1–2 分鐘：

```bash
python -m v2.h1.run --device cpu --models H4 --seeds 42 --quick --max-train-batches 3 --run-id h1-quick-test
python -m v2.h2.run --device cpu --models H7 --seeds 42 --quick --max-train-batches 3 --run-id h2-quick-test
```

輸出在 `results/v2/quick/`。

## 4. 重現結果

### 4.1 從已儲存的預測重算論文表格

9 月各模型的逐筆預測都附在 `results/v2/final/j-v2-september-2026-r2/`，不必重新訓練即可重算：

| 指令 | 重現內容 |
|---|---|
| `python -m v2.j_report --root .` | 主結果、配對消融、圖結構對照、DM 檢定、日別與預警（表 3–8） |
| `python -m v2.j_supplement --root .` | 直接分類器比較與事件層級回放（表 9–10）；會重新訓練分類器，約 4 分鐘 |
| `python -m v2.j_link_load --root .` | 斷面與轉乘負荷（表 11） |
| `python src/v2_g_evidence.py` | 核對 LightGBM 的 8 月驗證分數與信賴區間 |
| `python -m v2.build_manuscript_pdf --root .` | 重出論文 PDF |

前三個指令會把結果寫回 `results/v2/final-analysis/j-v2-september-2026-r2/`，覆寫同名檔案；數值應與原檔相同，最多只有末位的捨入差異。

### 4.2 重新訓練模型

| 指令 | 內容 | 本研究的耗時 |
|---|---|---|
| `python src/v2_g5_rolling.py` | 重新訓練 G3 與 G5，在 6、7、8 月測試（表 12） | 約 20 分鐘（CPU，僅訓練） |
| `python src/v2_g_lightgbm.py --run-id g0-rerun` | LightGBM 基準：G0a、G0b、history-only | 約 50 分鐘（CPU） |
| `python -m v2.h1.run --device cuda --models H2 H3 H4 --run-id h1-stgcn-rerun` | STGCN 三種圖 × 3 個種子 | 約 1.7 小時（GPU） |
| `python -m v2.h1.run --device cuda --models H0 H1 --run-id h1-temporal-rerun` | GRU、TCN × 3 個種子 | 約 50 分鐘（GPU） |
| `python -m v2.h2.run --device cuda --run-id h2-rerun` | Graph WaveNet 固定 OD 圖、自適應圖 × 3 個種子 | 約 5.5 小時（GPU） |

- 滾動回測的結果寫到 `results/v2/backtest/g5-rolling/`，會覆寫同名檔案；其餘訓練結果寫到 `results/v2/validation/`，以 `--run-id` 命名，8 月驗證分數在各資料夾的 `scores.csv`。
- 深度模型的正式訓練要求以 `git clone` 取得專案，且沒有未提交的變更。每跑完一個指令，請先提交它產生的檔案，再執行下一個。
- 指令中的模型代號：H0＝GRU、H1＝TCN、H2／H3／H4＝STGCN 單位矩陣／實體路網／OD 圖；`v2.h2.run` 的 H6／H7＝Graph WaveNet 固定 OD／自適應圖。
- 不同顯示卡或套件版本可能讓深度模型的分數有小幅差異。

### 4.3 無法直接重跑的部分

- **9 月正式評估**（`src/v2/j_final.py`）設計為只能執行一次，且需要未放入 Git 的模型打包檔，因此不提供重跑。請用 4.1 節的方式核對已儲存的預測。
- **LightGBM 的完整 G1–G5 消融**（`src/v2_g_ablation.py`）需要未放入 Git 的基準預測檔，在新下載的專案中無法執行。可用 `src/v2_g_evidence.py` 核對其 8 月結果，並用 `src/v2_g5_rolling.py` 重新訓練其中的 G3 與 G5。

## 5. 專案結構

| 路徑 | 內容 |
|---|---|
| `src/v2/`、`src/v2_g*.py` | 論文使用的資料處理、模型、評估與繪圖程式 |
| `src/` 其他檔案 | 資料下載與前期版本的程式 |
| `configs/v2/` | 模型與實驗設定 |
| `data/`、`results/v2/` | 資料與結果 |
| `report/`、`dashboard/` | 論文與儀表板 |
| `tests/v2/` | 測試 |
| `docs/` | 研究規劃、資料規格與執行紀錄 |

## 附錄：前期版本

2026 年 11 月的前期版本保留在 [report/final_report.md](report/final_report.md)。它使用不同的輸入資訊與評分樣本，數字不能與上方結果直接比較。主要指令如下，第一個指令的訓練時間較長，且都會覆寫 `results/` 中的同名檔案：

```bash
python src/20_regression.py
python src/42_crowd_main.py
python src/43_alert_backtest.py --quick
```
