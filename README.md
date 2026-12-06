# 台北捷運站點人流預測與擁擠預警

第10組資料科學導論期末專題。本文件說明模型實際如何運作，以及如何重現主模型結果；重點是主模型路徑，不要求執行 repo 中的所有分析腳本。所有指令均在 repo 根目錄執行。

本專案在每個預測起點 `t`，預測各站未來 1–2 小時的進／出站量，並判斷下一小時是否可能擁擠。主研究期為 2025-10 至 2026-09（122 站 × 8760 小時）；訓練期至 2026-07，驗證期為 2026-08，測試期為 2026-09。

## 重要成果

以下成果以文字表格列出，下載後用一般文字編輯器也能閱讀；圖檔僅作輔助，不影響本節數字的可讀性。完整結果見 `results/reg_main.csv`、`results/clf_main.csv` 與 `results/clf_backtest.csv`。

迴歸主結果（測試集 2026-09，MAE 單位為人次／小時）：

| 任務 | Historical Average MAE | LightGBM-B MAE | 相對 HA 改善 |
|---|---:|---:|---:|
| 進站 t+1 | 75.91 | 38.48 | 49.3% |
| 出站 t+1 | 76.47 | 36.95 | 51.7% |
| 進站 t+2 | 75.91 | 41.62 | 45.2% |
| 出站 t+2 | 76.47 | 41.08 | 46.3% |

LightGBM-B 細部表現（測試集 2026-09）：

| 任務 | MAE | RMSE | 平日尖峰 MAE | 雨天 MAE | 無雨 MAE |
|---|---:|---:|---:|---:|---:|
| 進站 t+1 | 38.48 | 106.32 | 68.93 | 60.71 | 37.31 |
| 出站 t+1 | 36.95 | 90.94 | 72.46 | 53.56 | 36.08 |
| 進站 t+2 | 41.62 | 119.33 | 73.60 | 67.26 | 40.27 |
| 出站 t+2 | 41.08 | 109.19 | 77.71 | 60.31 | 40.06 |

擁擠預警表現（t+1，LightGBM 分類）：

| 標籤定義 | AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 相對門檻（各站 P95） | 0.973 | 0.965 | 0.773 | 0.859 |
| 絕對門檻（全網 P95） | 0.994 | 1.000 | 0.715 | 0.834 |
| 雙門檻（相對且絕對） | 0.974 | 0.965 | 0.827 | 0.890 |

雙門檻下，Historical Average 的 AP 為 0.915、Precision 0.959、Recall 0.612、F1 0.747。

預警回放回測（成本比 10:1）：六個測試月的事件提前偵測率為 97.7–99.4%，平均提前約 2 小時，誤報約每站每日 0.21–0.36 次；非例行事件偵測率為 62.9–93.9%。

## 模型實際運作

### 1. 輸入資料

主模型直接讀取已處理資料：

- `data/processed/panel_station_hour.parquet`：站點 × 小時面板，欄位包含 `ts`、`station`、`entries`、`exits`。
- `data/external/calendar.csv`：目標小時的平日／假日、連假、補班等日曆資訊。
- `data/external/weather_hourly.csv`：目標小時天氣；主結果使用觀測／再分析值，另有預報天氣評估。
- `data/external/events_station_hour.csv` 與 `data/external/typhoon_days.csv`：活動與颱風停班停課資訊。

重要定義：開放 OD 資料只有進站時段，因此面板中的 `exits(t)` 表示「t 時進站、目的地為該站」的人次，不是實際出站時間。出站預測應理解為「t+h 時進站、前往該站的人次」。

### 2. 特徵建立

每一列資料是一個預測起點 `(station, t)`，目標是 `y(t+h)`，其中 `h` 為 1 或 2。延遲特徵只使用 `t` 以前已知的流量；日曆、天氣與活動特徵對應目標小時 `t+h`。

主要特徵包含：

- 目前與近期流量：`lag_h`、`lag_{h+1}`、`lag_{h+2}`，以及 24、48、168、336 小時週期延遲。
- 站點量級 `scale`：該站過去 168 小時平均流量，用來讓大小站共用同一模型結構。
- 歷史剖面：以訓練期資料計算「站點 × 日別 × 小時」平均流量；日別分為平日、週六、週日／假日。
- 起點異常：目前流量相對歷史剖面的差與比例，例如 `anom_origin_s`、`ratio_origin`。
- 天氣衍生特徵：降雨變化、前 1／3 小時雨量、6 小時累積、雨開始、連續降雨時數、雨 × 假日與起點降雨。
- 活動與颱風旗標：目標小時是否受活動影響、是否為颱風停班停課日。
- 擁擠模型額外使用空間特徵：鄰站、同線與全網異常程度，以及 OD 流向推估的目的站壓力。

### 3. 迴歸模型

迴歸主模型是 LightGBM-B，分別訓練進站／出站與 t+1／t+2 共四個模型。訓練目標為 `y / scale`，並以 `scale` 加權；預測後再乘回 `scale` 並截斷為非負值。驗證集 2026-08 用於 early stopping，測試集 2026-09 只用於評估。

主程式為 `src/20_regression.py`，共用特徵與訓練邏輯在 `src/features.py`、`src/20_reglib.py` 與 `src/metrics.py`。輸出為 `results/reg_main.csv`、`results/reg_main.md`，逐筆預測與模型檔寫入暫存目錄。

### 4. 擁擠預警模型

擁擠標籤以目標小時總流量 `entries + exits` 定義：相對門檻為各站訓練期 P95，絕對門檻為全網站時訓練期 P95，雙門檻為兩者同時成立。主程式 `src/42_crowd_main.py` 訓練 LightGBM 分類模型，並以驗證集 Recall ≥ 0.7 的規則選定決策門檻。

預警回放由 `src/43_alert_backtest.py` 執行：目標小時 `k` 只要 t+1 模型在 `k-1` 或 t+2 模型在 `k-2` 的機率達到門檻 `tau`，就視為已預警。`tau` 在驗證月以漏報／誤報成本比選定，再套用到測試月。

## 執行主模型

建議使用 Python 3.11。安裝主模型所需套件：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell 啟用虛擬環境改用 `.venv\Scripts\Activate.ps1`。

環境檢查：

```bash
python -c "import pandas, numpy, sklearn, lightgbm; print('environment ok')"
python -m compileall src
```

在已包含 `data/processed/` 與 `data/external/` 的情況下，主模型執行順序如下：

```bash
python src/20_regression.py
python src/42_crowd_main.py
python src/43_alert_backtest.py --quick
```

`20_regression.py` 產生迴歸主結果；`42_crowd_main.py` 產生擁擠分類主結果，並在程式內呼叫空間特徵；`43_alert_backtest.py --quick` 只跑主切分預警回放，完整模式會加入多月滾動回測。快速檢查可用 `python src/20_regression.py --quick`，但重現上表數字需使用完整模式。

主要輸出：`results/reg_main.csv`、`results/reg_main.md`、`results/clf_main.csv`、`results/clf_main.md`、`results/clf_backtest.csv`。完整執行會覆寫這些結果檔；若要保留既有結果，請先備份或在複本目錄中執行。

## 評估方式

- 迴歸指標：MAE、RMSE、平日尖峰 MAE（7、8、17、18 時）、雨天 MAE。主測試集為 2026-09，訓練至 2026-07，驗證期 2026-08 用於 early stopping 與門檻選擇。
- 分類指標：AUC、AP、Precision、Recall、F1。決策門檻在驗證集上以 Recall ≥ 0.7 選定，目標為 Precision ≥ 0.9。
- 預警回放指標：事件提前偵測率、非例行事件偵測率、平均提前量、誤報／站／日與小時層級 Precision／Recall。
