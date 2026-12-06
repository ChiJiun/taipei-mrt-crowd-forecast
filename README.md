# 台北捷運站點人流預測與擁擠預警 — 程式碼與重現說明

第10組資料科學導論期末專題。本文件說明如何安裝環境、執行程式與重現結果；所有指令均在 repo 根目錄執行。繳交時，本 repo 的程式碼與資料目錄放入 `Group10_code/`，本文件另存為 `Group10_README.md`。

本專案預測台北捷運各站未來 1–2 小時的進／出站量（迴歸），以及下一小時是否擁擠（分類），並分析雨天、假日與大型活動對人流與預測誤差的影響。主研究期為 2025-10 至 2026-09（122 站 × 8760 小時）；訓練期至 2026-07，驗證期為 2026-08，測試期為 2026-09。延長回測另使用 2024-10 起的歷史面板。

## 目錄結構

| 路徑 | 內容 |
|---|---|
| `src/01_download_od.py`、`src/02_build_panel.py`、`src/03_calendar.py` | 下載 OD 資料、建立站點×小時面板、建立日曆資料 |
| `src/04_baselines_t1.py` | 基準方法與 LightGBM 比較，產生表一與逐筆預測 |
| `src/10_*.py`、`src/11_eda.py` | 天氣、活動、颱風假等外部資料與 EDA |
| `src/20_*.py` | 迴歸主模型、分位數區間、SHAP、雨天分析與多月回測 |
| `src/30_*.py`、`src/31_*.py`、`src/32_*.py` | SARIMAX／Prophet 對照、K-means 站型分群與各站型誤差 |
| `src/40_*.py`、`src/41_*.py`、`src/42_*.py`、`src/43_*.py` | 空間特徵、擁擠分類與預警回放回測 |
| `src/50_*.py` | 報告圖表、報告數字核對、Word 報告與簡報產生 |
| `src/config.py`、`src/features.py`、`src/metrics.py`、`src/plotting.py` | 共用路徑、特徵、評估指標與繪圖設定 |
| `data/processed/` | 已處理面板與 OD 聚合資料；繳交包應保留，快速重現時不需重新下載 |
| `data/external/` | 日曆、天氣、活動、站點路線等外部資料 |
| `results/` | 模型結果表與摘要（csv／md／json／parquet） |
| `figures/` | 報告與簡報使用的圖檔 |
| `report/` | 報告原稿與簡報來源；`final_report.md` 為報告文字來源 |

`data/raw/`、`data/interim/` 與 `results/pred_*.parquet` 為執行時產生的暫存或中間檔，不需要放入繳交包；若不存在，程式會在需要時重新建立或下載。

## 環境安裝

建議使用 Python 3.11。Prophet 與 LightGBM 需要對應平台的 wheel；若使用其他 Python 版本，請先確認這兩個套件可正常安裝。

在 repo 根目錄執行：

```bash
python -m venv .venv
```

啟用虛擬環境：

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

安裝套件：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

安裝後可先做環境檢查：

```bash
python -c "import pandas, numpy, sklearn, lightgbm, statsmodels, prophet, shap, docx, pptx; print('environment ok')"
python -m compileall src
```

## 資料說明

- 捷運 OD 流量：臺北大眾捷運公司「每日分時各站 OD 流量統計資料」（政府資料開放平臺 dataset 128506）。`src/01_download_od.py` 會下載月檔並聚合；原始月檔在聚合後刪除，`data/interim/` 只保留中間聚合檔。
- 已處理面板：`data/processed/panel_station_hour.parquet` 為主研究期站點×小時面板；`panel_station_hour_hist.parquet` 為含 2024-10 起歷史資料的延長面板；`od_daily.parquet` 與 `od_hourprofile_monthly.parquet` 為 OD 日流向與分時聚合；`stations.csv` 為站點清單。
- 日曆：`data/external/calendar.csv` 由 `src/03_calendar.py` 產生，內容包含平日／假日、連假與補班等資訊。
- 天氣：使用 Open-Meteo 逐時再分析與歷史預報格點資料。主結果中的「觀測」天氣是模式再分析值，不是氣象站實測；另以 JMA historical forecast 評估實際部署時使用預報天氣的差異。
- 活動：`data/external/events.csv` 為活動清單，含來源網址與信心等級；`events_station_hour.csv` 為活動影響的站點×小時資料。活動規模多為估計值，部分場館活動可能漏列。
- 颱風停班停課日：`data/external/typhoon_days.csv`，用於 EDA 與特殊日分析。

重要定義：開放 OD 資料只有進站時段，因此面板中的 `exits(t)` 表示「t 時進站、目的地為該站」的人次，不是實際出站時間。出站預測應理解為「t+h 時進站、前往該站的人次」。

## 快速重現（使用繳交包內已附資料與結果）

若繳交包已包含 `data/processed/`、`data/external/`、`results/`、`figures/` 與 `report/final_report.md`，可先核對報告數字是否能追溯到結果檔：

```bash
python src/50_check_report_numbers.py --strict
```

此指令會檢查報告中的關鍵數字與 `results/` 中的 csv／json 是否一致；若有不一致或必要結果檔缺失，會回傳非 0 狀態。

若要重新產生報告圖表、Word 報告與簡報：

```bash
python src/50_figures.py
python src/50_check_report_numbers.py --strict
python src/50_build_docx.py
python src/50_build_slides.py
```

產生 PDF 時，可使用 LibreOffice：

```bash
soffice --headless --convert-to pdf --outdir report report/final_report.docx
soffice --headless --convert-to pdf --outdir report report/slides.pptx
```

最後將產生的 PDF 依繳交格式改名為 `Group10_report.pdf` 與 `Group10_slides.pdf`。若沒有 LibreOffice，也可用 Word／PowerPoint 匯出 PDF。

## 完整重跑

完整重跑需要網路下載 OD 資料，且模型訓練時間較長。建議依下列順序執行；括號中的時間為原開發環境的概略時間，實際時間會依電腦效能而異。

### 1. 建立資料面板

繳交包已附 `data/processed/` 時，通常不需重跑這一步。若要從原始 OD 重新建立：

```bash
python src/01_download_od.py 2025-10 2026-09
python src/01_download_od.py 2024-10 2025-09
python src/02_build_panel.py
python src/03_calendar.py
```

主要產出：`data/processed/panel_station_hour.parquet`、`data/processed/panel_station_hour_hist.parquet`、`data/processed/od_daily.parquet`、`data/processed/od_hourprofile_monthly.parquet`、`data/external/calendar.csv`。

### 2. 外部資料與 EDA

```bash
python src/10_weather.py
python src/10_events_merge.py
python src/10_events.py
python src/11_eda.py
```

主要產出：`data/external/weather_hourly.csv`、`data/external/weather_forecast_hourly.csv`、`data/external/events.csv`、`data/external/events_station_hour.csv`、`results/eda_*.csv`、`results/eda_summary.md`、`figures/eda_*.png`。

### 3. 基準方法

```bash
python src/04_baselines_t1.py --horizon 1
python src/04_baselines_t1.py --horizon 2
```

主要產出：`results/table1_regression_h1.csv` 與後續時間序列／站型誤差分析需要的 LightGBM 逐筆預測。

### 4. 迴歸主模型

```bash
python src/20_regression.py
python src/20_supplement.py
python src/20_rain_analysis.py
python src/20_shap.py
python src/20_quantile.py
python src/20_backtest.py
python src/20_weather_forecast.py
```

主要產出：`results/reg_main.csv`、`results/reg_ablation.csv`、`results/reg_quantile.csv`、`results/reg_backtest_monthly.csv`、`results/reg_weather_forecast.md`、`results/reg_shap_*.csv`、`results/reg_summary.md` 與 `figures/reg_*.png`。`20_shap.py` 需要 `20_regression.py` 先產生的模型；多數 `20_*.py` 支援 `--quick` 快速模式，適合先確認流程可跑。

### 5. 時間序列對照與站型分群

```bash
python src/31_clustering.py
python src/30_timeseries.py
python src/32_cluster_error.py
```

主要產出：`results/ts_compare.csv`、`results/ts_station_metrics.csv`、`results/cluster_assignments.csv`、`results/cluster_profiles.csv`、`results/cluster_error.csv`、`results/ts_cluster_summary.md` 與 `figures/ts_*.png`、`figures/cluster_*.png`。`30_timeseries.py` 全量約 11 分鐘（4 核）；可用 `--quick` 只跑代表站。

### 6. 空間特徵與擁擠預警

```bash
python src/40_crowd_baseline.py
python src/41_spatial_features.py
python src/42_crowd_main.py
python src/43_alert_backtest.py
```

主要產出：`results/clf_table2.md`、`results/spatial_ablation.csv`、`results/clf_main.csv`、`results/clf_backtest.csv`、`results/clf_summary.md` 與 `figures/clf_*.png`。`42_crowd_main.py` 與 `43_alert_backtest.py` 可加 `--quick` 先做快速檢查。

### 7. 報告與簡報

```bash
python src/50_figures.py
python src/50_check_report_numbers.py --strict
python src/50_build_docx.py
python src/50_build_slides.py
soffice --headless --convert-to pdf --outdir report report/final_report.docx
soffice --headless --convert-to pdf --outdir report report/slides.pptx
```

主要產出：`figures/final_*.png`、`report/final_report.docx`、`report/slides.pptx`、`report/final_report.pdf`、`report/slides.pdf`。繳交時再改名為 `Group10_report.pdf` 與 `Group10_slides.pdf`。

## 評估與結果核對

- 迴歸指標：MAE、RMSE、平日尖峰 MAE（7、8、17、18 時）、雨天 MAE。主測試集為 2026-09，訓練至 2026-07，驗證期 2026-08 用於 early stopping 與門檻選擇。
- 分類指標：AUC、AP、Precision、Recall、F1。擁擠標籤以各站訓練期「進＋出」P95 為相對門檻，另分析絕對門檻與雙門檻；決策門檻在驗證集上以 Recall ≥ 0.7 選定。
- 報告數字核對：`python src/50_check_report_numbers.py --strict` 會逐項核對報告關鍵數字與 `results/` 結果檔；定稿前應以此指令確認無缺失或不一致。
- 快速模式：多個模型腳本支援 `--quick`，只跑部分目標或較少抽樣，適合確認環境與流程；正式結果請使用完整模式。

## 注意事項與限制

- 天氣資料為 Open-Meteo 格點模式值，不是單一測站實測；主結果使用目標小時再分析值，等同假設預報完全準確。專案另以 JMA historical forecast 評估部署情境，整體 MAE 差異約 0.1。
- 活動規模與影響時段為估計，北流、世貿小型展覽等活動可能漏列；活動站時誤差仍較大。
- 擁擠定義是資料驅動的流量門檻，不是月台或車廂實際人數；OD 資料無法觀察不出站的轉乘人流。
- 環狀線與部分轉乘站名稱在 OD 資料中有單向或拆名情形，解讀站點總量與擁擠標籤時需注意。
- 完整重跑會覆寫 `results/`、`figures/` 與 `report/` 中的產出；若要保留繳交版結果，請先備份或在複本目錄中執行。

## 常見問題

- `ModuleNotFoundError: No module named 'docx'` 或 `pptx`：請確認已執行 `python -m pip install -r requirements.txt`，且目前啟用的是專案虛擬環境。
- Prophet 或 LightGBM 安裝失敗：多半是 Python 版本或平台 wheel 問題，建議改用 Python 3.11 重新建立虛擬環境。
- 找不到 `data/interim/` 或模型中間檔：`data/interim/` 未放入繳交包是正常的；需要時依完整重跑順序重新產生。`20_shap.py` 需要先跑 `20_regression.py`。
- 圖中文字型顯示異常：報告與簡報使用 Microsoft JhengHei；在沒有此字型的環境中會自動替代，數字與版面仍可檢查，但正式 PDF 建議在有該字型的環境產生。
