# 台北捷運站點人流預測與擁擠預警

第10組資料科學導論期末專題。本專案預測各站未來 1–2 小時進／出站量，並判斷下一小時是否擁擠。資料期間為 2025-10 至 2026-09（122 站 × 8760 小時）；訓練期至 2026-07，驗證期為 2026-08，測試期為 2026-09。所有指令均在 repo 根目錄執行。

## 重現主結果

使用 Python 3.11，安裝套件：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell 啟用虛擬環境改用 `.venv\Scripts\Activate.ps1`。

主模型需要以下資料檔：

- `data/processed/panel_station_hour.parquet`
- `data/external/calendar.csv`
- `data/external/weather_hourly.csv`
- `data/external/events_station_hour.csv`
- `data/external/typhoon_days.csv`

執行：

```bash
python src/20_regression.py
python src/42_crowd_main.py
python src/43_alert_backtest.py --quick
```

主要輸出：`results/reg_main.csv`、`results/clf_main.csv`、`results/clf_backtest.csv`。執行會覆寫這些結果檔。

## 方法

- 每列資料為預測起點 `(station, t)`，目標為 `y(t+h)`，`h = 1, 2`。延遲特徵只使用 `t` 以前資料；日曆、天氣、活動特徵對應目標小時 `t+h`。
- 特徵包含近期與週期延遲、站點過去 168 小時平均量級 `scale`、訓練期歷史剖面、起點異常、天氣衍生特徵、活動與颱風旗標；擁擠模型另用鄰站、同線、全網異常與 OD 流向特徵。
- 迴歸模型為 LightGBM-B，進站／出站與 t+1／t+2 分別訓練；目標為 `y / scale` 並以 `scale` 加權，預測後乘回 `scale`。
- 擁擠標籤以 `entries + exits` 定義：相對門檻為各站訓練期 P95，絕對門檻為全網站時訓練期 P95，雙門檻為兩者同時成立。分類門檻在驗證集以 Recall ≥ 0.7 選定。
- 開放 OD 資料只有進站時段，`exits(t)` 表示「t 時進站、目的地為該站」的人次，不是實際出站時間。

## 結果

迴歸結果（測試集 2026-09，單位為人次／小時）：

| 任務 | HA MAE | LightGBM-B MAE | 改善 | RMSE | 尖峰 MAE | 雨天 MAE |
|---|---:|---:|---:|---:|---:|---:|
| 進站 t+1 | 75.91 | 38.48 | 49.3% | 106.32 | 68.93 | 60.71 |
| 出站 t+1 | 76.47 | 36.95 | 51.7% | 90.94 | 72.46 | 53.56 |
| 進站 t+2 | 75.91 | 41.62 | 45.2% | 119.33 | 73.60 | 67.26 |
| 出站 t+2 | 76.47 | 41.08 | 46.3% | 109.19 | 77.71 | 60.31 |

擁擠預警結果（t+1，LightGBM 分類）：

| 標籤定義 | AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 相對門檻 | 0.973 | 0.965 | 0.773 | 0.859 |
| 絕對門檻 | 0.994 | 1.000 | 0.715 | 0.834 |
| 雙門檻 | 0.974 | 0.965 | 0.827 | 0.890 |

預警回放回測（成本比 10:1）：事件提前偵測率 97.7–99.4%，平均提前約 2 小時，誤報每站每日 0.21–0.36 次；非例行事件偵測率 62.9–93.9%。

評估指標：迴歸使用 MAE、RMSE、平日尖峰 MAE（7、8、17、18 時）與雨天 MAE；分類使用 AP、Precision、Recall、F1。擁擠門檻為流量分位數代理，不是月台實際容量。
