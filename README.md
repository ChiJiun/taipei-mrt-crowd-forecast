# 台北捷運站點人流預測與擁擠預警

第 10 組資料科學導論期末專題（陳聖勳、簡筠方、翁祺鈞）。本專案預測台北捷運各站未來 1–2 小時的進站量與目的地旅次，並以預測結果判斷擁擠。所有指令均在 repo 根目錄執行。

**正式成果是 v2**，請以 v2 論文為準：

- 論文：[report/v2_manuscript.pdf](report/v2_manuscript.pdf)（原始檔 [report/v2_manuscript.md](report/v2_manuscript.md)）
- 互動儀表板：[dashboard/index.html](dashboard/index.html)，可離線開啟；情境選單中的「[v2-F-3 test] G5」為 9 月正式預測
- 研究規劃與執行紀錄：[docs/v2_research_plan.md](docs/v2_research_plan.md)、[docs/v2_tasks.md](docs/v2_tasks.md)

下方「v1 前期版本」保留 2026 年 11 月的結果作為對照。v1 與 v2 的資訊可用規則、站點集合和評分列都不同，兩版數字不能直接比較。

## v2 主要結果（2026 年 9 月測試月，一次性鎖定評估）

訓練期至 2026-07、驗證期為 2026-08，模型、門檻與比較組在 8 月鎖定後，只對 9 月評估一次（執行 `j-v2-september-2026-r2`，修正紀錄見 [docs/v2_j_correction_r2.md](docs/v2_j_correction_r2.md)）。數值為進站與目的地旅次、t+1 與 t+2 四任務的等權 MAE（人次／小時）。

| 模型 | 9 月 MAE |
|---|---:|
| G5 LightGBM，空間特徵＋殘差目標 | **65.82** |
| G3 LightGBM，空間特徵 | 67.61 |
| G0b LightGBM，僅單站特徵 | 69.78 |
| H7 Graph WaveNet，自適應圖（3 seeds） | 76.46 ± 2.41 |
| H4 STGCN，OD 圖（3 seeds） | 86.32 ± 3.50 |
| 歷史剖面 | 128.62 |

- G5 相對 G3 的配對差為 −1.79 人次（95% 區間 [−2.40, −1.26]）；6、7、8 月滾動回測三折也都同方向。
- 以 8 月門檻回放 9 月擁擠預警，全部站時 Recall 0.71–0.81、Precision 0.94–0.97；歷史剖面預料不到的非例行擁擠 Recall 只有 0.20–0.44。
- 完整表格、信賴區間、DM 檢定、事件回放與斷面負荷見論文第 7 章。

## 重現 v2

使用 Python 3.11，安裝套件（torch 為 CPU 版即可）：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell 啟用虛擬環境改用 `.venv\Scripts\Activate.ps1`。v2 程式放在 `src/v2/`，執行前設定 `PYTHONPATH=src`（PowerShell：`$env:PYTHONPATH = "src"`）。

9 月評估只能執行一次，已完成並鎖定；正式輸出在 `results/v2/final/j-v2-september-2026-r2/`。以下指令只讀取這些輸出，可重複執行：

```bash
python -m v2.j_report --root .                 # 主表、配對區間、DM 檢定、預警回放
python -m v2.j_supplement --root .             # 直接分類器比較與事件層級回放（鎖定後補充）
python -m v2.j_link_load --root .              # 斷面與轉乘負荷誤差傳遞
python src/v2_g5_rolling.py                    # 6–8 月滾動回測（不讀 9 月，需時較長）
python -m v2.j_figures --root .               # 重畫論文圖 1–4（report/figures/）
python -m v2.check_manuscript_numbers --root . # 核對論文數字與結果檔
python -m v2.build_manuscript_pdf --root .     # 重出論文 PDF（需 pandoc 與 Chrome）
```

儀表板以 `python dashboard/build_dashboard.py` 產生，加上 `--v2-predictions`、`--v2-run-json`、`--locked-manifest` 匯入 v2 正式預測。

資料面板不在 Git 中，可由原始資料重建：`src/01_download_od.py` 下載政府資料開放平臺的「臺北捷運各站分時進出量統計」（資料集 128506），`src/02_build_panel.py` 建立站點小時面板，`src/03_calendar.py` 建立日曆；v2 的站點映射與資料契約見 [docs/v2_data_contract.md](docs/v2_data_contract.md)。

---

## v1 前期版本（2026 年 11 月）

第10組資料科學導論期末專題。本專案預測各站未來 1–2 小時進／出站量，並判斷下一小時是否擁擠。資料期間為 2025-10 至 2026-09（122 站 × 8760 小時）；訓練期至 2026-07，驗證期為 2026-08，測試期為 2026-09。所有指令均在 repo 根目錄執行。

### 重現 v1 主結果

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

### 方法

- 每列資料為預測起點 `(station, t)`，目標為 `y(t+h)`，`h = 1, 2`。延遲特徵只使用 `t` 以前資料；日曆、天氣、活動特徵對應目標小時 `t+h`。
- 特徵包含近期與週期延遲、站點過去 168 小時平均量級 `scale`、訓練期歷史剖面、起點異常、天氣衍生特徵、活動與颱風旗標；擁擠模型另用鄰站、同線、全網異常與 OD 流向特徵。
- 迴歸模型為 LightGBM-B，進站／出站與 t+1／t+2 分別訓練；目標為 `y / scale` 並以 `scale` 加權，預測後乘回 `scale`。
- 擁擠標籤以 `entries + exits` 定義：相對門檻為各站訓練期 P95，絕對門檻為全網站時訓練期 P95，雙門檻為兩者同時成立。分類門檻在驗證集以 Recall ≥ 0.7 選定。
- 開放 OD 資料只有進站時段，`exits(t)` 表示「t 時進站、目的地為該站」的人次，不是實際出站時間。

### 結果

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
