# 工作流 G：LightGBM-BD（合併 B + D 特徵）消融實驗（測試集 2026-09）

## 1. 迴歸主實驗（t+1 / t+2 進出站）

註：LightGBM-B / BD 採用 y/scale 搭配 weight=scale，在 L2 損失下等價於以 1/s_i 變異數倒數加權（防止大站主導分裂）；表末附上 w=scale^2（嚴格原尺度 L2）與 EWMA 作為對照。

| target | horizon | model | n_features | MAE | RMSE | peak_MAE | rain_MAE | dry_MAE |
|---|---|---|---|---|---|---|---|---|
| entries | 1 | LightGBM-B | 40 | 38.48 | 106.32 | 68.93 | 60.71 | 37.31 |
| entries | 1 | LightGBM-BD | 74 | 38.18 | 106.14 | 68.19 | 60.24 | 37.02 |
| entries | 1 | LightGBM-BD+EWMA | 76 | 38.16 | 106.35 | 69.60 | 60.79 | 36.97 |
| entries | 1 | LightGBM-BD (w=scale^2) | 74 | 39.33 | 108.26 | 70.62 | 61.13 | 38.18 |
| exits | 1 | LightGBM-B | 40 | 36.95 | 90.94 | 72.46 | 53.56 | 36.08 |
| exits | 1 | LightGBM-BD | 74 | 36.97 | 89.82 | 73.69 | 52.72 | 36.14 |
| entries | 2 | LightGBM-B | 40 | 41.62 | 119.33 | 73.60 | 67.26 | 40.27 |
| entries | 2 | LightGBM-BD | 74 | 41.51 | 118.05 | 73.93 | 65.33 | 40.25 |
| exits | 2 | LightGBM-B | 40 | 41.08 | 109.19 | 77.71 | 60.31 | 40.06 |
| exits | 2 | LightGBM-BD | 74 | 41.63 | 107.73 | 78.73 | 61.02 | 40.61 |

## 2. 擁擠預警分類（t+1，驗證集 Recall >= 0.7 選定門檻）

| definition | model | n_features | AUC | AP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 相對 P95 | BD-classifier | 78 | 0.998 | 0.974 | 0.971 | 0.746 | 0.844 |
| 相對 P95 | D-baseline | 41 | 0.998 | 0.973 | 0.965 | 0.773 | 0.859 |
| 絕對門檻 | BD-classifier | 78 | 1.000 | 0.994 | 1.000 | 0.720 | 0.837 |
| 絕對門檻 | D-baseline | 41 | 1.000 | 0.994 | 1.000 | 0.715 | 0.834 |
| 雙門檻 | BD-classifier | 78 | 0.999 | 0.971 | 0.959 | 0.821 | 0.884 |
| 雙門檻 | D-baseline | 41 | 0.999 | 0.974 | 0.965 | 0.827 | 0.890 |

## 3. 事件級預警回放回測（2026-09，漏報:誤報成本比 10:1）

| model | tau_star | n_events | prewarn_rate | mean_lead_h | missed_events | fa_per_station_day | n_nonroutine | prewarn_nonroutine |
|---|---|---|---|---|---|---|---|---|
| D-baseline | 0.13 | 4078 | 0.9941 | 1.967 | 24 | 0.2626 | 385 | 0.9377 |
| BD-classifier | 0.16 | 4078 | 0.9904 | 1.948 | 39 | 0.2134 | 385 | 0.9013 |
