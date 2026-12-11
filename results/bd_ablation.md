# 工作流 G：LightGBM-BD 消融實驗（測試集 2026-09，對齊 rounds=3000, es=100）

## 1. 迴歸消融（B / D-only / BD / BD+SARIMAX / EWMA / w=scale^2，附逐日成對 bootstrap ΔMAE 95% CI）

| target | horizon | model | n_features | best_iter | MAE | delta_MAE_vs_B | dMAE_ci95_lo | dMAE_ci95_hi | RMSE | peak_MAE | rain_MAE | dry_MAE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| entries | 1 | LightGBM-B | 56 | 1200 | 38.5 | 0 | 0 | 0 | 106 | 68.9 | 60.7 | 37.3 |
| entries | 1 | LightGBM-D-only | 22 | 2921 | 52.3 | 13.8 | 12.6 | 15.2 | 148 | 106 | 76.5 | 51.1 |
| entries | 1 | LightGBM-BD | 74 | 2390 | 37.8 | -0.686 | -0.964 | -0.362 | 105 | 68.1 | 59.3 | 36.7 |
| entries | 1 | LightGBM-BD+SARIMAX | 77 | 2028 | 37.5 | -0.931 | -1.3 | -0.522 | 105 | 67.5 | 58.6 | 36.4 |
| entries | 1 | LightGBM-BD+EWMA | 76 | 2216 | 37.6 | -0.865 | -1.15 | -0.569 | 104 | 68.2 | 58.8 | 36.5 |
| entries | 1 | LightGBM-BD (w=scale^2) | 74 | 1327 | 38.3 | -0.199 | -0.515 | 0.131 | 106 | 68.7 | 59.6 | 37.2 |
| exits | 1 | LightGBM-B | 56 | 1965 | 37 | 0 | 0 | 0 | 90.6 | 72.7 | 53.5 | 36.1 |
| exits | 1 | LightGBM-D-only | 22 | 2511 | 43.2 | 6.22 | 5.17 | 7.28 | 106 | 96.3 | 60.8 | 42.3 |
| exits | 1 | LightGBM-BD | 74 | 2326 | 36.7 | -0.263 | -0.563 | 0.055 | 89.6 | 73.2 | 52.5 | 35.9 |
| exits | 1 | LightGBM-BD+SARIMAX | 77 | 2997 | 36.5 | -0.528 | -0.864 | -0.185 | 88 | 72.2 | 51.8 | 35.6 |
| entries | 2 | LightGBM-B | 56 | 2588 | 41.5 | 0 | 0 | 0 | 119 | 73.2 | 66.3 | 40.2 |
| entries | 2 | LightGBM-D-only | 22 | 1396 | 54.9 | 13.5 | 11.8 | 15.3 | 146 | 111 | 79.6 | 53.6 |
| entries | 2 | LightGBM-BD | 74 | 2999 | 41.1 | -0.382 | -0.825 | 0.031 | 116 | 72.9 | 63.8 | 39.9 |
| entries | 2 | LightGBM-BD+SARIMAX | 77 | 2931 | 41.2 | -0.304 | -0.682 | 0.026 | 117 | 73.6 | 64.3 | 40 |
| exits | 2 | LightGBM-B | 56 | 2028 | 41.1 | 0 | 0 | 0 | 109 | 77.9 | 60.2 | 40.1 |
| exits | 2 | LightGBM-D-only | 22 | 1864 | 51.3 | 10.2 | 8.69 | 11.8 | 137 | 116 | 73.3 | 50.2 |
| exits | 2 | LightGBM-BD | 74 | 2393 | 40.9 | -0.202 | -0.607 | 0.208 | 107 | 76.9 | 59.2 | 39.9 |
| exits | 2 | LightGBM-BD+SARIMAX | 77 | 1855 | 41 | -0.106 | -0.45 | 0.211 | 107 | 77.8 | 58.8 | 40 |

## 2. 擁擠預警分類（t+1，同超參數重跑基準與 BD，驗證集 Recall >= 0.7）

| definition | model | n_features | AUC | AP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 相對 P95 | BD-classifier | 81 | 0.998 | 0.973 | 0.971 | 0.750 | 0.846 |
| 相對 P95 | D-baseline | 48 | 0.998 | 0.973 | 0.965 | 0.773 | 0.859 |
| 絕對門檻 | BD-classifier | 81 | 1.000 | 0.994 | 0.999 | 0.734 | 0.846 |
| 絕對門檻 | D-baseline | 48 | 1.000 | 0.994 | 1.000 | 0.715 | 0.834 |
| 雙門檻 | BD-classifier | 81 | 1.000 | 0.976 | 0.959 | 0.834 | 0.892 |
| 雙門檻 | D-baseline | 48 | 0.999 | 0.974 | 0.965 | 0.827 | 0.890 |

## 3. 事件級預警回放回測（2026-09，漏報:誤報成本比 10:1 與同誤報預算對照）

| model | policy | tau_star | n_events | prewarn_rate | mean_lead_h | missed_events | fa_per_station_day | n_nonroutine | prewarn_nonroutine |
|---|---|---|---|---|---|---|---|---|---|
| D-baseline | min cost 10:1 (valid) | 0.13 | 4078 | 0.9941 | 1.967 | 24 | 0.2626 | 385 | 0.9377 |
| BD-classifier | min cost 10:1 (valid) | 0.19 | 4078 | 0.9872 | 1.942 | 52 | 0.1997 | 385 | 0.8727 |
| BD-classifier | same FA budget (valid) | 0.13 | 4078 | 0.9912 | 1.956 | 36 | 0.2388 | 385 | 0.9065 |
