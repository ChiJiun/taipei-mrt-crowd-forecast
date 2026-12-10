# 工作流 I：未登錄活動與即時異常溢流特徵回測（2026-09 與 2026-07，成本比 10:1）

無需事前活動清單，僅使用 $\le t$ 已觀測資料建構 `od_ratio_z_24h`、`od_ratio_z_168h`、`surge_consec_h`、`exits_entry_asym` 與 `surge_step_1h`。

| period | variant | tau_star | base_tau | n_events | prewarn_rate | base_prewarn_rate | mean_lead_h | missed_events | fa_per_station_day | base_fa_per_station_day | n_nonroutine | prewarn_nonroutine | base_prewarn_nonroutine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-09 | I-unlisted-surge | 0.16 | 0.13 | 4078 | 0.9926 | 0.9941 | 1.962 | 30 | 0.2467 | 0.2626 | 385 | 0.9221 | 0.9377 |
| 2026-07 | I-unlisted-surge | 0.19 | 0.25 | 3551 | 0.9837 | 0.9769 | 1.977 | 58 | 0.2524 | 0.2236 | 143 | 0.7203 | 0.6294 |
