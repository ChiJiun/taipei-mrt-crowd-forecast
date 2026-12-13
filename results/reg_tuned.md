# LightGBM-B 超參數搜尋（Optuna TPE）

每組最多 30 trials／60 分鐘；trial 0 為現行參數。搜尋只看驗證集（2026-08），測試集（2026-09）於搜尋後各評估一次。

| 任務 | 驗證 MAE 現行 | 驗證 MAE 調參 | 測試 MAE 現行 | 測試 MAE 調參 | 測試改善 |
|---|---:|---:|---:|---:|---:|
| 進站 t+1 | 39.40 | 38.20 | 38.48 | 37.29 | +3.1% |
| 進站 t+2 | 43.61 | 42.54 | 41.62 | 40.96 | +1.6% |
| 出站 t+1 | 37.83 | 37.07 | 36.97 | 36.30 | +1.8% |
| 出站 t+2 | 42.70 | 42.28 | 41.13 | 40.66 | +1.1% |

## 最佳參數

- entries t+1（iter 2998）：`{"bagging_fraction": 0.9799060135003572, "feature_fraction": 0.8810176650783491, "lambda_l1": 1.5179263542718864e-07, "lambda_l2": 0.09327253044042283, "learning_rate": 0.020321074534388698, "min_data_in_leaf": 23, "min_gain_to_split": 0.25737190135587984, "num_leaves": 500}`
- exits t+1（iter 2043）：`{"bagging_fraction": 0.9108963545580604, "feature_fraction": 0.7345722937968694, "lambda_l1": 1.6403952821719782e-07, "lambda_l2": 0.4800286378800206, "learning_rate": 0.020635324391822942, "min_data_in_leaf": 23, "min_gain_to_split": 0.06776859888608278, "num_leaves": 476}`
- entries t+2（iter 3000）：`{"bagging_fraction": 0.6792739208200469, "feature_fraction": 0.7014578142158272, "lambda_l1": 1.2005100001486524e-07, "lambda_l2": 2.0832075564832966, "learning_rate": 0.031169148943639702, "min_data_in_leaf": 23, "min_gain_to_split": 0.07701594384193086, "num_leaves": 235}`
- exits t+2（iter 2121）：`{"bagging_fraction": 0.8396260464160976, "feature_fraction": 0.9680452185146732, "lambda_l1": 6.543811851388783e-07, "lambda_l2": 0.04406706563135049, "learning_rate": 0.030345894885403988, "min_data_in_leaf": 64, "min_gain_to_split": 0.15670308485236137, "num_leaves": 253}`
