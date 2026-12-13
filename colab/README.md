# 在 Google Colab 重現主結果

`run_colab.sh` 透過官方 [google-colab-cli](https://github.com/googlecolab/google-colab-cli) 在 Colab 高記憶體 CPU 機器上執行
`src/20_regression.py`、`src/42_crowd_main.py`、`src/43_alert_backtest.py`，再把結果與迴歸模型下載回本機。
主模型是 LightGBM（CPU），不需要 GPU。

## 前置

```bash
uv tool install 'google-colab-cli>=0.8.1'   # 已安裝者：uv tool upgrade google-colab-cli（僅支援 Linux / macOS）
colab usage                           # 第一次會印出授權連結，貼回授權碼後完成登入
```

無桌面環境（例如 SSH 進 VM）若出現 `Could not read the OAuth token from the OS keyring`，
token 不會保存，需在 colab CLI 所在的 Python 環境另外安裝 `keyrings.alt`。

## 執行

在 repo 根目錄：

```bash
bash colab/run_colab.sh                # 結果放到 colab_runs/<時間戳>/，不動 repo
APPLY=1 bash colab/run_colab.sh        # 另外覆寫 results/、figures/
STEPS="43" APPLY=1 bash colab/run_colab.sh   # 只跑指定步驟（20 / 42 / 43）
QUICK=1 bash colab/run_colab.sh        # 43 加 --quick（只跑 2026-09；不可與 APPLY=1 併用）
STEPS="tune" bash colab/run_colab.sh  # LightGBM-B 超參數搜尋（src/20_tune.py），約 4–5 小時
DRIVE=1 bash colab/run_colab.sh        # 互動終端機限定：開機後先授權掛載 Drive，結果備份到 MyDrive/Colab-AI/outputs/
```

- 需要 google-colab-cli >= 0.8.1（之前的版本遠端出錯時 `colab exec` 仍回傳 0），腳本會先檢查版本；
  每一步另外要求輸出出現成功標記才算成功。
- 不論成功或失敗，腳本結束時都會 `colab stop` 釋放機器；停止失敗會印出警告，請用 `colab sessions` 確認。
  `colab new --high-mem` 若逾時後改開一般機器，先前那台可能仍在伺服器端，同樣用 `colab sessions` 確認。
- `APPLY=1` 時若 `results/`、`figures/` 有未 commit 的變更會拒絕執行；工作目錄有未 commit 的程式或資料變更時，
  模型檔名會標記 `-dirty`。`APPLY=1` 不會更新本機 `data/interim/reg_models/`，需要時從 `colab_runs/<時間戳>/models/` 複製。
- `DRIVE=1` 在 detached tmux 內仍視為互動終端機，`drivemount` 會等待授權最多約 10 分鐘（期間 VM 計費）。
- Colab 會安裝 `fonts-noto-cjk`，圖表中文可正常顯示。
- 套件版本由 `colab/constraints.txt` 固定。Colab 為 Python 3.13，與 README 的 3.11 不同，數值可能有極小差異。
- 全部步驟約 65 分鐘（20：約 38 分鐘，42：約 11 分鐘，43 完整版：約 12 分鐘）。
- Colab 重跑的數值與 repo 內 `results/` 有小數點後一、二位的差異（LightGBM 多執行緒與環境差異），
  使用 `APPLY=1` 覆寫後 `src/50_check_report_numbers.py` 會回報與 `report/final_report.md` 不一致；
  除非同時更新報告，否則不要 commit 覆寫後的 `results/`。

## 超參數搜尋（STEPS="tune"）

- 在 Colab 背景執行 `src/20_tune.py`，本機每 5 分鐘輪詢一次進度；`TUNE_ARGS` 傳參數給腳本（預設 `--trials 30 --timeout-min 60`），`TUNE_MAX_HOURS`（預設 6）為輪詢上限。
- 輸出 `results/reg_tuned*.csv`／`.md` 與 `models/reg_models_tuned/`；不改主結果 `reg_main*` 與 `20_reglib` 的預設參數。

## 輸出

`colab_runs/<時間戳>/`（已加入 `.gitignore`）：

| 路徑 | 內容 |
|---|---|
| `results/`、`figures/` | 三支程式的輸出 |
| `models/reg_models/` | LightGBM-B 迴歸模型（`lgbB_h{1,2}_{entries,exits}.txt` 與對應特徵欄位 `_cols.csv`） |
| `reg_models-<commit>.tgz` | 上述模型的壓縮檔，發佈到 GitHub Release 供組員下載 |
| `COMMIT` | 執行時的 commit |

## 使用已發佈的模型

從 GitHub Release 下載 `reg_models-<commit>.tgz`，在 repo 根目錄解壓後（模型須與該 commit 的程式碼搭配）：

```python
import importlib, sys
import lightgbm as lgb, pandas as pd
sys.path.insert(0, "src")
from features import load_panel
R = importlib.import_module("20_reglib")

target, h = "entries", 1
fr = R.build(load_panel(), target, h)                      # 與訓練相同的特徵
m = lgb.Booster(model_file=f"reg_models/lgbB_h{h}_{target}.txt")
cols = pd.read_csv(f"reg_models/lgbB_h{h}_{target}_cols.csv").iloc[:, 0].tolist()
fr["pred"] = R.predict(m, fr, cols, scaled=True)            # 模型輸出 y/scale，predict 會乘回 scale
```
