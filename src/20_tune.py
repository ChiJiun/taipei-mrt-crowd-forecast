"""工作流 B 補充實驗：以 Optuna 搜尋 LightGBM-B 的超參數。

- 搜尋目標：驗證集（2026-08）原尺度 MAE；early stopping 也用驗證集（與 20_regression.py 相同）。
- 第 0 個 trial 固定為現行 LightGBM-B 參數（20_reglib.LGB_PARAMS + B_PARAMS），作為對照。
- 測試集（2026-09）只在搜尋結束後評估一次：現行參數 vs 驗證集最佳參數。
- 不改動主結果（results/reg_main*）與 20_reglib 的預設參數。

輸出：
  results/reg_tuned.csv          每個 (target, horizon) 的現行／調參後測試指標與最佳參數
  results/reg_tuned_trials.csv   所有 trial 的參數與驗證 MAE
  results/reg_tuned.md           摘要表
  data/interim/reg_models_tuned/ 調參後模型（gitignored）

用法：python src/20_tune.py [--trials 30] [--timeout-min 60] [--targets entries,exits] [--horizons 1,2]
      python src/20_tune.py --smoke   # 煙霧測試：entries h=1、2 trials、learning_rate 下限 0.2、最多 50 輪
需要額外套件：optuna（pip install optuna）
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import INTERIM, RESULTS  # noqa: E402
from features import load_panel  # noqa: E402
from metrics import reg_metrics  # noqa: E402

R = importlib.import_module("20_reglib")
MODEL_DIR = INTERIM / "reg_models_tuned"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEARCHED = ["learning_rate", "num_leaves", "min_data_in_leaf", "feature_fraction", "bagging_fraction",
            "lambda_l1", "lambda_l2", "min_gain_to_split"]


L1_MIN = 1e-8  # lambda_l1 用 log 尺度搜尋，現行值 0 以此近似


def current_params() -> dict:
    """現行參數投影到搜尋空間（供 enqueue 為 trial 0）。"""
    base = {**R.LGB_PARAMS, **R.B_PARAMS}
    p = {k: base.get(k, 0.0) for k in SEARCHED}
    p["lambda_l1"] = max(p["lambda_l1"], L1_MIN)
    return p


def suggest(trial: optuna.Trial, smoke: bool) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.2 if smoke else 0.02, 0.3 if smoke else 0.15,
                                             log=True),
        "num_leaves": trial.suggest_int("num_leaves", 31, 511, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 500, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l1": trial.suggest_float("lambda_l1", L1_MIN, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
        "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
    }


def valid_mae(m, va, cols) -> float:
    return float(np.abs(R.predict(m, va, cols, True) - va.y).mean())


def tune_one(panel, target, h, n_trials, timeout_s, smoke):
    fr = R.build(panel, target, h)
    tr, va, te = R.split(fr)
    cols = R.cols_full(fr)
    rounds = 50 if smoke else 3000
    trial_rows = []

    def objective(trial):
        prm = suggest(trial, smoke)
        t0 = time.time()
        m = R.fit(tr, va, cols, R.B_OBJ, True, params=prm, rounds=rounds)
        v = valid_mae(m, va, cols)
        trial.set_user_attr("best_iter", m.best_iteration)
        trial_rows.append({"target": target, "horizon": h, "trial": trial.number, "valid_MAE": round(v, 3),
                           "best_iter": m.best_iteration, "sec": round(time.time() - t0), **prm})
        print(f"  {target} h={h} trial {trial.number}: valid_MAE={v:.3f} iter={m.best_iteration} "
              f"sec={time.time() - t0:.0f}", flush=True)
        return v

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    enq = current_params()
    baseline = dict(R.B_PARAMS)  # 對照組：與 20_regression.py 的 LightGBM-B 完全相同的參數
    if smoke:
        enq["learning_rate"] = baseline["learning_rate"] = 0.2
    study.enqueue_trial(enq)  # trial 0 = 現行參數
    study.optimize(objective, n_trials=n_trials, timeout=timeout_s)

    rows = []
    for name, prm in (("LightGBM-B", baseline), ("LightGBM-B-tuned", study.best_params)):
        m = R.fit(tr, va, cols, R.B_OBJ, True, params=prm, rounds=rounds)
        p = R.predict(m, te, cols, True)
        r = {"target": target, "horizon": h, "method": name, **reg_metrics(te.y, p, te),
             "valid_MAE": round(valid_mae(m, va, cols), 3), "best_iter": m.best_iteration,
             "n_trials": len(study.trials), "params": json.dumps(prm, sort_keys=True)}
        rows.append(r)
        if name.endswith("tuned"):
            m.save_model(str(MODEL_DIR / f"lgbB_tuned_h{h}_{target}.txt"), num_iteration=m.best_iteration)
            pd.Series(cols).to_csv(MODEL_DIR / f"lgbB_tuned_h{h}_{target}_cols.csv", index=False)
    return rows, trial_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--timeout-min", type=float, default=60, help="每個 (target, horizon) 的搜尋時間上限")
    ap.add_argument("--targets", default="entries,exits")
    ap.add_argument("--horizons", default="1,2")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    targets = ["entries"] if a.smoke else a.targets.split(",")
    hs = [1] if a.smoke else [int(x) for x in a.horizons.split(",")]
    n_trials = 2 if a.smoke else a.trials
    suffix = "_smoke" if a.smoke else ""

    panel = load_panel()
    rows, trials = [], []
    for h in hs:
        for tgt in targets:
            r, t = tune_one(panel, tgt, h, n_trials, a.timeout_min * 60, a.smoke)
            rows += r
            trials += t
            # 每完成一組就寫檔，長時間執行中斷時保留已完成的部分
            pd.DataFrame(rows).to_csv(RESULTS / f"reg_tuned{suffix}.csv", index=False)
            pd.DataFrame(trials).to_csv(RESULTS / f"reg_tuned_trials{suffix}.csv", index=False)

    df = pd.DataFrame(rows)
    piv = df.pivot_table(index=["target", "horizon"], columns="method", values=["MAE", "valid_MAE"])
    lines = ["# LightGBM-B 超參數搜尋（Optuna TPE）\n",
             f"每組最多 {n_trials} trials／{a.timeout_min:g} 分鐘；trial 0 為現行參數。"
             "搜尋只看驗證集（2026-08），測試集（2026-09）於搜尋後各評估一次。\n",
             "| 任務 | 驗證 MAE 現行 | 驗證 MAE 調參 | 測試 MAE 現行 | 測試 MAE 調參 | 測試改善 |",
             "|---|---:|---:|---:|---:|---:|"]
    for (tgt, h), r in piv.iterrows():
        b, t = r[("MAE", "LightGBM-B")], r[("MAE", "LightGBM-B-tuned")]
        lines.append(f"| {'進站' if tgt == 'entries' else '出站'} t+{h} | {r[('valid_MAE', 'LightGBM-B')]:.2f} | "
                     f"{r[('valid_MAE', 'LightGBM-B-tuned')]:.2f} | {b:.2f} | {t:.2f} | {100 * (1 - t / b):+.1f}% |")
    lines += ["", "## 最佳參數", ""]
    for r in df[df.method == "LightGBM-B-tuned"].itertuples():
        lines.append(f"- {r.target} t+{r.horizon}（iter {r.best_iter}）：`{r.params}`")
    (RESULTS / f"reg_tuned{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
