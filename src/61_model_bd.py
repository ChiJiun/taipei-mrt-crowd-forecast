"""Workstream G (Issue #11): Unified LightGBM-BD (merging Workstream B + D features)
and L2 weighting verification.

Compares against committed baselines in results/reg_main.csv, results/clf_main.csv,
and results/clf_backtest.csv using identical LightGBM hyperparameters & splits:
  1. Regression (entries/exits, h=1/2):
     - LightGBM-B (baseline from results/reg_main.csv)
     - LightGBM-BD (B + D spatial features: nb*, line_*, net_*, od_*, *_rel)
     - LightGBM-BD+EWMA (entries h=1: adding Kalman-inspired EWMA origin anomaly)
     - LightGBM-BD (w=scale^2) (entries h=1: exact original-scale L2 vs 1/s_i weighting)
  2. Crowd Warning Classification (t+1, relative / absolute / dual thresholds) &
     Event-level Alert Replay Backtest (2026-09, cost ratio 10:1):
     - D-baseline (from results/clf_main.csv & results/clf_backtest.csv)
     - BD-classifier (base + spatial + B daytype / origin anomaly / typhoon / rain derivatives)

Usage:
  python src/61_model_bd.py

Outputs:
  results/bd_ablation.csv, results/bd_clf_ablation.csv, results/bd_replay_ablation.csv
  results/bd_ablation.md, figures/bd_ablation.png
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FIGURES, RESULTS, TRAIN_END  # noqa: E402
from features import load_panel  # noqa: E402
from metrics import clf_metrics, pick_threshold, reg_metrics  # noqa: E402
from plotting import plt  # noqa: E402

R = importlib.import_module("20_reglib")
D = importlib.import_module("40_crowd_lib")
SP = importlib.import_module("41_spatial_features")
AB = importlib.import_module("43_alert_backtest")


def add_ewma_state(fr: pd.DataFrame) -> pd.DataFrame:
    """Fast Kalman-like EWMA of origin anomaly (strictly <= t, no leakage)."""
    fr = fr.copy()
    g = fr.groupby("station", observed=True)["anom_origin_s"]
    fr["ewma_anom_3h"] = g.transform(lambda s: s.ewm(span=3, min_periods=1).mean()).astype("float32")
    fr["ewma_anom_12h"] = g.transform(lambda s: s.ewm(span=12, min_periods=1).mean()).astype("float32")
    return fr


def run_regression_ablation(panel: pd.DataFrame) -> pd.DataFrame:
    base_reg = pd.read_csv(RESULTS / "reg_main.csv")
    base_b = base_reg[base_reg["method"] == "LightGBM-B"]
    rows = []
    sp_cache = {h: SP.spatial_features(panel, h=h, train_end=TRAIN_END) for h in (1, 2)}

    for h in (1, 2):
        sp = sp_cache[h]
        for tgt in ("entries", "exits"):
            print(f"[REG] {tgt} h={h}...", flush=True)
            b_row = base_b[(base_b["target"] == tgt) & (base_b["horizon"] == h)].iloc[0]
            rows.append({
                "task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-B",
                "n_features": 40, "best_iter": np.nan,
                "MAE": float(b_row["MAE"]), "RMSE": float(b_row["RMSE"]),
                "peak_MAE": float(b_row["peak_MAE"]), "rain_MAE": float(b_row["rain_MAE"]),
                "dry_MAE": float(b_row["dry_MAE"]),
            })

            fr = R.build(panel, tgt, h)
            fr = fr.merge(sp, on=["ts", "station"], how="left")
            fr = SP.add_relative(fr)
            fr = add_ewma_state(fr)

            tr, va, te = R.split(fr)
            ewma_cols = ["ewma_anom_3h", "ewma_anom_12h"]
            all_cols = R.cols_full(fr)
            cols_bd = [c for c in all_cols if c not in ewma_cols]

            m = R.fit(tr, va, cols_bd, objective=R.B_OBJ, scaled=True, params=R.B_PARAMS, rounds=2000, es=80)
            p = R.predict(m, te, cols_bd, scaled=True)
            met = reg_metrics(te["y"], p, te)
            rows.append({"task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-BD",
                         "n_features": len(cols_bd), "best_iter": m.best_iteration, **met})
            print(f"   LightGBM-B         MAE={b_row['MAE']:.2f} rain={b_row['rain_MAE']:.2f}", flush=True)
            print(f"   LightGBM-BD        MAE={met['MAE']:.2f} RMSE={met['RMSE']:.2f} "
                  f"peak={met['peak_MAE']:.2f} rain={met.get('rain_MAE', np.nan):.2f}", flush=True)

            if tgt == "entries" and h == 1:
                # EWMA state tracker check
                m_ew = R.fit(tr, va, all_cols, objective=R.B_OBJ, scaled=True, params=R.B_PARAMS, rounds=2000, es=80)
                p_ew = R.predict(m_ew, te, all_cols, scaled=True)
                met_ew = reg_metrics(te["y"], p_ew, te)
                rows.append({"task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-BD+EWMA",
                             "n_features": len(all_cols), "best_iter": m_ew.best_iteration, **met_ew})
                print(f"   LightGBM-BD+EWMA   MAE={met_ew['MAE']:.2f} rain={met_ew.get('rain_MAE', np.nan):.2f}", flush=True)

                # Weighting check: weight=scale (1/s_i) vs weight=scale^2 (exact original-scale L2)
                ytr, yva = tr.y / tr.scale, va.y / va.scale
                dtr = lgb.Dataset(tr[cols_bd], ytr, weight=tr.scale ** 2, categorical_feature=["station"])
                dva = lgb.Dataset(va[cols_bd], yva, weight=va.scale ** 2, reference=dtr)
                prm = {**R.LGB_PARAMS, "objective": "regression"}
                m_l2 = lgb.train(prm, dtr, num_boost_round=2000, valid_sets=[dva],
                                 callbacks=[lgb.early_stopping(80, verbose=False)])
                p_l2 = R.predict(m_l2, te, cols_bd, scaled=True)
                met_l2 = reg_metrics(te["y"], p_l2, te)
                rows.append({"task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-BD (w=scale^2)",
                             "n_features": len(cols_bd), "best_iter": m_l2.best_iteration, **met_l2})
                print(f"   LightGBM-BD (s^2)  MAE={met_l2['MAE']:.2f} RMSE={met_l2['RMSE']:.2f} "
                      f"peak={met_l2['peak_MAE']:.2f} rain={met_l2.get('rain_MAE', np.nan):.2f}", flush=True)

    return pd.DataFrame(rows)


def run_crowd_ablation(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare D-baseline (from results/clf_main.csv & clf_backtest.csv) vs BD-classifier."""
    p2 = panel[["ts", "station"]].copy()
    p2["entries"] = panel["entries"] + panel["exits"]
    p2["exits"] = panel["exits"]

    thr_rel = D.crowd_thresholds(panel, train_end=TRAIN_END)
    thr_abs = D.abs_threshold(panel, train_end=TRAIN_END)

    clf_base = pd.read_csv(RESULTS / "clf_main.csv")
    clf_base = clf_base[(clf_base["spatial"] == True) & (clf_base["method"] == "LGB-clf[none]") & (clf_base["group"] == "全部")]  # noqa: E712
    lbl_map = {"relative": "相對 P95", "absolute": "絕對門檻", "dual": "雙門檻"}

    clf_rows = []
    for key, name in lbl_map.items():
        r = clf_base[clf_base["label"] == key].iloc[0]
        clf_rows.append({
            "definition": name, "model": "D-baseline", "n_features": 41,
            "AUC": float(r["AUC"]), "AP": float(r["AP"]), "Precision": float(r["Precision"]),
            "Recall": float(r["Recall"]), "F1": float(r["F1"]),
            "thr": float(r["thr"]), "pos_rate": float(r["pos_rate"]),
        })

    replay_scores = {}
    for h in (1, 2):
        print(f"[CLF] building BD total frame h={h}...", flush=True)
        fr = D.total_frame(panel, h=h, spatial=True, train_end=TRAIN_END)
        fr_b = R.add_features(fr.copy(), p2, target="entries", h=h, hist_end=TRAIN_END)
        fr_b = SP.add_relative(fr_b)
        fr_b = add_ewma_state(fr_b)

        fr_b["crowd_thr"] = fr_b["station"].map(thr_rel).astype(float)
        fr_b["label_rel"] = (fr_b["y"] >= fr_b["crowd_thr"]).astype(int)
        fr_b["label_abs"] = (fr_b["y"] >= thr_abs).astype(int)
        fr_b["label_dual"] = ((fr_b["label_rel"] == 1) & (fr_b["label_abs"] == 1)).astype(int)

        tr, va, te = D.split(fr_b)
        drop_meta = {"ts", "ts_target", "y", "scale", "crowd_thr", "label_rel", "label_abs", "label_dual", "n_points"}
        cols_bd = [c for c in fr_b.columns if c not in drop_meta]

        m_rel = D.fit_clf(tr, va, cols_bd, label="label_rel", mode="none")
        for part, d_sub in (("valid", va), ("test", te)):
            s = d_sub[["station", "ts_target"]].copy()
            s["label"] = d_sub["label_rel"].to_numpy()
            s[f"p{h}"] = D.pred_clf(m_rel, d_sub, cols_bd)
            if h == 1:
                s["routine"] = (d_sub["hist_avg"] >= d_sub["crowd_thr"]).astype(int).to_numpy()
            replay_scores[(part, h)] = s

        if h == 1:
            for lbl_col, lbl_name in (
                ("label_rel", "相對 P95"),
                ("label_abs", "絕對門檻"),
                ("label_dual", "雙門檻"),
            ):
                m = m_rel if lbl_col == "label_rel" else D.fit_clf(tr, va, cols_bd, label=lbl_col, mode="none")
                pv = D.pred_clf(m, va, cols_bd)
                pt = D.pred_clf(m, te, cols_bd)
                t_star = pick_threshold(va[lbl_col], pv, 0.7)
                met = clf_metrics(te[lbl_col], pt, t_star)
                clf_rows.append({"definition": lbl_name, "model": "BD-classifier", "n_features": len(cols_bd), **met})
                print(f"   [{lbl_name}] BD-classifier  AP={met['AP']:.3f} "
                      f"P={met['Precision']:.3f} R={met['Recall']:.3f} F1={met['F1']:.3f}", flush=True)

    # Event-level replay backtest (2026-09, cost ratio 10:1)
    bt_base = pd.read_csv(RESULTS / "clf_backtest.csv")
    b0 = bt_base[(bt_base["period"] == "2026-09") & (bt_base["policy"] == "min cost 10:1 (valid)")].iloc[0]
    bt_rows = [{
        "model": "D-baseline", "tau_star": float(b0["tau1"]),
        "n_events": int(b0["n_events"]), "prewarn_rate": float(b0["prewarn_rate"]),
        "mean_lead_h": float(b0["mean_lead_h"]), "missed_events": int(b0["missed_events"]),
        "fa_per_station_day": float(b0["fa_per_station_day"]),
        "n_nonroutine": int(b0["n_nonroutine"]), "prewarn_nonroutine": float(b0["prewarn_nonroutine"]),
    }]

    va_df = replay_scores[("valid", 1)].merge(
        replay_scores[("valid", 2)][["station", "ts_target", "p2"]],
        on=["station", "ts_target"], how="inner",
    ).sort_values(["station", "ts_target"]).reset_index(drop=True)
    te_df = replay_scores[("test", 1)].merge(
        replay_scores[("test", 2)][["station", "ts_target", "p2"]],
        on=["station", "ts_target"], how="inner",
    ).sort_values(["station", "ts_target"]).reset_index(drop=True)

    ev_va, ev_te = AB.events_of(va_df), AB.events_of(te_df)
    best_tau, best_cost = 0.2, float("inf")
    for tau in AB.TAUS:
        r_va = AB.evaluate(va_df, tau, ev=ev_va)
        c = 10 * r_va["missed_events"] + r_va["false_alarm_hours"]
        if c < best_cost:
            best_cost, best_tau = c, float(tau)
    r_te = AB.evaluate(te_df, best_tau, ev=ev_te)
    bt_rows.append({"model": "BD-classifier", "tau_star": best_tau, **r_te})
    print(f"   [REPLAY 10:1] BD-classifier  tau={best_tau} prewarn={r_te['prewarn_rate']:.4f} "
          f"nonroutine={r_te['prewarn_nonroutine']:.4f} fa/st/d={r_te['fa_per_station_day']:.4f}", flush=True)

    clf_df = pd.DataFrame(clf_rows).sort_values(["definition", "model"]).reset_index(drop=True)
    return clf_df, pd.DataFrame(bt_rows)


def plot_ablation(reg_df: pd.DataFrame):
    sub = reg_df[reg_df["model"].isin(["LightGBM-B", "LightGBM-BD"])].copy()
    sub["label"] = sub["target"].map({"entries": "進站", "exits": "出站"}) + " t+" + sub["horizon"].astype(str)
    labels = ["進站 t+1", "出站 t+1", "進站 t+2", "出站 t+2"]
    models = ["LightGBM-B", "LightGBM-BD"]
    colors = ["#6baed6", "#08519c"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    x = np.arange(len(labels))
    w = 0.34

    for ax, col, title in (
        (axes[0], "MAE", "整體 MAE 比較（越低越好）"),
        (axes[1], "rain_MAE", "雨天 MAE 比較（越低越好）"),
    ):
        for i, (m, c) in enumerate(zip(models, colors)):
            vals = [sub[(sub["label"] == lb) & (sub["model"] == m)][col].values[0] for lb in labels]
            bars = ax.bar(x + (i - 0.5) * w, vals, width=w, label=m, color=c)
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("人次 / 小時")
        ax.set_title(title)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES / "bd_ablation.png", dpi=150)
    plt.close(fig)


def main():
    panel = load_panel()
    reg_df = run_regression_ablation(panel)
    clf_df, bt_df = run_crowd_ablation(panel)

    reg_df.to_csv(RESULTS / "bd_ablation.csv", index=False)
    clf_df.to_csv(RESULTS / "bd_clf_ablation.csv", index=False)
    bt_df.to_csv(RESULTS / "bd_replay_ablation.csv", index=False)
    plot_ablation(reg_df)

    md = [
        "# 工作流 G：LightGBM-BD（合併 B + D 特徵）消融實驗（測試集 2026-09）\n",
        "## 1. 迴歸主實驗（t+1 / t+2 進出站）\n",
        "註：LightGBM-B / BD 採用 `y/scale` 搭配 `weight=scale`，在 L2 損失下等價於以 $1/s_i$ 變異數倒數加權（防止大站主導分裂）；表末附上 `w=scale^2`（嚴格原尺度 L2）與 `EWMA` 作為對照。\n",
        R.md_table(reg_df[["target", "horizon", "model", "n_features", "MAE", "RMSE", "peak_MAE", "rain_MAE", "dry_MAE"]], "{:.2f}"),
        "\n## 2. 擁擠預警分類（t+1，驗證集 Recall ≥ 0.7 選定門檻）\n",
        R.md_table(clf_df[["definition", "model", "n_features", "AUC", "AP", "Precision", "Recall", "F1"]], "{:.3f}"),
        "\n## 3. 事件級預警回放回測（2026-09，漏報:誤報成本比 10:1）\n",
        R.md_table(bt_df[["model", "tau_star", "n_events", "prewarn_rate", "mean_lead_h", "missed_events",
                          "fa_per_station_day", "n_nonroutine", "prewarn_nonroutine"]], "{:.4g}"),
    ]
    (RESULTS / "bd_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Done! Saved results/bd_ablation.* and figures/bd_ablation.png", flush=True)


if __name__ == "__main__":
    main()
