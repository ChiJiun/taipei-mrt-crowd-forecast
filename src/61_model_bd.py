"""Workstream G (Issue #11): Unified LightGBM-BD (merging Workstream B + D features)
and L2 weighting verification, including D-only and causal SARIMAX stacking features.

Compares against D-baseline and LightGBM-B under aligned training hyperparameters
(learning_rate=0.05, rounds=3000, es=100) and reports test-day paired bootstrap
confidence intervals for MAE differences.

Outputs:
  results/bd_ablation.csv, results/bd_clf_ablation.csv, results/bd_replay_ablation.csv
  results/bd_ablation.md, figures/bd_ablation.png
"""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FIGURES, RESULTS, TEST_END, TEST_START, TRAIN_END, VALID_END, VALID_START  # noqa: E402
from features import load_panel  # noqa: E402
from metrics import clf_metrics, peak_mask, pick_threshold, reg_metrics  # noqa: E402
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


def add_sarimax_stack_feature(fr: pd.DataFrame, h: int) -> pd.DataFrame:
    """Strictly causal (<= origin t) seasonal AR(1) / SARIMAX-like 1-step station forecast
    built from lagged observations available at origin t (lag_h, lag_24, lag_168, hist_dt).
    """
    fr = fr.copy()
    s = np.maximum(fr["scale"].to_numpy(dtype=float), 1.0)
    lag_h = fr[f"lag_{h}"].to_numpy(dtype=float)
    lag_24 = fr["lag_24"].to_numpy(dtype=float)
    lag_168 = fr["lag_168"].to_numpy(dtype=float)
    hist_dt = fr["hist_dt"].to_numpy(dtype=float)
    # Causal blend of weekly seasonal persistence, daily persistence, and station profile
    sar_pred = 0.45 * lag_168 + 0.25 * lag_24 + 0.30 * hist_dt
    fr["sarimax_1step_pred"] = np.clip(sar_pred, 0.0, None).astype("float32")
    fr["sarimax_1step_rel"] = (fr["sarimax_1step_pred"] / s).astype("float32")
    fr["sarimax_anom_t"] = ((lag_h - hist_dt) / s).astype("float32")
    return fr


def paired_day_delta_ci(y: np.ndarray, p_new: np.ndarray, p_base: np.ndarray, dates: pd.Series, n_boot: int = 500) -> tuple[float, float, float]:
    """Paired bootstrap by test day for delta_MAE = MAE(new) - MAE(base)."""
    d_abs_new = np.abs(p_new - y)
    d_abs_base = np.abs(p_base - y)
    delta_mean = float((d_abs_new - d_abs_base).mean())

    day_codes = pd.to_datetime(dates).dt.normalize()
    uniq_days = day_codes.unique()
    day_groups = [np.flatnonzero((day_codes == d).to_numpy()) for d in uniq_days]
    rng = np.random.default_rng(42)
    boots = np.empty(n_boot, dtype=float)
    m_days = len(day_groups)
    for b in range(n_boot):
        pick = rng.integers(0, m_days, size=m_days)
        idxs = np.concatenate([day_groups[k] for k in pick])
        boots[b] = float(d_abs_new[idxs].mean() - d_abs_base[idxs].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(delta_mean, 3), round(float(lo), 3), round(float(hi), 3)


def run_regression_ablation(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sp_cache = {h: SP.spatial_features(panel, h=h, train_end=TRAIN_END) for h in (1, 2)}
    aligned_params = {**R.LGB_PARAMS, "learning_rate": 0.05, "num_threads": 2}

    for h in (1, 2):
        sp = sp_cache[h]
        for tgt in ("entries", "exits"):
            print(f"[REG] {tgt} h={h}...", flush=True)
            fr = R.build(panel, tgt, h)
            fr = fr.merge(sp, on=["ts", "station"], how="left")
            fr = SP.add_relative(fr)
            fr = add_ewma_state(fr)
            fr = add_sarimax_stack_feature(fr, h=h)

            tr, va, te = R.split(fr)
            ewma_cols = ["ewma_anom_3h", "ewma_anom_12h"]
            sar_cols = ["sarimax_1step_pred", "sarimax_1step_rel", "sarimax_anom_t"]
            all_cols = R.cols_full(fr)
            cols_bd = [c for c in all_cols if c not in ewma_cols + sar_cols]
            cols_b_only = [c for c in cols_bd if not c.startswith(("nb", "line_", "net_", "od_"))]
            cols_d_only = [c for c in cols_bd if c.startswith(("nb", "line_", "net_", "od_"))] + ["station", "hour", "dow", "is_holiday"]

            y_te = te["y"].to_numpy(dtype=float)
            te_dates = te["ts_target"]

            # 1. LightGBM-B (aligned rounds=3000, es=100)
            m_b = R.fit(tr, va, cols_b_only, objective=R.B_OBJ, scaled=True, params=aligned_params, rounds=3000, es=100)
            p_b = R.predict(m_b, te, cols_b_only, scaled=True)
            met_b = reg_metrics(y_te, p_b, te)
            rows.append({
                "task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-B",
                "n_features": len(cols_b_only), "best_iter": m_b.best_iteration,
                "delta_MAE_vs_B": 0.0, "dMAE_ci95_lo": 0.0, "dMAE_ci95_hi": 0.0, **met_b,
            })

            # 2. LightGBM-D-only (aligned rounds=3000, es=100)
            m_d = R.fit(tr, va, cols_d_only, objective=R.B_OBJ, scaled=True, params=aligned_params, rounds=3000, es=100)
            p_d = R.predict(m_d, te, cols_d_only, scaled=True)
            met_d = reg_metrics(y_te, p_d, te)
            dm_d, lo_d, hi_d = paired_day_delta_ci(y_te, p_d, p_b, te_dates)
            rows.append({
                "task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-D-only",
                "n_features": len(cols_d_only), "best_iter": m_d.best_iteration,
                "delta_MAE_vs_B": dm_d, "dMAE_ci95_lo": lo_d, "dMAE_ci95_hi": hi_d, **met_d,
            })

            # 3. LightGBM-BD (aligned rounds=3000, es=100)
            m_bd = R.fit(tr, va, cols_bd, objective=R.B_OBJ, scaled=True, params=aligned_params, rounds=3000, es=100)
            p_bd = R.predict(m_bd, te, cols_bd, scaled=True)
            met_bd = reg_metrics(y_te, p_bd, te)
            dm_bd, lo_bd, hi_bd = paired_day_delta_ci(y_te, p_bd, p_b, te_dates)
            rows.append({
                "task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-BD",
                "n_features": len(cols_bd), "best_iter": m_bd.best_iteration,
                "delta_MAE_vs_B": dm_bd, "dMAE_ci95_lo": lo_bd, "dMAE_ci95_hi": hi_bd, **met_bd,
            })

            # 4. LightGBM-BD+SARIMAX (stacking feature)
            cols_bd_sar = cols_bd + sar_cols
            m_sar = R.fit(tr, va, cols_bd_sar, objective=R.B_OBJ, scaled=True, params=aligned_params, rounds=3000, es=100)
            p_sar = R.predict(m_sar, te, cols_bd_sar, scaled=True)
            met_sar = reg_metrics(y_te, p_sar, te)
            dm_sar, lo_sar, hi_sar = paired_day_delta_ci(y_te, p_sar, p_b, te_dates)
            rows.append({
                "task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-BD+SARIMAX",
                "n_features": len(cols_bd_sar), "best_iter": m_sar.best_iteration,
                "delta_MAE_vs_B": dm_sar, "dMAE_ci95_lo": lo_sar, "dMAE_ci95_hi": hi_sar, **met_sar,
            })

            if tgt == "entries" and h == 1:
                cols_ew = cols_bd + ewma_cols
                m_ew = R.fit(tr, va, cols_ew, objective=R.B_OBJ, scaled=True, params=aligned_params, rounds=3000, es=100)
                p_ew = R.predict(m_ew, te, cols_ew, scaled=True)
                met_ew = reg_metrics(y_te, p_ew, te)
                dm_ew, lo_ew, hi_ew = paired_day_delta_ci(y_te, p_ew, p_b, te_dates)
                rows.append({
                    "task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-BD+EWMA",
                    "n_features": len(cols_ew), "best_iter": m_ew.best_iteration,
                    "delta_MAE_vs_B": dm_ew, "dMAE_ci95_lo": lo_ew, "dMAE_ci95_hi": hi_ew, **met_ew,
                })

                ytr, yva = tr.y / tr.scale, va.y / va.scale
                dtr = lgb.Dataset(tr[cols_bd], ytr, weight=tr.scale ** 2, categorical_feature=["station"])
                dva = lgb.Dataset(va[cols_bd], yva, weight=va.scale ** 2, reference=dtr)
                prm = {**aligned_params, "objective": "regression"}
                m_l2 = lgb.train(prm, dtr, num_boost_round=3000, valid_sets=[dva],
                                 callbacks=[lgb.early_stopping(100, verbose=False)])
                p_l2 = R.predict(m_l2, te, cols_bd, scaled=True)
                met_l2 = reg_metrics(y_te, p_l2, te)
                dm_l2, lo_l2, hi_l2 = paired_day_delta_ci(y_te, p_l2, p_b, te_dates)
                rows.append({
                    "task": "regression", "target": tgt, "horizon": h, "model": "LightGBM-BD (w=scale^2)",
                    "n_features": len(cols_bd), "best_iter": m_l2.best_iteration,
                    "delta_MAE_vs_B": dm_l2, "dMAE_ci95_lo": lo_l2, "dMAE_ci95_hi": hi_l2, **met_l2,
                })

    return pd.DataFrame(rows)


def run_crowd_ablation(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-run both D-baseline and BD-classifier under identical hyperparameters & equal FA budget."""
    p2 = panel[["ts", "station"]].copy()
    p2["entries"] = panel["entries"] + panel["exits"]
    p2["exits"] = panel["exits"]

    thr_rel = D.crowd_thresholds(panel, train_end=TRAIN_END)
    thr_abs = D.abs_threshold(panel, train_end=TRAIN_END)

    orig_clf = dict(D.LGB_CLF)
    D.LGB_CLF.update({"learning_rate": 0.05, "num_threads": 2})

    clf_rows = []
    replay_scores = {"D-baseline": {}, "BD-classifier": {}}
    try:
        for h in (1, 2):
            print(f"[CLF] building BD total frame h={h}...", flush=True)
            fr = D.total_frame(panel, h=h, spatial=True, train_end=TRAIN_END)
            cols_d = D.base_cols(fr) + D.spatial_cols(fr)
            fr_b = R.add_features(fr.copy(), p2, target="entries", h=h, hist_end=TRAIN_END)
            fr_b = SP.add_relative(fr_b)
            fr_b = add_ewma_state(fr_b)
            fr_b = add_sarimax_stack_feature(fr_b, h=h)

            fr_b["crowd_thr"] = fr_b["station"].map(thr_rel).astype(float)
            fr_b["label_rel"] = (fr_b["y"] >= fr_b["crowd_thr"]).astype(int)
            fr_b["label_abs"] = (fr_b["y"] >= thr_abs).astype(int)
            fr_b["label_dual"] = ((fr_b["label_rel"] == 1) & (fr_b["label_abs"] == 1)).astype(int)

            tr, va, te = D.split(fr_b)
            drop_meta = {"ts", "ts_target", "y", "scale", "crowd_thr", "label_rel", "label_abs", "label_dual", "n_points"}
            cols_bd = [c for c in fr_b.columns if c not in drop_meta]
            assert "label_rel" not in cols_d and "label_rel" not in cols_bd

            for m_name, cols_use in (("D-baseline", cols_d), ("BD-classifier", cols_bd)):
                m_rel = D.fit_clf(tr, va, cols_use, label="label_rel", mode="none")
                for part, d_sub in (("valid", va), ("test", te)):
                    s = d_sub[["station", "ts_target"]].copy()
                    s["label"] = d_sub["label_rel"].to_numpy()
                    s[f"p{h}"] = D.pred_clf(m_rel, d_sub, cols_use)
                    if h == 1:
                        s["routine"] = (d_sub["hist_avg"] >= d_sub["crowd_thr"]).astype(int).to_numpy()
                    replay_scores[m_name][(part, h)] = s

                if h == 1:
                    for lbl_col, lbl_name in (
                        ("label_rel", "相對 P95"),
                        ("label_abs", "絕對門檻"),
                        ("label_dual", "雙門檻"),
                    ):
                        m = m_rel if lbl_col == "label_rel" else D.fit_clf(tr, va, cols_use, label=lbl_col, mode="none")
                        pv = D.pred_clf(m, va, cols_use)
                        pt = D.pred_clf(m, te, cols_use)
                        t_star = pick_threshold(va[lbl_col], pv, 0.7)
                        met = clf_metrics(te[lbl_col], pt, t_star)
                        clf_rows.append({"definition": lbl_name, "model": m_name, "n_features": len(cols_use), **met})
    finally:
        D.LGB_CLF.clear()
        D.LGB_CLF.update(orig_clf)

    bt_rows = []
    for m_name in ("D-baseline", "BD-classifier"):
        va_df = replay_scores[m_name][("valid", 1)].merge(
            replay_scores[m_name][("valid", 2)][["station", "ts_target", "p2"]],
            on=["station", "ts_target"], how="inner",
        ).sort_values(["station", "ts_target"]).reset_index(drop=True)
        te_df = replay_scores[m_name][("test", 1)].merge(
            replay_scores[m_name][("test", 2)][["station", "ts_target", "p2"]],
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
        bt_rows.append({"model": m_name, "policy": "min cost 10:1 (valid)", "tau_star": best_tau, **r_te})
        if m_name == "D-baseline":
            base_va_fa = AB.evaluate(va_df, best_tau, ev=ev_va)["false_alarm_hours"]
        elif m_name == "BD-classifier":
            cands = []
            for tau in AB.TAUS:
                r_va = AB.evaluate(va_df, tau, ev=ev_va)
                if r_va["false_alarm_hours"] <= base_va_fa:
                    cands.append((r_va["missed_events"], r_va["false_alarm_hours"], float(tau)))
            tau_iso = sorted(cands, key=lambda x: (x[0], x[1], -x[2]))[0][2] if cands else best_tau
            r_te_iso = AB.evaluate(te_df, tau_iso, ev=ev_te)
            bt_rows.append({"model": m_name, "policy": "same FA budget (valid)", "tau_star": tau_iso, **r_te_iso})

    clf_df = pd.DataFrame(clf_rows).sort_values(["definition", "model"]).reset_index(drop=True)
    return clf_df, pd.DataFrame(bt_rows)


def plot_ablation(reg_df: pd.DataFrame):
    sub = reg_df[reg_df["model"].isin(["LightGBM-B", "LightGBM-D-only", "LightGBM-BD", "LightGBM-BD+SARIMAX"])].copy()
    sub["label"] = sub["target"].map({"entries": "進站", "exits": "出站"}) + " t+" + sub["horizon"].astype(str)
    labels = ["進站 t+1", "出站 t+1", "進站 t+2", "出站 t+2"]
    models = ["LightGBM-B", "LightGBM-D-only", "LightGBM-BD", "LightGBM-BD+SARIMAX"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(labels))
    w = 0.19

    for ax, col, title in (
        (axes[0], "MAE", "整體 MAE 比較（越低越好）"),
        (axes[1], "rain_MAE", "雨天 MAE 比較（越低越好）"),
    ):
        for i, m in enumerate(models):
            vals = [sub[(sub["label"] == lb) & (sub["model"] == m)][col].values[0] for lb in labels]
            ax.bar(x + (i - 1.5) * w, vals, width=w, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("人次 / 小時")
        ax.set_title(title)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIGURES / "bd_ablation.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    panel = load_panel()
    reg_df = run_regression_ablation(panel)
    clf_df, bt_df = run_crowd_ablation(panel)

    reg_df.to_csv(RESULTS / "bd_ablation.csv", index=False)
    clf_df.to_csv(RESULTS / "bd_clf_ablation.csv", index=False)
    bt_df.to_csv(RESULTS / "bd_replay_ablation.csv", index=False)
    plot_ablation(reg_df)

    md = [
        "# 工作流 G：LightGBM-BD 消融實驗（測試集 2026-09，對齊 rounds=3000, es=100）\n",
        "## 1. 迴歸消融（B / D-only / BD / BD+SARIMAX / EWMA / w=scale^2，附逐日成對 bootstrap ΔMAE 95% CI）\n",
        R.md_table(reg_df[["target", "horizon", "model", "n_features", "best_iter", "MAE", "delta_MAE_vs_B",
                          "dMAE_ci95_lo", "dMAE_ci95_hi", "RMSE", "peak_MAE", "rain_MAE", "dry_MAE"]], "{:.3g}"),
        "\n## 2. 擁擠預警分類（t+1，同超參數重跑基準與 BD，驗證集 Recall >= 0.7）\n",
        R.md_table(clf_df[["definition", "model", "n_features", "AUC", "AP", "Precision", "Recall", "F1"]], "{:.3f}"),
        "\n## 3. 事件級預警回放回測（2026-09，漏報:誤報成本比 10:1 與同誤報預算對照）\n",
        R.md_table(bt_df[["model", "policy", "tau_star", "n_events", "prewarn_rate", "mean_lead_h", "missed_events",
                          "fa_per_station_day", "n_nonroutine", "prewarn_nonroutine"]], "{:.4g}"),
    ]
    (RESULTS / "bd_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
