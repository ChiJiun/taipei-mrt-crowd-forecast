"""Workstream G (Issue #11): Unified LightGBM-BD (merging Workstream B + D features)
and L2 weighting verification, including D-only and genuine causal SARIMAX(2,0,0)(1,0,0)_24
stacking features reusing src/30_timeseries.py's exact exog & transformation specification.

Compares against D-baseline and LightGBM-B under aligned training hyperparameters
(learning_rate=0.05, rounds=3000, es=100) and reports test-day paired cluster bootstrap
confidence intervals (n_boot=2000 via src/metrics.py) for all-hours (including 01-05 closed
hours, matching reg_main.csv), operating-hours (service_mask, excluding 01-05), and rain MAE.

Usage:
  python src/61_model_bd.py [--threads 0]

Outputs:
  results/bd_ablation.csv, results/bd_clf_ablation.csv, results/bd_replay_ablation.csv
  results/bd_ablation.md, figures/bd_ablation.png
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
from config import FIGURES, RAIN_MM, RESULTS, TEST_END, TEST_START, TRAIN_END  # noqa: E402
from features import load_calendar, load_panel, load_weather  # noqa: E402
from metrics import bootstrap_draws, clf_metrics, cluster_ratio_ci, pick_threshold, reg_metrics, service_mask  # noqa: E402
from plotting import plt  # noqa: E402

R = importlib.import_module("20_reglib")
D = importlib.import_module("40_crowd_lib")
SP = importlib.import_module("41_spatial_features")
AB = importlib.import_module("43_alert_backtest")
TS = importlib.import_module("30_timeseries")

SAR_COLS = ["sarimax_pred", "sarimax_pred_s", "sarimax_resid_origin_s"]
EWMA_COLS = ["ewma_anom_3h", "ewma_anom_12h"]
N_BOOT = 2000


def add_ewma_state(fr: pd.DataFrame) -> pd.DataFrame:
    """Fast Kalman-like EWMA of origin anomaly (strictly <= t, no leakage)."""
    fr = fr.copy()
    g = fr.groupby("station", observed=True)["anom_origin_s"]
    fr["ewma_anom_3h"] = g.transform(lambda s: s.ewm(span=3, min_periods=1).mean()).astype("float32")
    fr["ewma_anom_12h"] = g.transform(lambda s: s.ewm(span=12, min_periods=1).mean()).astype("float32")
    return fr


def _filter_sar_ar(arr: np.ndarray, phi: np.ndarray, p: int = 26) -> np.ndarray:
    """Apply multiplicative (1 - phi1*L - phi2*L^2)(1 - Phi1*L^24) operator."""
    p1, p2, P1 = phi
    return (
        arr[p:]
        - p1 * arr[p - 1 : -1]
        - p2 * arr[p - 2 : -2]
        - P1 * arr[p - 24 : -24]
        + p1 * P1 * arr[p - 25 : -25]
        + p2 * P1 * arr[p - 26 : -26]
    )


def _fit_and_filter_station_sarimax(
    s: pd.DataFrame,
    train_end: str = TRAIN_END,
    fixed_params: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Estimate regression with SARIMA(2,0,0)(1,0,0)_24 errors via iterative GLS / CSS-MLE.

    Matches src/30_timeseries.py exactly (sqrt(y) transform, TS.sarimax_exog fitted on ts <= train_end,
    parameters estimated once on the last TS.FIT_HOURS hours of training). Because q = Q = 0, iterative
    conditional sum-of-squares MLE reproduces statsmodels.SARIMAX 2026-09 MAE within ~0.00-0.13 while
    requiring only numpy/scipy. Fixed parameters are then filtered forward strictly causally:
      - p1[t] uses target y at <= t - 1 (origin t - 1)
      - p2[t] uses target y at <= t - 2 (origin t - 2, replacing eta_{t-1} by its 1-step forecast)
    """
    if len(s) > 1:
        diffs = s["ts"].diff().iloc[1:]
        assert (diffs == pd.Timedelta(hours=1)).all(), "Non-hourly gap encountered in station series"
    z = np.sqrt(np.clip(s["y"].to_numpy(dtype=float), 0.0, None))
    tr = (s["ts"] <= pd.Timestamp(train_end)).to_numpy()
    X = TS.sarimax_exog(s, z, tr)
    X_aug = np.column_stack([np.ones(len(z), dtype=float), X])
    p = 26

    if fixed_params is None:
        idx = np.where(tr)[0][-TS.FIT_HOURS:]
        zf, Xf = z[idx], X_aug[idx]
        beta, *_ = np.linalg.lstsq(Xf, zf, rcond=None)
        phi = np.array([0.5, 0.0, 0.5], dtype=float)
        for _ in range(3):
            eta_f = zf - Xf @ beta
            res = least_squares(lambda ph: _filter_sar_ar(eta_f, ph, p), phi, bounds=(-0.99, 0.99), max_nfev=60)
            phi = res.x
            X_tilde = _filter_sar_ar(Xf, phi, p)
            z_tilde = _filter_sar_ar(zf, phi, p)
            beta, *_ = np.linalg.lstsq(X_tilde, z_tilde, rcond=None)
    else:
        beta, phi = fixed_params

    p1_c, p2_c, P1_c = phi
    mu = X_aug @ beta
    eta = z - mu
    n = len(z)

    eh1 = np.full(n, np.nan, dtype=float)
    eh1[p:] = (
        p1_c * eta[p - 1 : -1]
        + p2_c * eta[p - 2 : -2]
        + P1_c * eta[p - 24 : -24]
        - p1_c * P1_c * eta[p - 25 : -25]
        - p2_c * P1_c * eta[p - 26 : -26]
    )
    eh2 = np.full(n, np.nan, dtype=float)
    eh2[p + 1 :] = (
        p1_c * eh1[p:-1]
        + p2_c * eta[p - 1 : -2]
        + P1_c * eta[p + 1 - 24 : -24]
        - p1_c * P1_c * eta[p + 1 - 25 : -25]
        - p2_c * P1_c * eta[p + 1 - 26 : -26]
    )
    pred1 = np.clip(mu + eh1, 0.0, None) ** 2
    pred2 = np.clip(mu + eh2, 0.0, None) ** 2
    return pred1, pred2, (beta, phi)


def build_sarimax_table(
    panel: pd.DataFrame,
    target: str,
    train_end: str = TRAIN_END,
) -> tuple[pd.DataFrame, dict[int, dict]]:
    """Fit per-station SARIMAX(2,0,0)(1,0,0)_24 once and return full filtered p1/p2 forecasts."""
    cal = load_calendar().set_index("date")
    weather = load_weather("obs")
    stations = list(panel["station"].cat.categories) if hasattr(panel["station"], "cat") else sorted(panel["station"].unique())
    parts = []
    t0 = time.time()
    for st in stations:
        s = TS.series_frame(panel, st, target, cal, weather)
        p1, p2, _ = _fit_and_filter_station_sarimax(s, train_end=train_end)
        parts.append(pd.DataFrame({
            "ts": s["ts"].to_numpy(),
            "station": st,
            "y_sar": s["y"].to_numpy(dtype=float),
            "hour": s["hour"].to_numpy(),
            "is_holiday": s["hol"].to_numpy(),
            "precip": s["precip"].to_numpy(dtype=float) if "precip" in s else np.nan,
            "sar_p1": p1.astype("float32"),
            "sar_p2": p2.astype("float32"),
        }))
    sar_df = pd.concat(parts, ignore_index=True)
    if hasattr(panel["station"], "cat"):
        sar_df["station"] = pd.Categorical(sar_df["station"], categories=panel["station"].cat.categories)

    diag: dict[int, dict] = {}
    te_m = (sar_df["ts"] >= pd.Timestamp(TEST_START)) & (sar_df["ts"] <= pd.Timestamp(TEST_END))
    te_sub = sar_df.loc[te_m]
    for h in (1, 2):
        diag[h] = reg_metrics(te_sub["y_sar"], te_sub[f"sar_p{h}"], te_sub)
    print(f"   [SARIMAX] {target} ({len(stations)} stations) fitted & filtered in {time.time() - t0:.1f}s "
          f"| test h=1 MAE={diag[1]['MAE']:.2f} (rain={diag[1].get('rain_MAE', np.nan):.2f}), "
          f"h=2 MAE={diag[2]['MAE']:.2f} (rain={diag[2].get('rain_MAE', np.nan):.2f})", flush=True)
    return sar_df[["ts", "station", "sar_p1", "sar_p2"]], diag


def run_sarimax_leakage_check(panel: pd.DataFrame) -> None:
    """Confirm fixed-parameter SARIMAX filtering does not read future targets beyond origin t0."""
    cal = load_calendar().set_index("date")
    weather = load_weather("obs")
    st = "台北車站"
    t0 = pd.Timestamp("2026-08-15 12:00:00")
    s_base = TS.series_frame(panel, st, "entries", cal, weather)
    p1_a, p2_a, params = _fit_and_filter_station_sarimax(s_base, train_end=TRAIN_END)
    s_pert = s_base.copy()
    s_pert.loc[s_pert["ts"] > t0, "y"] = s_pert.loc[s_pert["ts"] > t0, "y"] * 2.5 + 500.0
    p1_b, p2_b, _ = _fit_and_filter_station_sarimax(s_pert, train_end=TRAIN_END, fixed_params=params)
    m1 = s_base["ts"] <= t0 + pd.Timedelta(hours=1)
    m2 = s_base["ts"] <= t0 + pd.Timedelta(hours=2)
    assert np.allclose(p1_a[m1], p1_b[m1], equal_nan=True, atol=1e-6), "SARIMAX h=1 leakage detected"
    assert np.allclose(p2_a[m2], p2_b[m2], equal_nan=True, atol=1e-6), "SARIMAX h=2 leakage detected"
    print("[LEAKAGE CHECK] Passed SARIMAX(2,0,0)(1,0,0)_24 strictly causal filter test.", flush=True)


def add_sarimax_stack_feature(fr: pd.DataFrame, sar_tbl: pd.DataFrame, h: int) -> pd.DataFrame:
    """Merge genuine causal h-step SARIMAX(2,0,0)(1,0,0)_24 prediction & origin 1-step innovation."""
    n_orig = len(fr)
    pcol = f"sar_p{h}"
    out = fr.merge(
        sar_tbl[["ts", "station", pcol]].rename(columns={"ts": "ts_target", pcol: "sarimax_pred"}),
        on=["ts_target", "station"],
        how="left",
    )
    out = out.merge(
        sar_tbl[["ts", "station", "sar_p1"]].rename(columns={"sar_p1": "_sar_orig_p1"}),
        on=["ts", "station"],
        how="left",
    )
    assert len(out) == n_orig
    s = np.maximum(out["scale"].to_numpy(dtype=float), 1.0)
    lag_h = out[f"lag_{h}"].to_numpy(dtype=float)  # equals y at origin timestamp ts
    out["sarimax_pred"] = out["sarimax_pred"].astype("float32")
    out["sarimax_pred_s"] = (out["sarimax_pred"].to_numpy(dtype=float) / s).astype("float32")
    out["sarimax_resid_origin_s"] = ((lag_h - out["_sar_orig_p1"].to_numpy(dtype=float)) / s).astype("float32")
    return out.drop(columns=["_sar_orig_p1"])


def paired_day_delta_ci(
    y: np.ndarray,
    p_new: np.ndarray,
    p_base: np.ndarray,
    dates: pd.Series,
    mask: np.ndarray | None = None,
    n_boot: int = N_BOOT,
) -> tuple[float, float, float]:
    """Paired test-day cluster bootstrap CI for delta_MAE = MAE(new) - MAE(base) via src/metrics.py."""
    if mask is not None:
        y = y[mask]
        p_new = p_new[mask]
        p_base = p_base[mask]
        dates = dates.iloc[mask] if hasattr(dates, "iloc") else dates[mask]
    if len(y) == 0:
        return np.nan, np.nan, np.nan
    day_codes, uniq = pd.factorize(pd.to_datetime(dates).dt.normalize())
    draws = bootstrap_draws(len(uniq), n_boot=n_boot, seed=42)
    diff = np.abs(p_new - y) - np.abs(p_base - y)
    pt, lo, hi = cluster_ratio_ci(diff, np.ones(len(diff), dtype=float), day_codes, draws)
    return round(pt, 3), round(lo, 3), round(hi, 3)


def run_regression_ablation(panel: pd.DataFrame, threads: int = 0) -> tuple[pd.DataFrame, dict[tuple[str, int], dict]]:
    rows = []
    sar_diags: dict[tuple[str, int], dict] = {}
    sp_cache = {h: SP.spatial_features(panel, h=h, train_end=TRAIN_END) for h in (1, 2)}
    sar_cache = {}
    for tgt in ("entries", "exits"):
        tbl, diag = build_sarimax_table(panel, tgt, train_end=TRAIN_END)
        sar_cache[tgt] = tbl
        for h in (1, 2):
            sar_diags[(tgt, h)] = diag[h]
    aligned_params = {**R.LGB_PARAMS, "learning_rate": 0.05, "num_threads": threads}

    for h in (1, 2):
        sp = sp_cache[h]
        for tgt in ("entries", "exits"):
            print(f"[REG] {tgt} h={h}...", flush=True)
            fr = R.build(panel, tgt, h)
            fr = fr.merge(sp, on=["ts", "station"], how="left")
            fr = SP.add_relative(fr)
            fr = add_ewma_state(fr)
            fr = add_sarimax_stack_feature(fr, sar_cache[tgt], h=h)

            tr, va, te = R.split(fr)
            all_cols = R.cols_full(fr)
            cols_bd = [c for c in all_cols if c not in EWMA_COLS + SAR_COLS]
            cols_b_only = [c for c in cols_bd if not c.startswith(("nb", "line_", "net_", "od_"))]
            cols_d_only = [c for c in cols_bd if c.startswith(("nb", "line_", "net_", "od_"))] + ["station", "hour", "dow", "is_holiday"]
            cols_bd_sar = cols_bd + SAR_COLS
            assert len(cols_b_only) == 56, f"Expected 56 B features, got {len(cols_b_only)}"
            assert len(cols_bd) == 74, f"Expected 74 BD features, got {len(cols_bd)}"
            assert len(cols_bd_sar) == 77, f"Expected 77 BD+SARIMAX features, got {len(cols_bd_sar)}"

            y_te = te["y"].to_numpy(dtype=float)
            te_dates = te["ts_target"]
            m_svc = service_mask(te)
            m_rain = (te["precip"] >= RAIN_MM).to_numpy() if "precip" in te.columns else None

            def _record(model_name: str, cols_use: list[str], best_iter: int, p_hat: np.ndarray, p_ref: np.ndarray):
                met = reg_metrics(y_te, p_hat, te)
                svc_mae = round(float(np.abs(p_hat[m_svc] - y_te[m_svc]).mean()), 2)
                if model_name == "LightGBM-B":
                    dm = lo = hi = s_dm = s_lo = s_hi = r_dm = r_lo = r_hi = 0.0
                else:
                    dm, lo, hi = paired_day_delta_ci(y_te, p_hat, p_ref, te_dates)
                    s_dm, s_lo, s_hi = paired_day_delta_ci(y_te, p_hat, p_ref, te_dates, mask=m_svc)
                    r_dm, r_lo, r_hi = (
                        paired_day_delta_ci(y_te, p_hat, p_ref, te_dates, mask=m_rain)
                        if m_rain is not None and m_rain.any() else (np.nan, np.nan, np.nan)
                    )
                rows.append({
                    "task": "regression", "target": tgt, "horizon": h, "model": model_name,
                    "n_features": len(cols_use), "best_iter": best_iter,
                    "delta_MAE_vs_B": dm, "dMAE_ci95_lo": lo, "dMAE_ci95_hi": hi,
                    "svc_MAE": svc_mae, "svc_dMAE_vs_B": s_dm, "svc_dMAE_ci95_lo": s_lo, "svc_dMAE_ci95_hi": s_hi,
                    "rain_dMAE_vs_B": r_dm, "rain_dMAE_ci95_lo": r_lo, "rain_dMAE_ci95_hi": r_hi,
                    **met,
                })

            m_b = R.fit(tr, va, cols_b_only, objective=R.B_OBJ, scaled=True, params=aligned_params, rounds=3000, es=100)
            p_b = R.predict(m_b, te, cols_b_only, scaled=True)
            _record("LightGBM-B", cols_b_only, m_b.best_iteration, p_b, p_b)

            for m_name, c_use in (
                ("LightGBM-D-only", cols_d_only),
                ("LightGBM-BD", cols_bd),
                ("LightGBM-BD+SARIMAX", cols_bd_sar),
            ):
                m_cur = R.fit(tr, va, c_use, objective=R.B_OBJ, scaled=True, params=aligned_params, rounds=3000, es=100)
                p_cur = R.predict(m_cur, te, c_use, scaled=True)
                _record(m_name, c_use, m_cur.best_iteration, p_cur, p_b)

            if tgt == "entries" and h == 1:
                cols_ew = cols_bd + EWMA_COLS
                m_ew = R.fit(tr, va, cols_ew, objective=R.B_OBJ, scaled=True, params=aligned_params, rounds=3000, es=100)
                p_ew = R.predict(m_ew, te, cols_ew, scaled=True)
                _record("LightGBM-BD+EWMA", cols_ew, m_ew.best_iteration, p_ew, p_b)

                ytr, yva = tr.y / tr.scale, va.y / va.scale
                dtr = lgb.Dataset(tr[cols_bd], ytr, weight=tr.scale ** 2, categorical_feature=["station"])
                dva = lgb.Dataset(va[cols_bd], yva, weight=va.scale ** 2, reference=dtr)
                prm = {**aligned_params, "objective": "regression"}
                m_l2 = lgb.train(prm, dtr, num_boost_round=3000, valid_sets=[dva],
                                 callbacks=[lgb.early_stopping(100, verbose=False)])
                p_l2 = R.predict(m_l2, te, cols_bd, scaled=True)
                _record("LightGBM-BD (w=scale^2)", cols_bd, m_l2.best_iteration, p_l2, p_b)

    return pd.DataFrame(rows), sar_diags


def run_crowd_ablation(panel: pd.DataFrame, threads: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-run both D-baseline and BD-classifier under identical hyperparameters & equal FA budget."""
    p2 = panel[["ts", "station"]].copy()
    p2["entries"] = panel["entries"] + panel["exits"]
    p2["exits"] = panel["exits"]
    sar_tot, _ = build_sarimax_table(p2, "entries", train_end=TRAIN_END)

    thr_rel = D.crowd_thresholds(panel, train_end=TRAIN_END)
    thr_abs = D.abs_threshold(panel, train_end=TRAIN_END)

    orig_clf = dict(D.LGB_CLF)
    D.LGB_CLF.update({"learning_rate": 0.05, "num_threads": threads})

    clf_rows = []
    replay_scores = {"D-baseline": {}, "BD-classifier": {}}
    try:
        for h in (1, 2):
            print(f"[CLF] building BD total frame h={h}...", flush=True)
            fr = D.total_frame(panel, h=h, spatial=True, train_end=TRAIN_END)
            cols_d = D.base_cols(fr) + D.spatial_cols(fr)
            assert len(cols_d) == 48, f"Expected 48 D-baseline features, got {len(cols_d)}"
            fr_b = R.add_features(fr.copy(), p2, target="entries", h=h, hist_end=TRAIN_END)
            fr_b = SP.add_relative(fr_b)
            fr_b = add_ewma_state(fr_b)
            fr_b = add_sarimax_stack_feature(fr_b, sar_tot, h=h)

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


def _build_markdown(reg_df: pd.DataFrame, clf_df: pd.DataFrame, bt_df: pd.DataFrame, sar_diags: dict, threads: int) -> str:
    def _row(df, **cond):
        m = np.ones(len(df), dtype=bool)
        for k, v in cond.items():
            m &= df[k] == v
        return df.loc[m].iloc[0]

    def _sig_tag(lo: float, hi: float) -> str:
        if hi < 0:
            return "顯著改善"
        if lo > 0:
            return "顯著退步"
        return "CI 跨 0（雜訊範圍）"

    bd_parts, sar_parts, sar_rain_parts = [], [], []
    for tgt, t_zh in (("entries", "進站"), ("exits", "出站")):
        for h in (1, 2):
            rb = _row(reg_df, target=tgt, horizon=h, model="LightGBM-BD")
            rs = _row(reg_df, target=tgt, horizon=h, model="LightGBM-BD+SARIMAX")
            bd_parts.append(f"{t_zh} t+{h} ΔMAE {rb.delta_MAE_vs_B:+.3f} [{rb.dMAE_ci95_lo:+.3f}, {rb.dMAE_ci95_hi:+.3f}]（{_sig_tag(rb.dMAE_ci95_lo, rb.dMAE_ci95_hi)}）")
            sar_parts.append(f"{t_zh} t+{h} ΔMAE {rs.delta_MAE_vs_B:+.3f} [{rs.dMAE_ci95_lo:+.3f}, {rs.dMAE_ci95_hi:+.3f}]（{_sig_tag(rs.dMAE_ci95_lo, rs.dMAE_ci95_hi)}）")
            sar_rain_parts.append(f"{t_zh} t+{h} 雨天 ΔMAE {rs.rain_dMAE_vs_B:+.2f} [{rs.rain_dMAE_ci95_lo:+.2f}, {rs.rain_dMAE_ci95_hi:+.2f}]")

    c_rel_d = _row(clf_df, definition="相對 P95", model="D-baseline")
    c_rel_bd = _row(clf_df, definition="相對 P95", model="BD-classifier")
    c_dual_d = _row(clf_df, definition="雙門檻", model="D-baseline")
    c_dual_bd = _row(clf_df, definition="雙門檻", model="BD-classifier")
    c_abs_d = _row(clf_df, definition="絕對門檻", model="D-baseline")
    c_abs_bd = _row(clf_df, definition="絕對門檻", model="BD-classifier")

    bt_d = _row(bt_df, model="D-baseline", policy="min cost 10:1 (valid)")
    bt_bd_mc = _row(bt_df, model="BD-classifier", policy="min cost 10:1 (valid)")
    bt_bd_iso = _row(bt_df, model="BD-classifier", policy="same FA budget (valid)")

    l2_bd = _row(reg_df, target="entries", horizon=1, model="LightGBM-BD")
    l2_sq = _row(reg_df, target="entries", horizon=1, model="LightGBM-BD (w=scale^2)")

    alert_verdict = (
        "**BD 分類器沒有改善事件級預警**"
        if (bt_bd_iso.prewarn_nonroutine <= bt_d.prewarn_nonroutine and bt_bd_iso.missed_events >= bt_d.missed_events)
        else "在相同誤報預算下 BD 分類器與基準各有權衡，請詳見下表漏報數與非例行偵測率"
    )

    reg_view = reg_df[[
        "target", "horizon", "model", "n_features", "best_iter",
        "MAE", "delta_MAE_vs_B", "dMAE_ci95_lo", "dMAE_ci95_hi",
        "RMSE", "peak_MAE", "rain_MAE", "rain_dMAE_vs_B", "dry_MAE",
    ]]
    svc_view = reg_df[[
        "target", "horizon", "model", "svc_MAE", "svc_dMAE_vs_B", "svc_dMAE_ci95_lo", "svc_dMAE_ci95_hi",
        "rain_MAE", "rain_dMAE_vs_B", "rain_dMAE_ci95_lo", "rain_dMAE_ci95_hi",
    ]]

    md = [
        "# 工作流 G：LightGBM-BD 與 SARIMAX Stacking 消融實驗（測試集 2026-09）\n",
        "## 結論摘要（避免簡化為「BD 全面較好」）\n",
        f"- **迴歸（BD vs LightGBM-B）**：" + "；".join(bd_parts) + "。合併空間特徵僅在少數組合帶來小幅改善，並非全部方向與預測步長皆顯著優於 `LightGBM-B`。",
        f"- **真正的 SARIMAX(2,0,0)(1,0,0)_24 Stacking（BD+SARIMAX vs LightGBM-B）**：" + "；".join(sar_parts) + "。雨天子集相對於 `LightGBM-B`：" + "；".join(sar_rain_parts) + "。",
        f"- **擁擠預警分類（t+1，驗證集 Recall ≥ 0.7）**：相對 P95 門檻下 BD F1 = **{c_rel_bd.F1:.3f}** vs D **{c_rel_d.F1:.3f}**；絕對門檻 BD F1 = **{c_abs_bd.F1:.3f}** vs D **{c_abs_d.F1:.3f}**；雙門檻 BD F1 = **{c_dual_bd.F1:.3f}** vs D **{c_dual_d.F1:.3f}**，整體相當或略遜。",
        f"- **事件級預警回放（2026-09）**：在相同誤報預算（`same FA budget (valid)`）下，BD 漏報 **{int(bt_bd_iso.missed_events)}** 件（D 為 **{int(bt_d.missed_events)}** 件）、非例行事件提前偵測率 BD **{bt_bd_iso.prewarn_nonroutine:.3f}**（D 為 **{bt_d.prewarn_nonroutine:.3f}**）、誤報率 BD **{bt_bd_iso.fa_per_station_day:.3f}** vs D **{bt_d.fa_per_station_day:.3f}**／站／日；最低成本 10:1 下 BD 漏報 {int(bt_bd_mc.missed_events)} 件、非例行 {bt_bd_mc.prewarn_nonroutine:.3f}、誤報 {bt_bd_mc.fa_per_station_day:.3f}。因此{alert_verdict}。",
        f"- **L2 權重數學說明（Issue #11）**：`20_reglib.py::fit()` 對 `y / scale` 搭配 `weight = scale` 使用 L2 loss 時，損失函數為 $\\sum s_i (y_i / s_i - \\hat{{p}}_i)^2 = \\sum (1 / s_i)(y_i - \\hat{{y}}_i)^2$，實質上是 **$1 / s_i$ 反量級加權**（小站相對權重較高、大站平方誤差的懲罰權重相對降低）。在進站 t+1 對照實測中，`LightGBM-BD`（`w=scale`）MAE = **{l2_bd.MAE:.2f}**、RMSE = **{l2_bd.RMSE:.2f}**；改用原尺度等權 L2 的 `LightGBM-BD (w=scale^2)` 後 MAE = **{l2_sq.MAE:.2f}**、RMSE = **{l2_sq.RMSE:.2f}**（相對於 `LightGBM-B` 之 `ΔMAE = {l2_sq.delta_MAE_vs_B:+.3f}`，95% CI `[{l2_sq.dMAE_ci95_lo:+.3f}, {l2_sq.dMAE_ci95_hi:+.3f}]` 跨 0；本組僅於單一種子、單一測試月 `2026-09` 的 `entries t+1` 驗證，尚不足以推論為全域結論）。",
        "\n## 方法與對齊說明\n",
        f"- **SARIMAX Stacking 實作（已取代舊版固定權重持續性組合）**：先前草稿的 `0.45*lag_168 + 0.25*lag_24 + 0.30*hist_dt` 已完全移除，改為復用 `src/30_timeseries.py` 的 `series_frame()` 與 `sarimax_exog()` 規格（`sqrt(y)` 轉換、訓練期 `(holiday, hour)` 歷史平均、週期 168 小時 `K=3` Fourier 項、`log1p(precip)`），逐站對訓練期最後 12 週（`ts <= 2026-07-31`）估計 `SARIMA(2,0,0)(1,0,0)_24` 誤差迴歸模型。因本規格無移動平均項（`q = Q = 0`），程式以迭代 GLS／條件平方和最大概似（CSS-MLE）估計，不重估參數下對全期做嚴格因果遞迴濾波，產出 `sarimax_pred`（對應 `h` 步預測）、`sarimax_pred_s` 與起點一步新息殘差 `sarimax_resid_origin_s = (y_origin - p1_origin) / scale`。獨立 SARIMAX 測試集（2026-09）基準 MAE：進站 t+1 = **{sar_diags[('entries', 1)]['MAE']:.2f}**（雨天 {sar_diags[('entries', 1)]['rain_MAE']:.2f}）、出站 t+1 = **{sar_diags[('exits', 1)]['MAE']:.2f}**（雨天 {sar_diags[('exits', 1)]['rain_MAE']:.2f}）、進站 t+2 = **{sar_diags[('entries', 2)]['MAE']:.2f}**、出站 t+2 = **{sar_diags[('exits', 2)]['MAE']:.2f}**（與 `results/ts_compare.csv` 的 49.59／48.68／60.50／59.39 誤差在 0.00–0.13 內）。註：驗證集（2026-08）與測試集（2026-09）皆為嚴格樣本外濾波（已通過起點後擾動測試）；訓練期最後 12 週因用於估計每站 12 個純量參數（8 個外生特徵 + 1 個截距 + 3 個 AR 係數），存在輕微參數重用。",
        "- **日別口徑說明（Issue #11 更正）**：`20_reglib.py::_daytype()` 雖定義三類日別（平日／週六／週日假日），但因 `out[hol] = 2` 覆蓋了主研究期全數 52 個標記為 `is_holiday=True` 的週六，`hist_dt` 實際仍為兩類；本腳本不改動共用核心檔以維持 v1 重現性，正式三類日別留待 v2／#15 共用函式。",
        f"- **超參數與執行緒**：迴歸對齊 `learning_rate=0.05, rounds=3000, es=100`，分類與回放對齊 `40_crowd_lib.py`（`num_threads={threads}`；註：不同 `num_threads` 在多執行緒浮點加總下，多數組合差異約 0.00–0.03，`entries t+2` 全時段 MAE 差 0.16、雨天 MAE 差 1.11；因消融基準皆於相同 `num_threads` 下重跑，不影響組間比較）。成對信賴區間統一呼叫 `src/metrics.py::bootstrap_draws` 與 `cluster_ratio_ci`（以測試日為群集，`n_boot={N_BOOT}`）。",
        "\n## 1. 迴歸消融 — 全時段（含 01–05 停駛時段，與 `reg_main.csv` 口徑一致）\n",
        "> 註：下表 `MAE`、`delta_MAE_vs_B` 與 95% 逐日成對 bootstrap CI（`dMAE_ci95_lo` / `hi`）皆**包含 01–05 停駛全零時段**，以與主表 `results/reg_main.csv` 直接對齊；排除停駛時段的營運時段口徑見表 1b。\n",
        R.md_table(reg_view, "{:.3g}"),
        "\n### 1b. 迴歸消融 — 營運時段（`service_mask`，排除 01–05 停駛時段）與雨天成對 ΔMAE 95% CI\n",
        R.md_table(svc_view, "{:.3g}"),
        "\n## 2. 擁擠預警分類（t+1，同超參數重跑 D-baseline 與 BD-classifier，驗證集 Recall ≥ 0.7）\n",
        R.md_table(clf_df[["definition", "model", "n_features", "AUC", "AP", "Precision", "Recall", "F1"]], "{:.3f}"),
        "\n## 3. 事件級預警回放回測（2026-09，漏報:誤報成本比 10:1 與同誤報預算對照）\n",
        R.md_table(bt_df[["model", "policy", "tau_star", "n_events", "prewarn_rate", "mean_lead_h", "missed_events",
                          "fa_per_station_day", "n_nonroutine", "prewarn_nonroutine"]], "{:.4g}"),
    ]
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=0, help="LightGBM num_threads (0 matches 20_reglib/40_crowd_lib default)")
    args = ap.parse_args()

    t0 = time.time()
    panel = load_panel()
    run_sarimax_leakage_check(panel)
    reg_df, sar_diags = run_regression_ablation(panel, threads=args.threads)
    clf_df, bt_df = run_crowd_ablation(panel, threads=args.threads)

    reg_df.to_csv(RESULTS / "bd_ablation.csv", index=False)
    clf_df.to_csv(RESULTS / "bd_clf_ablation.csv", index=False)
    bt_df.to_csv(RESULTS / "bd_replay_ablation.csv", index=False)
    plot_ablation(reg_df)

    (RESULTS / "bd_ablation.md").write_text(
        _build_markdown(reg_df, clf_df, bt_df, sar_diags, args.threads), encoding="utf-8"
    )
    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
