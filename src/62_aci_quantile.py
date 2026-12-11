"""Workstream H (Issue #12): Adaptive Conformal Inference (ACI) & Rolling Group-wise CQR
for quantile prediction intervals (P10 / P50 / P90).

Reuses src/20_quantile.py (aligned hyperparameters: learning_rate=0.1, rounds=2000, es=50)
and src/20_reglib.py without modifying shared files. Evaluates on the 2026-09 test set
(all, weekday peak, off-peak, observed rain, school opening week 2026-09-01..07 & its peak)
plus multi-month rolling-origin periods (2026-01, 2026-04, 2026-06, 2026-07 on panel_hist):
  - raw: uncalibrated LightGBM P10-P90
  - CQR-靜態分組: static group-wise (weekday peak vs other) CQR calibrated on validation month
  - CQR-滾動14d分組 / CQR-滾動28d分組: rolling-window group-wise CQR using realized targets (<= t)
  - ACI-分組(γ=0.02 / 0.05): Adaptive Conformal Inference updating alpha_t ONCE per
    (target_hour, group) using mean station miss rate of the actually issued intervals
  - Forecast-rain stratified variants (peak/other × weather_forecast_hourly precip >= RAIN_MM,
    avoiding future observed rainfall leakage during group assignment)

Reports day-block cluster bootstrap 95% CIs (n_boot=2000 via src/metrics.py) for both coverage
and paired coverage delta vs CQR-靜態分組, plus explicit width cost (absolute and %).

Usage:
  python src/62_aci_quantile.py [--threads 0] [--quick]

Outputs:
  results/aci_quantile.csv
  results/aci_quantile_multimonth.csv
  results/aci_quantile.md
  figures/aci_interval_compare.png      (Taipei Main Station 2026-09-01..07 entries & exits t+1)
  figures/aci_alpha_trajectory.png      (ACI hourly alpha_t diagnostic trajectories)
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FIGURES, RAIN_MM, RESULTS  # noqa: E402
from features import load_panel, load_weather  # noqa: E402
from metrics import bootstrap_draws, cluster_ratio_ci, peak_mask  # noqa: E402
from plotting import plt  # noqa: E402

R = importlib.import_module("20_reglib")
Q = importlib.import_module("20_quantile")
AB = importlib.import_module("43_alert_backtest")

QS = Q.QS
NOMINAL = Q.NOMINAL
ALPHA_TARGET = 1.0 - NOMINAL
N_BOOT = 2000
MIN_GROUP_SAMPLES = 240  # ~2 full-network station-hours before backing off to parent group
RAIN_PARENT_MAP = {
    "peak_rain": "peak",
    "peak_dry": "peak",
    "other_rain": "other",
    "other_dry": "other",
}
MULTI_MONTHS = ["2026-01", "2026-04", "2026-06", "2026-07"]
FIRST_WEEK_START = pd.Timestamp("2026-09-01 00:00:00")
FIRST_WEEK_END = pd.Timestamp("2026-09-07 23:00:00")
CACHE_DIR = Path("/tmp/aci_pred_cache")


def _forecast_rain_flags(frame: pd.DataFrame, wf: pd.DataFrame | None) -> np.ndarray:
    """Boolean array (precip_forecast >= RAIN_MM) aligned to frame['ts_target'] (no obs leakage)."""
    if wf is None or "precip" not in wf.columns:
        return np.zeros(len(frame), dtype=bool)
    fmap = wf.set_index("ts")["precip"]
    pf = pd.to_datetime(frame["ts_target"]).map(fmap).fillna(0.0).to_numpy(dtype=float)
    return pf >= RAIN_MM


def _group_labels(frame: pd.DataFrame, rain_fc: np.ndarray | None = None) -> np.ndarray:
    """Assign calibration group string per row (2-group peak/other or 4-group with forecast rain)."""
    pk = peak_mask(frame)
    if rain_fc is None:
        return np.where(pk, "peak", "other")
    return np.where(
        pk,
        np.where(rain_fc, "peak_rain", "peak_dry"),
        np.where(rain_fc, "other_rain", "other_dry"),
    )


def _apply_cqr_offset(
    lo_raw: np.ndarray,
    hi_raw: np.ndarray,
    scale: np.ndarray,
    off: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply scaled conformal offset and enforce non-negative, non-crossing intervals (midpoint collapse)."""
    lo = lo_raw - off * scale
    hi = hi_raw + off * scale
    crossed = lo > hi
    if np.any(crossed):
        mid = 0.5 * (lo + hi)
        lo = np.where(crossed, mid, lo)
        hi = np.where(crossed, mid, hi)
    lo = np.clip(lo, 0.0, None)
    hi = np.maximum(np.clip(hi, 0.0, None), lo)
    return lo, hi


def apply_static_group_cqr(
    y_val: np.ndarray,
    s_val: np.ndarray,
    Pv_lo: np.ndarray,
    Pv_hi: np.ndarray,
    g_val: np.ndarray,
    Pt_lo: np.ndarray,
    Pt_hi: np.ndarray,
    s_test: np.ndarray,
    g_test: np.ndarray,
    parent_map: dict[str, str] | None = None,
    min_samples: int = MIN_GROUP_SAMPLES,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Static Mondrian CQR calibrated on the validation month in scaled conformity-score units."""
    scores_val = np.maximum(Pv_lo - y_val, y_val - Pv_hi) / s_val
    lo_out = Pt_lo.copy()
    hi_out = Pt_hi.copy()
    groups = sorted(set(g_val.tolist()) | set(g_test.tolist()))

    parent_offs: dict[str, float] = {}
    if parent_map:
        p_val = np.array([parent_map[g] for g in g_val])
        for pg in sorted(set(parent_map.values())):
            sc = scores_val[(p_val == pg) & np.isfinite(scores_val)]
            if len(sc) > 0:
                q_lvl = min(1.0, np.ceil((len(sc) + 1) * NOMINAL) / len(sc))
                parent_offs[pg] = float(np.quantile(sc, q_lvl))
            else:
                parent_offs[pg] = 0.0

    offsets: dict[str, float] = {}
    for gname in groups:
        sc = scores_val[(g_val == gname) & np.isfinite(scores_val)]
        if len(sc) >= (min_samples if parent_map else 1):
            q_lvl = min(1.0, np.ceil((len(sc) + 1) * NOMINAL) / len(sc))
            off = float(np.quantile(sc, q_lvl))
        elif parent_map and gname in parent_map:
            off = parent_offs.get(parent_map[gname], 0.0)
        elif len(sc) > 0:
            q_lvl = min(1.0, np.ceil((len(sc) + 1) * NOMINAL) / len(sc))
            off = float(np.quantile(sc, q_lvl))
        else:
            off = 0.0
        offsets[gname] = off
        mt = g_test == gname
        lo_out[mt], hi_out[mt] = _apply_cqr_offset(Pt_lo[mt], Pt_hi[mt], s_test[mt], off)
    return lo_out, hi_out, offsets


def _slice_scores(t_arr: np.ndarray, s_arr: np.ndarray, t_cur, window_hours: int | None) -> np.ndarray:
    hi_pos = int(np.searchsorted(t_arr, t_cur, side="right"))
    if window_hours is not None:
        lo_bound = np.datetime64(pd.Timestamp(t_cur) - pd.Timedelta(hours=window_hours))
        lo_pos = int(np.searchsorted(t_arr[:hi_pos], lo_bound, side="left"))
    else:
        lo_pos = 0
    return s_arr[lo_pos:hi_pos]


def _causal_group_intervals(
    hist_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str,
    fallback_offsets: dict[str, float],
    window_hours: int | None = None,
    use_aci: bool = False,
    gamma: float = 0.05,
    parent_map: dict[str, str] | None = None,
    min_samples: int = MIN_GROUP_SAMPLES,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, int]:
    """Chronological origin-by-origin strictly causal group-wise conformal calibration.

    Steps over unique forecast origin timestamps `t_cur` in ascending order, using only realized
    conformity scores with `ts_target <= t_cur`. When `use_aci=True`, `alpha_t` is updated exactly
    ONCE per realized `(ts_target_hour, group)` using the mean station miss rate computed against
    the offset that was *actually issued* at each row's forecast origin.
    """
    n_te = len(test_df)
    lo_res = np.empty(n_te, dtype=float)
    hi_res = np.empty(n_te, dtype=float)

    order = np.argsort(test_df["ts"].to_numpy(), kind="mergesort")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n_te)

    t_sorted = test_df["ts"].to_numpy()[order]
    tt_sorted = test_df["ts_target"].to_numpy()[order]
    y_sorted = test_df["y"].to_numpy(dtype=float)[order]
    p10_sorted = test_df["lo_raw"].to_numpy(dtype=float)[order]
    p90_sorted = test_df["hi_raw"].to_numpy(dtype=float)[order]
    s_sorted = np.maximum(test_df["scale"].to_numpy(dtype=float)[order], 1.0)
    g_sorted = test_df[group_col].to_numpy(dtype=object)[order]

    hist_g = hist_df[group_col].to_numpy(dtype=object)
    groups = sorted(set(hist_g.tolist()) | set(g_sorted.tolist()))

    all_tt = np.concatenate([hist_df["ts_target"].to_numpy(), tt_sorted])
    all_y = np.concatenate([hist_df["y"].to_numpy(dtype=float), y_sorted])
    all_lo = np.concatenate([hist_df["lo_raw"].to_numpy(dtype=float), p10_sorted])
    all_hi = np.concatenate([hist_df["hi_raw"].to_numpy(dtype=float), p90_sorted])
    all_s = np.maximum(np.concatenate([hist_df["scale"].to_numpy(dtype=float), s_sorted]), 1.0)
    all_g = np.concatenate([hist_g, g_sorted])

    tt_ord = np.argsort(all_tt, kind="mergesort")
    all_tt = all_tt[tt_ord]
    all_sc = (np.maximum(all_lo - all_y, all_y - all_hi) / all_s)[tt_ord]
    all_g = all_g[tt_ord]
    finite_mask = np.isfinite(all_sc)

    grp_tt: dict[str, np.ndarray] = {}
    grp_sc: dict[str, np.ndarray] = {}
    for g in groups:
        m = (all_g == g) & finite_mask
        grp_tt[g] = all_tt[m]
        grp_sc[g] = all_sc[m]

    par_tt: dict[str, np.ndarray] = {}
    par_sc: dict[str, np.ndarray] = {}
    if parent_map:
        all_p = np.array([parent_map[x] for x in all_g], dtype=object)
        for pg in sorted(set(parent_map.values())):
            m = (all_p == pg) & finite_mask
            par_tt[pg] = all_tt[m]
            par_sc[pg] = all_sc[m]

    unique_t, start_idx = np.unique(t_sorted, return_index=True)
    end_idx = np.append(start_idx[1:], n_te)
    row_orig_u = np.searchsorted(unique_t, t_sorted)

    # Pre-group test row indices by (group, ts_target) in ascending ts_target order for hourly ACI updates
    realized_batches: dict[str, list[tuple[np.datetime64, np.ndarray]]] = {}
    batch_ptr: dict[str, int] = {}
    alpha_cur: dict[str, float] = {g: ALPHA_TARGET for g in groups}
    if use_aci:
        for g in groups:
            g_rows = np.flatnonzero(g_sorted == g)
            if len(g_rows) == 0:
                realized_batches[g] = []
                batch_ptr[g] = 0
                continue
            g_tt = tt_sorted[g_rows]
            sub_ord = np.argsort(g_tt, kind="mergesort")
            g_rows = g_rows[sub_ord]
            g_tt = g_tt[sub_ord]
            u_tt, b_st = np.unique(g_tt, return_index=True)
            b_en = np.append(b_st[1:], len(g_rows))
            realized_batches[g] = [(u_tt[k], g_rows[b_st[k]:b_en[k]]) for k in range(len(u_tt))]
            batch_ptr[g] = 0

    issued_off: dict[tuple[int, str], float] = {}
    traj_rows = []
    n_fallbacks = 0

    for u_i, (t_cur, i0, i1) in enumerate(zip(unique_t, start_idx, end_idx)):
        # 1. Process all newly realized (target_hour, group) batches with ts_target <= t_cur
        if use_aci:
            for g in groups:
                batches = realized_batches[g]
                ptr = batch_ptr[g]
                while ptr < len(batches) and batches[ptr][0] <= t_cur:
                    tt_h, r_idxs = batches[ptr]
                    offs = np.array([issued_off[(int(row_orig_u[ri]), g)] for ri in r_idxs], dtype=float)
                    lo_p, hi_p = _apply_cqr_offset(p10_sorted[r_idxs], p90_sorted[r_idxs], s_sorted[r_idxs], offs)
                    miss_rate = float(np.mean((y_sorted[r_idxs] < lo_p) | (y_sorted[r_idxs] > hi_p)))
                    alpha_cur[g] = float(np.clip(alpha_cur[g] + gamma * (ALPHA_TARGET - miss_rate), 0.005, 0.50))
                    traj_rows.append((tt_h, g, alpha_cur[g], miss_rate, len(r_idxs)))
                    ptr += 1
                batch_ptr[g] = ptr

        # 2. Compute offset once per active group at origin t_cur and assign vectorized
        g_slice = g_sorted[i0:i1]
        active_groups = np.unique(g_slice)
        for g in active_groups:
            sub_sc = _slice_scores(grp_tt[g], grp_sc[g], t_cur, window_hours)
            if len(sub_sc) < (min_samples if parent_map else 20) and parent_map and g in parent_map:
                pg = parent_map[g]
                sub_sc = _slice_scores(par_tt[pg], par_sc[pg], t_cur, window_hours)
                n_fallbacks += 1
            if len(sub_sc) >= 20:
                if use_aci:
                    q_lvl = float(np.clip(1.0 - alpha_cur[g], 0.50, 0.99))
                else:
                    q_lvl = min(1.0, np.ceil((len(sub_sc) + 1) * NOMINAL) / len(sub_sc))
                off = float(np.quantile(sub_sc, q_lvl))
            else:
                off = fallback_offsets.get(g, 0.0)
                n_fallbacks += 1
            issued_off[(u_i, g)] = off
            loc_m = g_slice == g
            idxs = np.arange(i0, i1)[loc_m]
            lo_res[idxs], hi_res[idxs] = _apply_cqr_offset(p10_sorted[idxs], p90_sorted[idxs], s_sorted[idxs], off)

    traj_df = pd.DataFrame(traj_rows, columns=["ts_target", "group", "alpha_t", "miss_rate", "n_stations"])
    return lo_res[inv_order], hi_res[inv_order], traj_df, n_fallbacks


def evaluate_variants_with_ci(
    y: np.ndarray,
    P: np.ndarray,
    variants: list[tuple[str, np.ndarray, np.ndarray]],
    frame: pd.DataFrame,
    include_first_week: bool = False,
    static_label: str = "CQR-靜態分組",
    n_boot: int = N_BOOT,
) -> list[dict]:
    """Evaluate all interval variants with paired day-block cluster bootstrap 95% CIs & width cost."""
    pk = peak_mask(frame)
    masks: dict[str, np.ndarray] = {
        "all": np.ones(len(y), dtype=bool),
        "peak": pk,
        "offpeak": ~pk,
    }
    if "precip" in frame.columns:
        masks["rain"] = (frame["precip"] >= RAIN_MM).to_numpy()
    if include_first_week:
        tt = pd.to_datetime(frame["ts_target"])
        fw = ((tt >= FIRST_WEEK_START) & (tt <= FIRST_WEEK_END)).to_numpy()
        masks["first_week"] = fw
        masks["first_week_peak"] = fw & pk

    var_map = {lab: (lo, hi) for lab, lo, hi in variants}
    lo_ref, hi_ref = var_map[static_label]
    hit_ref_all = ((y >= lo_ref) & (y <= hi_ref)).astype(float)
    w_ref_all = hi_ref - lo_ref
    al = 1.0 - NOMINAL

    rows = []
    dates_all = pd.to_datetime(frame["ts_target"]).dt.normalize()
    for sub_name, m in masks.items():
        if not m.any():
            continue
        yy = y[m]
        day_codes, uniq = pd.factorize(dates_all.iloc[m])
        n_days = len(uniq)
        draws = bootstrap_draws(n_days, n_boot=n_boot, seed=42)
        den = np.ones(len(yy), dtype=float)
        hit_ref = hit_ref_all[m]
        ref_mean_w = float(w_ref_all[m].mean())

        for lab, lo_m, hi_m in variants:
            lm, hm = lo_m[m], hi_m[m]
            hit = ((yy >= lm) & (yy <= hm)).astype(float)
            cov, c_lo, c_hi = cluster_ratio_ci(hit, den, day_codes, draws)
            if lab == static_label:
                dcov = d_lo = d_hi = 0.0
            else:
                dcov, d_lo, d_hi = cluster_ratio_ci(hit - hit_ref, den, day_codes, draws)
            mean_w = float((hm - lm).mean())
            dw = mean_w - ref_mean_w
            dw_pct = (dw / ref_mean_w * 100.0) if ref_mean_w > 0 else np.nan
            r = {
                "interval": lab,
                "subset": sub_name,
                "n": int(m.sum()),
                "n_days": int(n_days),
                "coverage": round(cov, 3),
                "cov_ci95_lo": round(c_lo, 3),
                "cov_ci95_hi": round(c_hi, 3),
                "delta_cov_vs_static": round(dcov, 3),
                "dcov_ci95_lo": round(d_lo, 3),
                "dcov_ci95_hi": round(d_hi, 3),
                "below_P10": round(float((yy < lm).mean()), 3),
                "above_P90": round(float((yy > hm).mean()), 3),
                "mean_width": round(mean_w, 1),
                "delta_width": round(dw, 1),
                "delta_width_pct": round(dw_pct, 1),
                "MAE_P50": round(float(np.abs(yy - P[m, 1]).mean()), 2),
            }
            for j, a in enumerate(QS):
                r[f"pinball_P{int(a * 100)}"] = round(R.pinball(yy, P[m, j], a), 2)
            r["interval_score"] = round(
                float(np.mean((hm - lm) + 2 / al * (lm - yy) * (yy < lm) + 2 / al * (yy - hm) * (yy > hm))),
                1,
            )
            rows.append(r)
    return rows


def fit_or_load_preds(cache_key: str, tr, va, te, cols, params, use_cache: bool) -> tuple[np.ndarray, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fv = CACHE_DIR / f"{cache_key}_va.npy"
    ft = CACHE_DIR / f"{cache_key}_te.npy"
    if use_cache and fv.exists() and ft.exists():
        Pv, Pt = np.load(fv), np.load(ft)
        if len(Pv) == len(va) and len(Pt) == len(te):
            print(f"    loaded cached quantile preds: {cache_key}", flush=True)
            return Pv, Pt
    models = Q.fit_quantiles(tr, va, cols, params)
    Pv = Q.predict_q(models, va, cols)
    Pt = Q.predict_q(models, te, cols)
    np.save(fv, Pv)
    np.save(ft, Pt)
    return Pv, Pt


def calibrate_all_variants(va, te, Pv, Pt, wf):
    y_val = va["y"].to_numpy(dtype=float)
    y_test = te["y"].to_numpy(dtype=float)
    s_val = np.maximum(va["scale"].to_numpy(dtype=float), 1.0)
    s_test = np.maximum(te["scale"].to_numpy(dtype=float), 1.0)
    g2_val, g2_test = _group_labels(va), _group_labels(te)
    rfc_val, rfc_test = _forecast_rain_flags(va, wf), _forecast_rain_flags(te, wf)
    g4_val, g4_test = _group_labels(va, rfc_val), _group_labels(te, rfc_test)

    lo_raw, hi_raw = Pt[:, 0].copy(), Pt[:, 2].copy()
    lo_stat, hi_stat, stat_offs = apply_static_group_cqr(
        y_val, s_val, Pv[:, 0], Pv[:, 2], g2_val,
        Pt[:, 0], Pt[:, 2], s_test, g2_test, parent_map=None,
    )
    lo_stat4, hi_stat4, stat4_offs = apply_static_group_cqr(
        y_val, s_val, Pv[:, 0], Pv[:, 2], g4_val,
        Pt[:, 0], Pt[:, 2], s_test, g4_test, parent_map=RAIN_PARENT_MAP,
    )

    hist_pool = pd.DataFrame({
        "ts": va["ts"].to_numpy(),
        "ts_target": va["ts_target"].to_numpy(),
        "y": y_val,
        "lo_raw": Pv[:, 0],
        "hi_raw": Pv[:, 2],
        "scale": s_val,
        "g2": g2_val,
        "g4": g4_val,
    })
    test_pool = pd.DataFrame({
        "ts": te["ts"].to_numpy(),
        "ts_target": te["ts_target"].to_numpy(),
        "y": y_test,
        "lo_raw": Pt[:, 0],
        "hi_raw": Pt[:, 2],
        "scale": s_test,
        "g2": g2_test,
        "g4": g4_test,
    })

    lo_r14, hi_r14, _, _ = _causal_group_intervals(hist_pool, test_pool, "g2", stat_offs, window_hours=14 * 24, use_aci=False)
    lo_r28, hi_r28, _, _ = _causal_group_intervals(hist_pool, test_pool, "g2", stat_offs, window_hours=28 * 24, use_aci=False)
    lo_aci02, hi_aci02, tr_02, _ = _causal_group_intervals(hist_pool, test_pool, "g2", stat_offs, window_hours=28 * 24, use_aci=True, gamma=0.02)
    lo_aci05, hi_aci05, tr_05, _ = _causal_group_intervals(hist_pool, test_pool, "g2", stat_offs, window_hours=28 * 24, use_aci=True, gamma=0.05)
    lo_r28_4, hi_r28_4, _, fb_r28_4 = _causal_group_intervals(
        hist_pool, test_pool, "g4", stat4_offs, window_hours=28 * 24, use_aci=False, parent_map=RAIN_PARENT_MAP
    )
    lo_aci05_4, hi_aci05_4, _, fb_aci_4 = _causal_group_intervals(
        hist_pool, test_pool, "g4", stat4_offs, window_hours=28 * 24, use_aci=True, gamma=0.05, parent_map=RAIN_PARENT_MAP
    )

    variants = [
        ("raw", lo_raw, hi_raw),
        ("CQR-靜態分組", lo_stat, hi_stat),
        ("CQR-滾動14d分組", lo_r14, hi_r14),
        ("CQR-滾動28d分組", lo_r28, hi_r28),
        ("ACI-分組(γ=0.02)", lo_aci02, hi_aci02),
        ("ACI-分組(γ=0.05)", lo_aci05, hi_aci05),
        ("CQR-靜態分組(含雨天預報)", lo_stat4, hi_stat4),
        ("CQR-滾動28d分組(含雨天預報)", lo_r28_4, hi_r28_4),
        ("ACI-分組(含雨天預報,γ=0.05)", lo_aci05_4, hi_aci05_4),
    ]
    diag = {
        "n_val_peak_rain_fc_rows": int((g4_val == "peak_rain").sum()),
        "n_val_other_rain_fc_rows": int((g4_val == "other_rain").sum()),
        "n_te_rain_fc_rows": int(rfc_test.sum()),
        "fb_r28_4": int(fb_r28_4),
        "fb_aci_4": int(fb_aci_4),
    }
    return variants, {"0.02": tr_02, "0.05": tr_05}, diag


def plot_taipei_main(bundles: dict[str, tuple], out_path: Path):
    """Time-series P10-P90 interval comparison at Taipei Main Station during opening week (2026-09-01..07)."""
    keys = [k for k in ("entries", "exits") if k in bundles]
    fig, axes = plt.subplots(len(keys), 1, figsize=(13.0, 4.1 * len(keys)), sharex=True)
    if len(keys) == 1:
        axes = [axes]
    for ax, tgt in zip(axes, keys):
        te, P, var_map = bundles[tgt]
        tt = pd.to_datetime(te["ts_target"])
        m = ((te["station"] == "台北車站") & (tt >= FIRST_WEEK_START) & (tt <= FIRST_WEEK_END)).to_numpy()
        t = tt.to_numpy()[m]
        y = te["y"].to_numpy(dtype=float)[m]
        lo_st, hi_st = var_map["CQR-靜態分組"][0][m], var_map["CQR-靜態分組"][1][m]
        lo_r14, hi_r14 = var_map["CQR-滾動14d分組"][0][m], var_map["CQR-滾動14d分組"][1][m]
        lo_aci, hi_aci = var_map["ACI-分組(γ=0.05)"][0][m], var_map["ACI-分組(γ=0.05)"][1][m]

        cov_st = float(((y >= lo_st) & (y <= hi_st)).mean())
        cov_r14 = float(((y >= lo_r14) & (y <= hi_r14)).mean())
        cov_aci = float(((y >= lo_aci) & (y <= hi_aci)).mean())

        ax.fill_between(t, lo_r14, hi_r14, color="#a6cee3", alpha=0.45, label=f"CQR-滾動14d分組 (覆蓋 {cov_r14:.1%})")
        ax.plot(t, hi_aci, color="#e31a1c", lw=1.0, ls="-", alpha=0.85, label=f"ACI-分組 γ=0.05 上下界 (覆蓋 {cov_aci:.1%})")
        ax.plot(t, lo_aci, color="#e31a1c", lw=1.0, ls="-", alpha=0.85)
        ax.plot(t, hi_st, color="#1f78b4", lw=1.0, ls="--", alpha=0.85, label=f"CQR-靜態分組 上下界 (覆蓋 {cov_st:.1%})")
        ax.plot(t, lo_st, color="#1f78b4", lw=1.0, ls="--", alpha=0.85)
        ax.plot(t, y, color="black", lw=1.15, label="實際人次")

        miss_st = (y < lo_st) | (y > hi_st)
        ax.scatter(t[miss_st], y[miss_st], s=14, color="#ff7f00", zorder=5, label="靜態 CQR 未覆蓋點")
        if "precip" in te.columns:
            pr = te["precip"].to_numpy(dtype=float)[m]
            if np.nanmax(pr) > 0:
                ax2 = ax.twinx()
                ax2.bar(t, pr, width=1 / 24, color="#33a02c", alpha=0.25)
                ax2.set_ylabel("觀測降雨 (mm)", color="#33a02c", fontsize=8.5)
                ax2.set_ylim(0, max(10.0, float(np.nanmax(pr)) * 3.2))
        t_zh = "進站" if tgt == "entries" else "出站"
        ax.set_title(f"台北車站開學首週 {t_zh} t+1 預測區間對比（2026-09-01–2026-09-07）", fontsize=10.5)
        ax.set_ylabel("人次 / 小時")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", ncol=3, fontsize=7.8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_alpha_trajectories(trajs: dict[tuple[str, int], dict[str, pd.DataFrame]], out_path: Path):
    """Plot hourly per-group ACI alpha_t trajectories confirming stability around nominal alpha=0.20."""
    items = list(trajs.items())
    ncols = 2 if len(items) > 1 else 1
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.6 * nrows), squeeze=False)
    for ax, ((tgt, h), tdict) in zip(axes.ravel(), items):
        for g_lbl, color in (("peak", "#d62728"), ("other", "#1f77b4")):
            for g_str, ls, alpha_ln in (("0.02", "--", 0.8), ("0.05", "-", 0.95)):
                sub = tdict[g_str]
                sub = sub[sub["group"] == g_lbl]
                if not sub.empty:
                    ax.plot(pd.to_datetime(sub["ts_target"]), sub["alpha_t"], color=color, ls=ls, lw=1.2,
                            alpha=alpha_ln, label=f"{g_lbl} (γ={g_str})")
        ax.axhline(ALPHA_TARGET, color="black", ls=":", lw=1.1, label=f"名目 α={ALPHA_TARGET:.2f}")
        ax.set_ylim(0.0, 0.52)
        t_zh = "進站" if tgt == "entries" else "出站"
        ax.set_title(f"{t_zh} t+{h} — ACI 每小時每組 α_t 軌跡（2026-09）", fontsize=9.8)
        ax.set_ylabel("α_t（目標 0.20）")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.2, ncol=2, loc="upper right")
        ax.tick_params(axis="x", rotation=25, labelsize=7.5)
    for ax in axes.ravel()[len(items):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_cov_ci(r) -> str:
    return f"{r.coverage:.3f} [{r.cov_ci95_lo:.3f}, {r.cov_ci95_hi:.3f}]"


def _fmt_dcov_ci(r) -> str:
    if r.interval == "CQR-靜態分組":
        return "0.000 (ref)"
    return f"{r.delta_cov_vs_static:+.3f} [{r.dcov_ci95_lo:+.3f}, {r.dcov_ci95_hi:+.3f}]"


def _fmt_wcost(r) -> str:
    if r.interval == "CQR-靜態分組":
        return f"{r.mean_width:.1f} (ref)"
    return f"{r.mean_width:.1f} ({r.delta_width:+.1f}, {r.delta_width_pct:+.1f}%)"


def build_markdown(df: pd.DataFrame, mm_df: pd.DataFrame, diags: dict, trajs: dict, threads: int) -> str:
    lines = [
        "# 工作流 H：自適應保角預測區間（ACI）與滾動分組 CQR（測試集 2026-09 與多月滾動期）\n",
        "針對 8 月暑假靜態分組 CQR 在 9 月開學平日尖峰覆蓋率下降（報告第 4.5 節 `results/reg_quantile.csv`：尖峰 72.4%–74.8%、雨天 71.5%–73.6%）的問題，本實驗對齊 `src/20_quantile.py` 超參數（`learning_rate=0.1, rounds=2000, es=50`, `num_threads="
        f"{threads}`），在嚴格因果條件（預測起點 `t` 僅使用 `ts_target <= t` 之已觀測值）下比較靜態分組 CQR、滾動 14／28 天分組 CQR、逐目標小時每組更新之 ACI（$\\gamma = 0.02, 0.05$），以及納入目標小時**降雨預報**（`weather_forecast_hourly.csv`，避免使用未來觀測降雨洩漏）的 4 組分層版本。\n",
        "## 關鍵修正與診斷說明\n",
        "- **ACI 步長修正（消除 122× 放大）**：每組（如 `peak`、`other`）於每個新實現的**目標小時 `ts_target`** 僅更新一次 $\\alpha_t \\leftarrow \\mathrm{clip}(\\alpha_t + \\gamma (0.20 - \\overline{\\mathrm{miss}}_t), 0.005, 0.50)$，其中 $\\overline{\\mathrm{miss}}_t$ 為該小時該組全站相對於**原始預測起點實際發出之區間**的平均未覆蓋率。軌跡診斷圖見 `figures/aci_alpha_trajectory.png`：",
    ]
    for (tgt, h), td in trajs.items():
        t_zh = "進站" if tgt == "entries" else "出站"
        parts = []
        for g_lbl in ("peak", "other"):
            s02 = td["0.02"][td["0.02"]["group"] == g_lbl]["alpha_t"]
            s05 = td["0.05"][td["0.05"]["group"] == g_lbl]["alpha_t"]
            if len(s05):
                parts.append(f"{g_lbl}：γ=0.02 均值 {s02.mean():.3f}（區間 {s02.min():.3f}–{s02.max():.3f}），γ=0.05 均值 {s05.mean():.3f}（區間 {s05.min():.3f}–{s05.max():.3f}）")
        lines.append(f"  - {t_zh} t+{h}：" + "；".join(parts) + "。")

    # Reference cross-check against results/reg_quantile.csv
    rq_path = RESULTS / "reg_quantile.csv"
    if rq_path.exists():
        rq = pd.read_csv(rq_path)
        chk = []
        for tgt, h in sorted(set(zip(df["target"], df["horizon"]))):
            r_new = df[(df.target == tgt) & (df.horizon == h) & (df.interval == "CQR-靜態分組") & (df.subset == "peak")]
            r_ref = rq[(rq.target == tgt) & (rq.horizon == h) & (rq.interval == "CQR-分組") & (rq.subset == "peak")]
            if len(r_new) and len(r_ref):
                chk.append(f"{'進' if tgt=='entries' else '出'}t+{h}: {r_new.coverage.iloc[0]:.3f} vs 報告 {r_ref.coverage.iloc[0]:.3f}")
        lines.append("- **與報告第 4.5 節（`results/reg_quantile.csv`）靜態分組 CQR 平日尖峰覆蓋率對照**：" + "、".join(chk) + "。")

    if ("entries", 1) in diags:
        dg = diags[("entries", 1)]
        lines.append(
            f"- **雨天預報分組樣本稀疏度（以進站 t+1 為例）**：2026-08 驗證集符合 `precip_forecast >= {RAIN_MM} mm` 的平日尖峰列數為 **{dg['n_val_peak_rain_fc_rows']}** 列（非尖峰 **{dg['n_val_other_rain_fc_rows']}** 列）；2026-09 測試集有降雨預報列數為 **{dg['n_te_rain_fc_rows']}** 列。當 28 天滾動視窗內細分組樣本不足 {MIN_GROUP_SAMPLES} 列（約 2 個全網小時）時，自動退回父組別（`peak` 或 `other`）的滾動視窗（`CQR-滾動28d` 退回 {dg['fb_r28_4']} 次、`ACI γ=0.05` 退回 {dg['fb_aci_4']} 次）。請注意：評估子集 `rain` 仍以**實際觀測降雨**定義以與報告第 4.5 節一致，預報降雨與觀測降雨的時段偏差及雨天尖峰時數偏少，仍會限制雨天分組的覆蓋率拉升幅度。"
        )
    lines.append(f"- **區間無交叉保障**：所有靜態 CQR、滾動 CQR 與 ACI（含回授更新與最終輸出）皆透過共用 `_apply_cqr_offset()` 施加偏移量；當 `other` 組的 $\\alpha_t$ 升近 0.50 而產生負偏移導致 `lo > hi` 時，改以中點收斂並裁切為非負（`0 <= lo <= hi`），確保全數區間寬度非負且 `coverage + below_P10 + above_P90 = 1`。")
    lines.append("- **診斷補充**：(1) `other` 組包含凌晨 01–05 時近零運量時段（該時段失誤率接近 0），因此 ACI 的 `other` 組 $\\alpha_t$ 會持續上移以回收過度覆蓋；(2) 多月滾動期中的 `2026-01` 測試集降雨預報極度稀疏（僅 1 小時達 `precip_forecast >= 1.0 mm`），故 4 組降雨分層多數退回父組別（因 `2025-12` 驗證期仍有少量假日降雨預報小時達門檻，靜態 4 組 `all` 僅微幅變動：width 129.8 vs 129.7、coverage 0.806 vs 0.805），且觀測 `rain` 子集僅 `n_days = 1`；(3) `exits t+1` 原始分位數模型在零值邊界平手排序造成的細微差異使 `MAE_P50` 與 `results/reg_quantile.csv` 相差 0.01（`all`／`peak`）至 0.02（`rain`）。")
    lines.append(f"- **不確定性估計**：所有覆蓋率與相對於 `CQR-靜態分組` 的成對覆蓋率差異 `Δcov`，皆呼叫 `src/metrics.py::bootstrap_draws` 與 `cluster_ratio_ci` 以「目標日」為群集做 `n_boot={N_BOOT}` 次成對 bootstrap。\n")

    lines.append("## 1. 開學首週（2026-09-01–07）與全月平日尖峰覆蓋率及寬度代價（vs CQR-靜態分組）\n")
    cost_rows = []
    key_ints = ["CQR-靜態分組", "CQR-滾動14d分組", "CQR-滾動28d分組", "ACI-分組(γ=0.02)", "ACI-分組(γ=0.05)", "ACI-分組(含雨天預報,γ=0.05)"]
    for sub_name in ("peak", "first_week_peak", "first_week", "rain"):
        sub = df[(df["subset"] == sub_name) & (df["interval"].isin(key_ints))]
        for r in sub.itertuples():
            cost_rows.append({
                "target": r.target, "h": r.horizon, "subset": r.subset, "n_days": r.n_days,
                "interval": r.interval, "coverage [95% CI]": _fmt_cov_ci(r),
                "Δcov vs 靜態 [95% CI]": _fmt_dcov_ci(r), "width (Δ, Δ%)": _fmt_wcost(r),
                "IS": r.interval_score,
            })
    lines.append(R.md_table(pd.DataFrame(cost_rows), "{:.1f}"))

    lines.append("\n## 2. 2026-09 完整對照表（含 all / peak / offpeak / rain / first_week / first_week_peak）\n")
    compact = pd.DataFrame([{
        "target": r.target, "h": r.horizon, "interval": r.interval, "subset": r.subset,
        "coverage [95% CI]": _fmt_cov_ci(r), "Δcov [95% CI]": _fmt_dcov_ci(r),
        "below": r.below_P10, "above": r.above_P90, "width": r.mean_width,
        "Δw%": f"{r.delta_width_pct:+.1f}%", "IS": r.interval_score,
    } for r in df.itertuples()])
    lines.append(R.md_table(compact, "{:.3g}"))

    if not mm_df.empty:
        lines.append("\n## 3. 多月滾動期評估（進站 t+1；2026-01/04/06/07 使用 `panel_hist` 119 站，2026-09 使用主面板 122 站）\n")
        mm_sub = mm_df[mm_df["subset"].isin(["all", "peak", "rain"]) & mm_df["interval"].isin(
            ["CQR-靜態分組", "CQR-滾動14d分組", "CQR-滾動28d分組", "ACI-分組(γ=0.05)", "ACI-分組(含雨天預報,γ=0.05)"]
        )]
        mm_view = pd.DataFrame([{
            "period": r.period, "subset": r.subset, "n_days": r.n_days, "interval": r.interval,
            "coverage [95% CI]": _fmt_cov_ci(r), "Δcov [95% CI]": _fmt_dcov_ci(r),
            "width (Δ, Δ%)": _fmt_wcost(r), "IS": r.interval_score,
        } for r in mm_sub.itertuples()])
        lines.append(R.md_table(mm_view, "{:.1f}"))

    lines.append("\n## 4. 結論\n")
    e1_pk = df[(df.target == "entries") & (df.horizon == 1) & (df.subset == "peak")].set_index("interval")
    e1_fw = df[(df.target == "entries") & (df.horizon == 1) & (df.subset == "first_week_peak")].set_index("interval")
    if "CQR-靜態分組" in e1_pk.index and "CQR-滾動14d分組" in e1_pk.index:
        lines.append(
            f"- **平日尖峰與開學首週（進站 t+1）**：靜態分組 CQR 全月平日尖峰覆蓋率僅 **{e1_pk.loc['CQR-靜態分組', 'coverage']:.3f}**（寬度 {e1_pk.loc['CQR-靜態分組', 'mean_width']:.1f}）；`CQR-滾動14d分組` 調整至 **{e1_pk.loc['CQR-滾動14d分組', 'coverage']:.3f}**（寬度 {e1_pk.loc['CQR-滾動14d分組', 'mean_width']:.1f}，{e1_pk.loc['CQR-滾動14d分組', 'delta_width_pct']:+.1f}%），`ACI-分組(γ=0.05)` 調整至 **{e1_pk.loc['ACI-分組(γ=0.05)', 'coverage']:.3f}**（寬度 {e1_pk.loc['ACI-分組(γ=0.05)', 'mean_width']:.1f}，{e1_pk.loc['ACI-分組(γ=0.05)', 'delta_width_pct']:+.1f}%）。開學首週平日尖峰（`first_week_peak`，僅 5 個平日、CI 較寬）：靜態 CQR 為 **{e1_fw.loc['CQR-靜態分組', 'coverage']:.3f}**，`CQR-滾動14d分組` 為 **{e1_fw.loc['CQR-滾動14d分組', 'coverage']:.3f}**（寬度 {e1_fw.loc['CQR-滾動14d分組', 'delta_width_pct']:+.1f}%），`ACI-分組(γ=0.05)` 為 **{e1_fw.loc['ACI-分組(γ=0.05)', 'coverage']:.3f}**（寬度 {e1_fw.loc['ACI-分組(γ=0.05)', 'delta_width_pct']:+.1f}%）；因換季首週剛進入開學狀態，所有嚴格因果方法皆需數個平日才能累積足夠新樣本將尖峰覆蓋率拉回名目 80%。"
        )
    e1_rn = df[(df.target == "entries") & (df.horizon == 1) & (df.subset == "rain")].set_index("interval")
    if "ACI-分組(含雨天預報,γ=0.05)" in e1_rn.index:
        lines.append(
            f"- **雨天覆蓋率**：進站 t+1 觀測雨天子集上，2 組 `CQR-靜態分組` 覆蓋率為 **{e1_rn.loc['CQR-靜態分組', 'coverage']:.3f}**，2 組 `ACI-分組(γ=0.05)` 為 **{e1_rn.loc['ACI-分組(γ=0.05)', 'coverage']:.3f}**，加入降雨預報分組的 `ACI-分組(含雨天預報,γ=0.05)` 為 **{e1_rn.loc['ACI-分組(含雨天預報,γ=0.05)', 'coverage']:.3f}**（詳見上表各組合與 `Δcov` CI）。"
        )
    lines.append("- **視覺化產出**：`figures/aci_interval_compare.png`（台北車站開學首週進出站 t+1 時間序列區間對比）、`figures/aci_alpha_trajectory.png`（ACI 逐小時每組 $\\alpha_t$ 收斂診斷）。")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="run entries h=1 on 2026-09 only")
    ap.add_argument("--threads", type=int, default=0, help="LightGBM num_threads (0 matches 20_quantile.py default)")
    ap.add_argument("--use-cache", action="store_true", help="reuse cached raw quantile predictions in /tmp")
    ap.add_argument("--skip-multimonth", action="store_true", help="skip panel_hist multi-month rolling backtest")
    args = ap.parse_args()

    t0 = time.time()
    params = {"learning_rate": 0.1, "num_threads": args.threads}
    panel = load_panel(hist=False)
    wf = load_weather("forecast")
    print(f"Loaded panel ({len(panel)} rows) & forecast weather ({0 if wf is None else len(wf)} rows); threads={args.threads}", flush=True)
    combos = [("entries", 1)] if args.quick else [("entries", 1), ("exits", 1), ("entries", 2), ("exits", 2)]

    all_rows = []
    taipei_bundles: dict[str, tuple] = {}
    trajs: dict[tuple[str, int], dict[str, pd.DataFrame]] = {}
    diags: dict[tuple[str, int], dict] = {}

    for tgt, h in combos:
        print(f"[ACI/CQR 2026-09] {tgt} h={h}...", flush=True)
        fr = R.build(panel, tgt, h)
        tr, va, te = R.split(fr)
        cols = R.cols_full(fr)
        Pv, Pt = fit_or_load_preds(f"2026-09_{tgt}_h{h}", tr, va, te, cols, params, args.use_cache)
        variants, tdict, dg = calibrate_all_variants(va, te, Pv, Pt, wf)
        trajs[(tgt, h)] = tdict
        diags[(tgt, h)] = dg

        y_test = te["y"].to_numpy(dtype=float)
        for r in evaluate_variants_with_ci(y_test, Pt, variants, te, include_first_week=True):
            all_rows.append({"target": tgt, "horizon": h, **r})
        if h == 1:
            taipei_bundles[tgt] = (te, Pt, {lab: (lo, hi) for lab, lo, hi in variants})

    df = pd.DataFrame(all_rows)

    # Multi-month rolling-origin evaluation (entries h=1)
    mm_rows = []
    if not args.quick and not args.skip_multimonth:
        panel_hist = load_panel(hist=True)
        for ym in MULTI_MONTHS:
            p = pd.Period(ym, "M")
            tr_end = str((p - 2).end_time.floor("h"))
            va_b = AB.month_bounds(str(p - 1))
            te_b = AB.month_bounds(ym)
            print(f"[ACI/CQR multi-month] {ym} entries h=1 (train <= {tr_end})...", flush=True)
            fr_m = R.build(panel_hist, "entries", 1, hist_end=tr_end)
            tr_m, va_m, te_m = R.split(fr_m, train_end=tr_end, valid=va_b, test=te_b)
            cols_m = R.cols_full(fr_m)
            Pv_m, Pt_m = fit_or_load_preds(f"{ym}_entries_h1", tr_m, va_m, te_m, cols_m, params, args.use_cache)
            vars_m, _, _ = calibrate_all_variants(va_m, te_m, Pv_m, Pt_m, wf)
            y_te_m = te_m["y"].to_numpy(dtype=float)
            for r in evaluate_variants_with_ci(y_te_m, Pt_m, vars_m, te_m, include_first_week=False):
                mm_rows.append({"period": ym, "n_stations": int(te_m["station"].nunique()), "target": "entries", "horizon": 1, **r})
        e1_sep = df[(df["target"] == "entries") & (df["horizon"] == 1) & (df["subset"].isin(["all", "peak", "offpeak", "rain"]))].copy()
        e1_sep.insert(0, "n_stations", int(panel["station"].nunique()))
        e1_sep.insert(0, "period", "2026-09")
        mm_df = pd.concat([pd.DataFrame(mm_rows), e1_sep], ignore_index=True)
    else:
        mm_df = pd.DataFrame()

    suffix = "_quick" if args.quick else ""
    out_csv = RESULTS / f"aci_quantile{suffix}.csv"
    out_mm_csv = RESULTS / f"aci_quantile_multimonth{suffix}.csv"
    out_md = RESULTS / f"aci_quantile{suffix}.md"
    out_fig = FIGURES / f"aci_interval_compare{suffix}.png"
    out_alpha_fig = FIGURES / f"aci_alpha_trajectory{suffix}.png"

    df.to_csv(out_csv, index=False)
    if not mm_df.empty:
        mm_df.to_csv(out_mm_csv, index=False)
    if taipei_bundles:
        plot_taipei_main(taipei_bundles, out_fig)
    if trajs:
        plot_alpha_trajectories(trajs, out_alpha_fig)
    out_md.write_text(build_markdown(df, mm_df, diags, trajs, args.threads), encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {out_csv}, {out_mm_csv}, {out_md}, {out_fig}, {out_alpha_fig}", flush=True)


if __name__ == "__main__":
    main()
