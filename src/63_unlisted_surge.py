"""Workstream I (Issue #13): Real-time Unlisted Surge / Non-routine Event Detection Features.

Reuses src/40_crowd_lib.py, src/41_spatial_features.py, and src/43_alert_backtest.py
without modifying shared files. Builds strictly causal (<= t) real-time overflow/surge
signals without any pre-announced event list:
  - od_ratio_resid_z_24h / _168h: rolling z-score of station-daytype-hour residual of od_ratio_t
  - exits_rel_ha_t: origin-hour exits relative to same-station, same-daytype, same-hour exits profile
  - surge_step_1h_t: 1-hour jump in origin exits_rel_ha_t
  - exits_entry_asym_t: (exits_t - entries_t) / (entries_t + 20.0)
  - surge_consec_h: consecutive hours at <= t with elevated od_ratio_t or exits_rel_ha_t

Also includes:
  - Fair comparison training both no-surge and with-surge under identical hyperparameters
  - Same false-alarm budget threshold selection on validation
  - Non-routine event split into with-event_flag vs without-event_flag + events=None ablation
  - Multi-month backtest (2026-01, 2026-02, 2026-04, 2026-06, 2026-07, 2026-09) + pooled summary
  - Paired event-level differences (surge - base, same events) with cluster bootstrap CIs over
    (month, event-start day), per month and pooled; causal perturbation leakage test

Outputs:
  results/unlisted_surge.csv            per month x policy x variant
  results/unlisted_surge_paired.csv     paired non-routine prewarn differences (per month + pooled)
  results/unlisted_surge_events.parquet event-level hits for base / surge (min cost) / surge (same FA)
  results/unlisted_surge.md
  figures/unlisted_surge.png

  python src/63_unlisted_surge.py [--quick] [--report-only]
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
from config import FIGURES, INTERIM, RESULTS, TEST_END, TEST_START, TRAIN_END, VALID_END, VALID_START  # noqa: E402
from features import load_calendar, load_events, load_panel  # noqa: E402
from plotting import plt  # noqa: E402

lib = importlib.import_module("40_crowd_lib")
SP = importlib.import_module("41_spatial_features")
AB = importlib.import_module("43_alert_backtest")
R = importlib.import_module("20_reglib")

EVENT_ROWS: list[pd.DataFrame] = []

SURGE_COLS = [
    "exits_rel_ha_t",
    "exits_entry_asym_t",
    "od_ratio_resid_z_24h",
    "od_ratio_resid_z_168h",
    "surge_step_1h_t",
    "surge_consec_h",
]


def _origin_exits_profile(panel: pd.DataFrame, train_end: str) -> pd.DataFrame:
    """Training-only (ts <= train_end) average exits by (station, daytype, hour) at origin t."""
    cal = load_calendar().set_index("date")
    sub = panel[panel["ts"] <= pd.Timestamp(train_end)].copy()
    df = pd.DataFrame({
        "station": sub["station"],
        "daytype": R._daytype(sub["ts"], cal),
        "hour": sub["ts"].dt.hour.astype("int8"),
        "exits_v": sub["exits"].astype(float),
    })
    return df.groupby(["station", "daytype", "hour"], observed=True)["exits_v"].mean().rename("ex_ha_t").reset_index()


def _origin_od_ratio_profile(fr: pd.DataFrame, train_end: str) -> pd.DataFrame:
    """Training-only (ts <= train_end) average od_ratio_t by (station, daytype, hour)."""
    cal = load_calendar().set_index("date")
    m = fr["ts"] <= pd.Timestamp(train_end)
    sub = fr.loc[m]
    df = pd.DataFrame({
        "station": sub["station"],
        "daytype": R._daytype(sub["ts"], cal),
        "hour": sub["ts"].dt.hour.astype("int8"),
        "odr": pd.to_numeric(sub["od_ratio_t"], errors="coerce").fillna(1.0),
    })
    return df.groupby(["station", "daytype", "hour"], observed=True)["odr"].mean().rename("odr_ha_t").reset_index()


def add_surge_features(fr: pd.DataFrame, panel: pd.DataFrame, train_end: str) -> pd.DataFrame:
    """Attach strictly causal (<= origin t) unlisted surge & overflow signals."""
    fr = fr.copy()
    cal = load_calendar().set_index("date")
    n_orig = len(fr)

    # total_frame already provides entries_t and exits_t at origin t
    e_t = pd.to_numeric(fr.get("entries_t"), errors="coerce").to_numpy(dtype="float64")
    x_t = pd.to_numeric(fr.get("exits_t"), errors="coerce").to_numpy(dtype="float64")
    if "od_ratio_t" not in fr.columns:
        fr["od_ratio_t"] = (x_t + 10.0) / (e_t + 10.0)

    ex_prof = _origin_exits_profile(panel, train_end).rename(columns={"daytype": "_orig_dt", "hour": "_orig_hr"})
    fr["_orig_dt"] = R._daytype(fr["ts"], cal)
    fr["_orig_hr"] = fr["ts"].dt.hour.astype("int8")
    fr = fr.merge(ex_prof, on=["station", "_orig_dt", "_orig_hr"], how="left")
    ex_base = np.maximum(pd.to_numeric(fr["ex_ha_t"], errors="coerce").fillna(10.0).to_numpy(dtype="float64"), 1.0)
    ex_rel = (x_t + 10.0) / (ex_base + 10.0)
    fr["exits_rel_ha_t"] = ex_rel.astype("float32")
    fr["exits_entry_asym_t"] = ((x_t - e_t) / (e_t + 20.0)).astype("float32")

    odr_prof = _origin_od_ratio_profile(fr, train_end).rename(columns={"daytype": "_orig_dt", "hour": "_orig_hr"})
    fr = fr.merge(odr_prof, on=["station", "_orig_dt", "_orig_hr"], how="left")
    odr_base = pd.to_numeric(fr["odr_ha_t"], errors="coerce").fillna(1.0).to_numpy(dtype="float64")
    odr_cur = pd.to_numeric(fr["od_ratio_t"], errors="coerce").fillna(1.0).to_numpy(dtype="float64")
    fr["od_ratio_resid_t"] = (odr_cur - odr_base).astype("float32")

    assert len(fr) == n_orig

    # Sort by station, ts to compute strictly causal rolling & consecutive features
    fr["_ord"] = np.arange(len(fr))
    fr = fr.sort_values(["station", "ts"], kind="stable").reset_index(drop=True)

    g_res = fr.groupby("station", observed=True)["od_ratio_resid_t"]
    m24 = g_res.transform(lambda s: s.rolling(24, min_periods=3).mean())
    sd24 = g_res.transform(lambda s: s.rolling(24, min_periods=3).std()).replace(0, np.nan)
    fr["od_ratio_resid_z_24h"] = ((fr["od_ratio_resid_t"] - m24) / sd24).fillna(0.0).clip(-5.0, 8.0).astype("float32")

    m168 = g_res.transform(lambda s: s.rolling(168, min_periods=6).mean())
    sd168 = g_res.transform(lambda s: s.rolling(168, min_periods=6).std()).replace(0, np.nan)
    fr["od_ratio_resid_z_168h"] = ((fr["od_ratio_resid_t"] - m168) / sd168).fillna(0.0).clip(-5.0, 8.0).astype("float32")

    fr["surge_step_1h_t"] = fr.groupby("station", observed=True)["exits_rel_ha_t"].diff().fillna(0.0).clip(-3.0, 5.0).astype("float32")

    is_surge = ((fr["od_ratio_resid_z_24h"] > 1.25) | (fr["exits_rel_ha_t"] > 1.35)).astype(int)
    grp_break = (is_surge != is_surge.groupby(fr["station"], observed=True).shift(1)).cumsum()
    run_len = is_surge.groupby([fr["station"], grp_break], observed=True).cumsum()
    fr["surge_consec_h"] = (run_len * is_surge).astype("float32")

    fr = fr.sort_values("_ord", kind="stable").reset_index(drop=True)
    drop_tmp = [c for c in ["_orig_dt", "_orig_hr", "ex_ha_t", "odr_ha_t", "od_ratio_resid_t", "_ord"] if c in fr.columns]
    return fr.drop(columns=drop_tmp)


def run_no_leakage_perturbation_check(panel: pd.DataFrame) -> bool:
    """Perturb panel rows strictly after t0 and confirm features at ts <= t0 are unchanged."""
    t0 = pd.Timestamp("2026-08-15 12:00:00")
    sub_base = panel[panel["ts"] <= pd.Timestamp("2026-09-05 00:00:00")].copy()
    fr_a = lib.total_frame(sub_base, h=1, spatial=True, train_end=TRAIN_END)
    fr_a = add_surge_features(fr_a, sub_base, train_end=TRAIN_END)

    sub_pert = sub_base.copy()
    sub_pert["entries"] = sub_pert["entries"].astype("float64")
    sub_pert["exits"] = sub_pert["exits"].astype("float64")
    mask_after = sub_pert["ts"] > t0
    sub_pert.loc[mask_after, "entries"] = sub_pert.loc[mask_after, "entries"] * 2.5 + 500.0
    sub_pert.loc[mask_after, "exits"] = sub_pert.loc[mask_after, "exits"] * 2.5 + 500.0
    fr_b = lib.total_frame(sub_pert, h=1, spatial=True, train_end=TRAIN_END)
    fr_b = add_surge_features(fr_b, sub_pert, train_end=TRAIN_END)

    m_le = fr_a["ts"] <= t0
    for col in SURGE_COLS:
        va_arr = fr_a.loc[m_le, col].to_numpy(dtype="float64")
        vb_arr = fr_b.loc[m_le, col].to_numpy(dtype="float64")
        if not np.allclose(va_arr, vb_arr, equal_nan=True, atol=1e-5):
            raise AssertionError(f"Leakage detected in column {col} for ts <= {t0}")
    return True


def _events_with_flag(df: pd.DataFrame, ev_lookup: set[tuple[str, pd.Timestamp]]) -> pd.DataFrame:
    ev = AB.events_of(df)
    if ev.empty:
        ev["has_event_flag"] = np.array([], dtype=bool)
        return ev
    has_ef = []
    for r in ev.itertuples():
        st_s = str(r.station)
        cur = pd.Timestamp(r.start)
        end = pd.Timestamp(r.end)
        found = False
        while cur <= end:
            if (st_s, cur) in ev_lookup:
                found = True
                break
            cur += pd.Timedelta(hours=1)
        has_ef.append(found)
    ev["has_event_flag"] = has_ef
    return ev


def _eval_with_subsets(df: pd.DataFrame, tau: float, ev: pd.DataFrame) -> dict:
    base_m = AB.evaluate(df, tau, ev=ev)
    if ev.empty or "routine" not in ev.columns:
        base_m["n_nonroutine_with_ev"] = 0
        base_m["prewarn_nonroutine_with_ev"] = np.nan
        base_m["n_nonroutine_no_ev"] = 0
        base_m["prewarn_nonroutine_no_ev"] = np.nan
        return base_m

    a1 = df["p1"].to_numpy() >= tau
    a2 = df["p2"].to_numpy() >= tau
    lead_k = np.where(a2, 2, np.where(a1, 1, 0))
    key = pd.MultiIndex.from_arrays([df["station"].astype(str).to_numpy(), df["ts_target"].to_numpy()])
    ps = key.get_indexer(pd.MultiIndex.from_arrays([ev["station"].astype(str).to_numpy(), ev["start"].to_numpy()]))
    L0 = lead_k[ps]
    L1 = np.where(ev["length"].to_numpy() > 1, lead_k[np.minimum(ps + 1, len(df) - 1)], 0)
    leads = np.maximum(L0, np.where(L1 == 2, 1, 0))

    nr_mask = ev["routine"].to_numpy() == 0
    ef_mask = ev["has_event_flag"].to_numpy(dtype=bool) if "has_event_flag" in ev.columns else np.zeros(len(ev), dtype=bool)

    m_with = nr_mask & ef_mask
    m_no = nr_mask & (~ef_mask)

    base_m["n_nonroutine_with_ev"] = int(m_with.sum())
    base_m["prewarn_nonroutine_with_ev"] = round(float((leads[m_with] > 0).mean()), 4) if m_with.any() else np.nan
    base_m["n_nonroutine_no_ev"] = int(m_no.sum())
    base_m["prewarn_nonroutine_no_ev"] = round(float((leads[m_no] > 0).mean()), 4) if m_no.any() else np.nan
    return base_m


def _cluster_bootstrap_nonroutine_ci(df: pd.DataFrame, tau: float, ev: pd.DataFrame,
                                     n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Cluster bootstrap over event start dates for non-routine prewarn rate."""
    if ev.empty or "routine" not in ev.columns:
        return np.nan, np.nan
    nr_ev = ev[ev["routine"] == 0].reset_index(drop=True)
    if nr_ev.empty:
        return np.nan, np.nan

    a1 = df["p1"].to_numpy() >= tau
    a2 = df["p2"].to_numpy() >= tau
    lead_k = np.where(a2, 2, np.where(a1, 1, 0))
    key = pd.MultiIndex.from_arrays([df["station"].astype(str).to_numpy(), df["ts_target"].to_numpy()])
    ps = key.get_indexer(pd.MultiIndex.from_arrays([nr_ev["station"].astype(str).to_numpy(), nr_ev["start"].to_numpy()]))
    L0 = lead_k[ps]
    L1 = np.where(nr_ev["length"].to_numpy() > 1, lead_k[np.minimum(ps + 1, len(df) - 1)], 0)
    hits = (np.maximum(L0, np.where(L1 == 2, 1, 0)) > 0).astype(float)

    start_days = pd.to_datetime(nr_ev["start"]).dt.normalize().to_numpy()
    uniq_d = np.unique(start_days)
    if len(uniq_d) < 2:
        val = float(hits.mean())
        return val, val

    day_groups = [np.flatnonzero(start_days == d) for d in uniq_d]
    rng = np.random.default_rng(seed)
    boot_vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(day_groups), size=len(day_groups))
        sel = np.concatenate([day_groups[k] for k in pick])
        boot_vals.append(float(hits[sel].mean()))
    return float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))


def run_month_pair(
    panel_main: pd.DataFrame,
    panel_hist: pd.DataFrame,
    ym: str,
    ev_lookup: set[tuple[str, pd.Timestamp]],
    events_mode: str = "auto",
) -> list[dict]:
    """Train both baseline (no surge) and surge model under identical hyperparameters on ym."""
    if ym == "2026-09":
        src_panel = panel_main
        train_end = TRAIN_END
        valid_bounds = (VALID_START, VALID_END)
        test_bounds = (TEST_START, TEST_END)
        od_start = None
    else:
        src_panel = panel_hist
        p = pd.Period(ym, "M")
        train_end = str((p - 2).end_time.floor("h"))
        valid_bounds = AB.month_bounds(str(p - 1))
        test_bounds = AB.month_bounds(ym)
        od_start = "202510"

    thr = lib.crowd_thresholds(src_panel, train_end=train_end)
    scores_by_var = {"D-fair-base": {}, "I-unlisted-surge": {}}

    orig_clf = dict(lib.LGB_CLF)
    lib.LGB_CLF.update({"learning_rate": 0.05, "num_threads": 4})
    events_arg = None if events_mode == "none" else events_mode
    try:
        for h in (1, 2):
            fr = lib.total_frame(
                src_panel, h=h, spatial=True, events=events_arg, train_end=train_end, od_start_ym=od_start
            )
            cols_base = [c for c in (lib.base_cols(fr) + lib.spatial_cols(fr)) if c not in SURGE_COLS]
            fr = add_surge_features(fr, src_panel, train_end=train_end)
            fr["crowd_thr"] = fr["station"].map(thr).astype(float)
            fr["label"] = (fr["y"] >= fr["crowd_thr"]).astype(int)
            tr, va, te = lib.split(fr, train_end=train_end, valid=valid_bounds, test=test_bounds)

            cols_surge = cols_base + [c for c in SURGE_COLS if c in fr.columns and c not in cols_base]
            assert set(SURGE_COLS).isdisjoint(cols_base), "SURGE_COLS leaked into cols_base"
            assert len(cols_surge) == len(cols_base) + len(SURGE_COLS), f"Unexpected cols_surge len: {len(cols_surge)} vs {len(cols_base)}" 

            for var_name, cols_use in (("D-fair-base", cols_base), ("I-unlisted-surge", cols_surge)):
                m = lib.fit_clf(tr, va, cols_use, mode=AB.CLF_MODE)
                for part, d_sub in (("valid", va), ("test", te)):
                    s = d_sub[["station", "ts_target", "label"]].copy()
                    s[f"p{h}"] = lib.pred_clf(m, d_sub, cols_use)
                    if h == 1:
                        s["routine"] = (d_sub["hist_avg"] >= d_sub["crowd_thr"]).astype(int).to_numpy()
                    scores_by_var[var_name][(part, h)] = s
    finally:
        lib.LGB_CLF.clear()
        lib.LGB_CLF.update(orig_clf)

    def _merge(sc):
        va_d = sc[("valid", 1)].merge(sc[("valid", 2)][["station", "ts_target", "p2"]], on=["station", "ts_target"], how="inner").sort_values(["station", "ts_target"]).reset_index(drop=True)
        te_d = sc[("test", 1)].merge(sc[("test", 2)][["station", "ts_target", "p2"]], on=["station", "ts_target"], how="inner").sort_values(["station", "ts_target"]).reset_index(drop=True)
        return va_d, te_d

    va_b, te_b = _merge(scores_by_var["D-fair-base"])
    va_s, te_s = _merge(scores_by_var["I-unlisted-surge"])
    ev_va_b, ev_te_b = _events_with_flag(va_b, ev_lookup), _events_with_flag(te_b, ev_lookup)
    ev_va_s, ev_te_s = _events_with_flag(va_s, ev_lookup), _events_with_flag(te_s, ev_lookup)

    best_tau_b, best_cost_b = 0.2, float("inf")
    for tau in AB.TAUS:
        r_v = AB.evaluate(va_b, tau, ev=ev_va_b)
        c = 10 * r_v["missed_events"] + r_v["false_alarm_hours"]
        if c < best_cost_b:
            best_cost_b, best_tau_b = c, float(tau)
    r_te_b = _eval_with_subsets(te_b, best_tau_b, ev_te_b)
    ci_b_lo, ci_b_hi = _cluster_bootstrap_nonroutine_ci(te_b, best_tau_b, ev_te_b)
    val_fa_cap = AB.evaluate(va_b, best_tau_b, ev=ev_va_b)["false_alarm_hours"]

    best_tau_s, best_cost_s = 0.2, float("inf")
    iso_cands = []
    for tau in AB.TAUS:
        r_v = AB.evaluate(va_s, tau, ev=ev_va_s)
        c = 10 * r_v["missed_events"] + r_v["false_alarm_hours"]
        if c < best_cost_s:
            best_cost_s, best_tau_s = c, float(tau)
        if r_v["false_alarm_hours"] <= val_fa_cap:
            iso_cands.append((r_v["missed_events"], r_v["false_alarm_hours"], float(tau)))
    r_te_s = _eval_with_subsets(te_s, best_tau_s, ev_te_s)
    ci_s_lo, ci_s_hi = _cluster_bootstrap_nonroutine_ci(te_s, best_tau_s, ev_te_s)

    if iso_cands:
        iso_cands.sort(key=lambda x: (x[0], x[1], -x[2]))
        tau_iso = iso_cands[0][2]
    else:
        tau_iso = best_tau_s
    r_te_s_iso = _eval_with_subsets(te_s, tau_iso, ev_te_s)
    ci_iso_lo, ci_iso_hi = _cluster_bootstrap_nonroutine_ci(te_s, tau_iso, ev_te_s)

    # Event-level hits (identical events for both variants: labels do not depend on features)
    assert ev_te_b[["station", "start"]].astype(str).equals(ev_te_s[["station", "start"]].astype(str))
    _, e_b = AB.evaluate(te_b, best_tau_b, ev=ev_te_b, return_events=True)
    _, e_s = AB.evaluate(te_s, best_tau_s, ev=ev_te_s, return_events=True)
    _, e_i = AB.evaluate(te_s, tau_iso, ev=ev_te_s, return_events=True)
    ev_out = ev_te_b[["station", "start", "length", "routine", "has_event_flag"]].copy()
    ev_out["station"] = ev_out["station"].astype(str)
    ev_out["hit_base"] = (e_b["lead_h"].to_numpy() > 0).astype("int8")
    ev_out["hit_surge"] = (e_s["lead_h"].to_numpy() > 0).astype("int8")
    ev_out["hit_surge_iso"] = (e_i["lead_h"].to_numpy() > 0).astype("int8")
    ev_out.insert(0, "period", ym)
    ev_out.insert(1, "events_mode", events_mode)
    EVENT_ROWS.append(ev_out)

    tag = f" ({events_mode})" if events_mode != "auto" else ""
    return [
        {
            "period": ym, "policy": f"min_cost_10:1{tag}", "variant": "D-fair-base",
            "tau_star": best_tau_b, "n_events": r_te_b["n_events"], "prewarn_rate": r_te_b["prewarn_rate"],
            "mean_lead_h": r_te_b["mean_lead_h"], "missed_events": r_te_b["missed_events"],
            "fa_per_station_day": r_te_b["fa_per_station_day"], "n_nonroutine": r_te_b["n_nonroutine"],
            "prewarn_nonroutine": r_te_b["prewarn_nonroutine"],
            "nonroutine_ci95": f"[{ci_b_lo:.3f}, {ci_b_hi:.3f}]" if np.isfinite(ci_b_lo) else "",
            "n_nr_with_ev": r_te_b["n_nonroutine_with_ev"],
            "prewarn_nr_with_ev": r_te_b["prewarn_nonroutine_with_ev"],
            "n_nr_no_ev": r_te_b["n_nonroutine_no_ev"],
            "prewarn_nr_no_ev": r_te_b["prewarn_nonroutine_no_ev"],
        },
        {
            "period": ym, "policy": f"min_cost_10:1{tag}", "variant": "I-unlisted-surge",
            "tau_star": best_tau_s, "n_events": r_te_s["n_events"], "prewarn_rate": r_te_s["prewarn_rate"],
            "mean_lead_h": r_te_s["mean_lead_h"], "missed_events": r_te_s["missed_events"],
            "fa_per_station_day": r_te_s["fa_per_station_day"], "n_nonroutine": r_te_s["n_nonroutine"],
            "prewarn_nonroutine": r_te_s["prewarn_nonroutine"],
            "nonroutine_ci95": f"[{ci_s_lo:.3f}, {ci_s_hi:.3f}]" if np.isfinite(ci_s_lo) else "",
            "n_nr_with_ev": r_te_s["n_nonroutine_with_ev"],
            "prewarn_nr_with_ev": r_te_s["prewarn_nonroutine_with_ev"],
            "n_nr_no_ev": r_te_s["n_nonroutine_no_ev"],
            "prewarn_nr_no_ev": r_te_s["prewarn_nonroutine_no_ev"],
        },
        {
            "period": ym, "policy": f"same_fa_budget{tag}", "variant": "I-unlisted-surge",
            "tau_star": tau_iso, "n_events": r_te_s_iso["n_events"], "prewarn_rate": r_te_s_iso["prewarn_rate"],
            "mean_lead_h": r_te_s_iso["mean_lead_h"], "missed_events": r_te_s_iso["missed_events"],
            "fa_per_station_day": r_te_s_iso["fa_per_station_day"], "n_nonroutine": r_te_s_iso["n_nonroutine"],
            "prewarn_nonroutine": r_te_s_iso["prewarn_nonroutine"],
            "nonroutine_ci95": f"[{ci_iso_lo:.3f}, {ci_iso_hi:.3f}]" if np.isfinite(ci_iso_lo) else "",
            "n_nr_with_ev": r_te_s_iso["n_nonroutine_with_ev"],
            "prewarn_nr_with_ev": r_te_s_iso["prewarn_nonroutine_with_ev"],
            "n_nr_no_ev": r_te_s_iso["n_nonroutine_no_ev"],
            "prewarn_nr_no_ev": r_te_s_iso["prewarn_nonroutine_no_ev"],
        },
    ]


def _paired_row(ev: pd.DataFrame, new_col: str, label: str, n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired difference new - base over the same events, cluster bootstrap over (month, start day)."""
    d = (ev[new_col] - ev["hit_base"]).to_numpy(dtype=float)
    cl = (ev["period"].astype(str) + "|" + pd.to_datetime(ev["start"]).dt.strftime("%Y-%m-%d")).to_numpy()
    uniq, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n_boot).astype(float)
    boots = (W @ sums) / np.maximum(W @ cnts, 1.0)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "comparison": label, "n_nonroutine": len(ev), "n_clusters": len(uniq),
        "base_rate": round(float(ev["hit_base"].mean()), 4), "new_rate": round(float(ev[new_col].mean()), 4),
        "delta": round(float(d.mean()), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4),
        "only_new_hit": int((d > 0).sum()), "only_base_hit": int((d < 0).sum()),
    }


def paired_table(evs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    nr = evs[evs["routine"] == 0]
    for mode, g_mode in nr.groupby("events_mode", sort=False):
        months = list(dict.fromkeys(g_mode["period"]))
        for ym in months + ["pooled"]:
            g = g_mode if ym == "pooled" else g_mode[g_mode["period"] == ym]
            if ym == "pooled" and len(months) < 2:
                continue
            subsets = [("全部非例行", g)]
            if ym == "pooled":
                subsets += [("有活動清單", g[g["has_event_flag"]]), ("無活動清單", g[~g["has_event_flag"]])]
            for sub_name, gs in subsets:
                if gs.empty:
                    continue
                for col, lab in (("hit_surge_iso", "same_fa_budget"), ("hit_surge", "min_cost_10:1")):
                    rows.append({"events_mode": mode, "period": ym, "subset": sub_name, **_paired_row(gs, col, lab)})
    return pd.DataFrame(rows)


def plot_report(df: pd.DataFrame, pt: pd.DataFrame, out_fig: Path) -> None:
    per = pt[(pt["events_mode"] == "auto") & (pt["subset"] == "全部非例行") & (pt["comparison"] == "same_fa_budget")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    x = np.arange(len(per))
    dlt = per["delta"].to_numpy() * 100
    err = np.vstack([dlt - per["ci95_lo"].to_numpy() * 100, per["ci95_hi"].to_numpy() * 100 - dlt])
    cols = ["#1d232b" if p == "pooled" else "#2166ac" for p in per["period"]]
    axes[0].bar(x, dlt, color=cols, width=0.6)
    axes[0].errorbar(x, dlt, yerr=err, fmt="none", ecolor="#555", capsize=3, lw=1)
    axes[0].axhline(0, color="#999", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([("6 個月合併" if p == "pooled" else p) for p in per["period"]])
    axes[0].set_ylabel("Δ 非例行事件提前偵測率（百分點）")
    axes[0].set_title("surge − 基準（驗證月相同誤報預算；成對差異 95% CI）")

    months = [p for p in per["period"] if p != "pooled"]
    b = df[(df["policy"] == "min_cost_10:1") & (df["variant"] == "D-fair-base")].set_index("period")
    s_iso = df[(df["policy"] == "same_fa_budget")].set_index("period")
    s_mc = df[(df["policy"] == "min_cost_10:1") & (df["variant"] == "I-unlisted-surge")].set_index("period")
    xm = np.arange(len(months))
    w = 0.27
    axes[1].bar(xm - w, b.loc[months, "fa_per_station_day"], w, label="基準（10:1）", color="#9aa5b1")
    axes[1].bar(xm, s_iso.loc[months, "fa_per_station_day"], w, label="surge（同誤報預算）", color="#2166ac")
    axes[1].bar(xm + w, s_mc.loc[months, "fa_per_station_day"], w, label="surge（10:1）", color="#d6604d")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(months)
    axes[1].set_ylabel("測試月誤報小時／站／日")
    axes[1].set_title("測試月誤報率（門檻都在驗證月選定）")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)


def write_report(suffix: str = "") -> None:
    df = pd.read_csv(RESULTS / f"unlisted_surge{suffix}.csv")
    evs = pd.read_parquet(RESULTS / f"unlisted_surge_events{suffix}.parquet")
    pt = paired_table(evs)
    pt.to_csv(RESULTS / f"unlisted_surge_paired{suffix}.csv", index=False)
    plot_report(df, pt, FIGURES / f"unlisted_surge{suffix}.png")

    def _get(mode, period, subset, comp):
        r = pt[(pt["events_mode"] == mode) & (pt["period"] == period) & (pt["subset"] == subset) & (pt["comparison"] == comp)]
        return r.iloc[0] if len(r) else None

    def _fmt(r):
        return (f"基準 {r.base_rate:.3f} → surge {r.new_rate:.3f}，Δ {r.delta * 100:+.1f} pp "
                f"[{r.ci95_lo * 100:+.1f}, {r.ci95_hi * 100:+.1f}]（n = {r.n_nonroutine:,}；只有 surge 抓到 {r.only_new_hit}、只有基準抓到 {r.only_base_hit}）")

    per = pt[(pt["events_mode"] == "auto") & (pt["subset"] == "全部非例行") & (pt["comparison"] == "same_fa_budget") & (pt["period"] != "pooled")]
    sig_m = [f"{r.period}（{r.delta * 100:+.1f} pp）" for r in per.itertuples() if r.ci95_lo > 0 or r.ci95_hi < 0]
    pooled_key = "pooled" if (pt["period"] == "pooled").any() else per["period"].iloc[0]
    p_iso = _get("auto", pooled_key, "全部非例行", "same_fa_budget")
    p_mc = _get("auto", pooled_key, "全部非例行", "min_cost_10:1")
    base_rows = df[(df["policy"] == "min_cost_10:1") & (df["variant"] == "D-fair-base")]
    iso_rows = df[df["policy"] == "same_fa_budget"]
    mc_rows = df[(df["policy"] == "min_cost_10:1") & (df["variant"] == "I-unlisted-surge")]
    concl = ["## 結論\n"]
    if p_iso is not None:
        no_effect = p_iso.ci95_lo <= 0 <= p_iso.ci95_hi
        concl.append(f"1. **在驗證月相同誤報預算下（主要比較）**，{('6 個月合併' if pooled_key == 'pooled' else pooled_key)}：{_fmt(p_iso)}。"
                     f"測試月平均誤報 基準 {base_rows['fa_per_station_day'].mean():.3f}、surge {iso_rows['fa_per_station_day'].mean():.3f} 次／站／日。"
                     + ("**surge 特徵沒有改善非例行事件的提前偵測**；Issue #13 的驗收標準（不拉高誤報的前提下提升偵測率）未達成。" if no_effect
                        else ("surge 特徵顯著提升偵測率。" if p_iso.delta > 0 else "surge 特徵顯著降低偵測率。")))
        concl.append(f"2. 各月份成對 Δ 的 95% CI 不含 0 的月份：{('、'.join(sig_m) or '無')}。單月非例行事件只有 {per.n_nonroutine.min()}–{per.n_nonroutine.max()} 件，各月 Δ 為 " + "、".join(f"{d * 100:+.1f}" for d in per["delta"]) + " pp。")
    if p_mc is not None:
        concl.append(f"3. 若各自用最低成本 10:1 選門檻：{_fmt(p_mc)}；但 surge 的測試月誤報為 {mc_rows['fa_per_station_day'].mean():.3f}（基準 {base_rows['fa_per_station_day'].mean():.3f}），"
                     "兩者誤報不同，這一列不能單獨解讀為 surge 的效果（例如 2026-07 的提升是用較高誤報換來的）。")
    w_ev = _get("auto", "pooled", "有活動清單", "same_fa_budget")
    n_ev = _get("auto", "pooled", "無活動清單", "same_fa_budget")
    if w_ev is not None and n_ev is not None:
        concl.append(f"4. **有／無活動清單的非例行事件（合併，同誤報預算）**：有清單 {_fmt(w_ev)}；無清單 {_fmt(n_ev)}。"
                     "surge 原本鎖定的是「無清單」事件，但這一組也沒有改善；有清單的非例行事件很少，單月比率差幾件就會大幅跳動。")
    nn = _get("none", "2026-09", "全部非例行", "same_fa_budget")
    na = _get("auto", "2026-09", "全部非例行", "same_fa_budget")
    if nn is not None and na is not None:
        concl.append(f"5. **不使用活動清單（events=None，2026-09）**：同誤報預算下 {_fmt(nn)}；有清單時基準為 {na.base_rate:.3f}。surge 沒有補回清單的作用。")
    concl.append("\n> CI：同一批事件上「surge 有偵測 − 基準有偵測」的成對差異，以（月份 × 事件起始日）為群集重抽 2000 次。"
                 "主表的 `nonroutine_ci95` 是各方法自己的偵測率區間（1000 次），不能用來判斷兩者差異。\n")

    show = df.drop(columns=[c for c in ("prewarn_rate", "mean_lead_h") if c in df.columns])
    md = [
        "# 工作流 I：未登錄活動與即時異常溢流特徵回測（多月回測，成本比 10:1 與同誤報預算）\n",
        "無需事前活動清單，僅使用 $\\le t$ 已觀測資料計算同站同日別同小時基準殘差與突增特徵（`exits_rel_ha_t`、`exits_entry_asym_t`、`od_ratio_resid_z_24h`、`od_ratio_resid_z_168h`、`surge_step_1h_t`、`surge_consec_h`），並在同一腳本中以相同超參數重跑無／有 surge 對照。\n",
        *concl,
        "## 成對差異（非例行事件提前偵測率，surge − 基準）\n",
        R.md_table(pt, "{:.4g}"),
        "\n## 各月結果\n",
        R.md_table(show, "{:.4g}"),
    ]
    (RESULTS / f"unlisted_surge{suffix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


CACHE = INTERIM / "unlisted_surge_cache"


def cached_month_pair(panel_main, panel_hist, ym, ev_lookup, events_mode) -> list[dict]:
    """run_month_pair with a per-(month, events_mode) cache so an interrupted run can resume."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f_rows, f_ev = CACHE / f"{ym}_{events_mode}_rows.csv", CACHE / f"{ym}_{events_mode}_events.parquet"
    if f_rows.exists() and f_ev.exists():
        print(f"   (cached) {ym} {events_mode}", flush=True)
        EVENT_ROWS.append(pd.read_parquet(f_ev))
        return pd.read_csv(f_rows).to_dict("records")
    n0 = len(EVENT_ROWS)
    rows = run_month_pair(panel_main, panel_hist, ym, ev_lookup, events_mode=events_mode)
    pd.DataFrame(rows).to_csv(f_rows, index=False)
    EVENT_ROWS[n0].to_parquet(f_ev, index=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="run 2026-09 and 2026-07 only")
    ap.add_argument("--report-only", action="store_true", help="rebuild md/figure/paired csv from saved outputs")
    args = ap.parse_args()
    if args.report_only:
        write_report("_quick" if args.quick else "")
        return

    t0 = time.time()
    panel_main = load_panel(hist=False)
    run_no_leakage_perturbation_check(panel_main)
    print("[LEAKAGE CHECK] Passed strictly causal perturbation test.", flush=True)

    panel_hist = load_panel(hist=True)
    ev_df = load_events()
    ev_lookup: set[tuple[str, pd.Timestamp]] = set()
    if ev_df is not None:
        pos_ev = ev_df[ev_df["event_flag"] > 0]
        ev_lookup = set(zip(pos_ev["station"].astype(str), pd.to_datetime(pos_ev["ts"])))

    months = ["2026-09", "2026-07"] if args.quick else ["2026-09", "2026-07", "2026-06", "2026-04", "2026-02", "2026-01"]
    rows = []
    for ym in months:
        print(f"[SURGE] running fair comparison for {ym}...", flush=True)
        m_rows = cached_month_pair(panel_main, panel_hist, ym, ev_lookup, "auto")
        rows.extend(m_rows)
        s_row = [r for r in m_rows if r["policy"] == "min_cost_10:1" and r["variant"] == "I-unlisted-surge"][0]
        b_row = [r for r in m_rows if r["policy"] == "min_cost_10:1" and r["variant"] == "D-fair-base"][0]
        iso_row = [r for r in m_rows if r["policy"] == "same_fa_budget"][0]
        print(f"   {ym}: base_nr={b_row['prewarn_nonroutine']:.4f} | surge_nr={s_row['prewarn_nonroutine']:.4f} "
              f"| same_fa_nr={iso_row['prewarn_nonroutine']:.4f} (fa/st/d={iso_row['fa_per_station_day']:.4f})", flush=True)

    # Ablation without event list on 2026-09
    print("[SURGE] running events=None ablation on 2026-09...", flush=True)
    rows.extend(cached_month_pair(panel_main, panel_hist, "2026-09", ev_lookup, "none"))

    df = pd.DataFrame(rows)
    suffix = "_quick" if args.quick else ""
    df.to_csv(RESULTS / f"unlisted_surge{suffix}.csv", index=False)
    pd.concat(EVENT_ROWS, ignore_index=True).to_parquet(RESULTS / f"unlisted_surge_events{suffix}.parquet", index=False)
    write_report(suffix)
    print(f"Done in {time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
