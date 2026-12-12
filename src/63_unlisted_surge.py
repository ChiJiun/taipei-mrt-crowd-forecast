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
  - Event-start-date cluster bootstrap CIs and causal perturbation leakage test

Outputs:
  results/unlisted_surge.csv
  results/unlisted_surge.md
  figures/unlisted_surge.png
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
from config import FIGURES, RESULTS, TEST_END, TEST_START, TRAIN_END, VALID_END, VALID_START  # noqa: E402
from features import load_calendar, load_events, load_panel  # noqa: E402
from metrics import bootstrap_draws, cluster_ratio_ci  # noqa: E402
from plotting import plt  # noqa: E402

N_BOOT = 2000
CACHE_DIR = Path("/tmp/surge_score_cache")

lib = importlib.import_module("40_crowd_lib")
SP = importlib.import_module("41_spatial_features")
AB = importlib.import_module("43_alert_backtest")
R = importlib.import_module("20_reglib")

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


def _event_leads(df: pd.DataFrame, tau: float, ev: pd.DataFrame) -> np.ndarray:
    """Compute pre-warning lead hours (0=missed, 1 or 2) aligned row-by-row to `ev`."""
    if ev.empty:
        return np.array([], dtype=int)
    a1 = df["p1"].to_numpy() >= tau
    a2 = df["p2"].to_numpy() >= tau
    lead_k = np.where(a2, 2, np.where(a1, 1, 0))
    key = pd.MultiIndex.from_arrays([df["station"].astype(str).to_numpy(), df["ts_target"].to_numpy()])
    ps = key.get_indexer(pd.MultiIndex.from_arrays([ev["station"].astype(str).to_numpy(), ev["start"].to_numpy()]))
    L0 = lead_k[ps]
    L1 = np.where(ev["length"].to_numpy() > 1, lead_k[np.minimum(ps + 1, len(df) - 1)], 0)
    return np.maximum(L0, np.where(L1 == 2, 1, 0))


def _eval_with_subsets(df: pd.DataFrame, tau: float, ev: pd.DataFrame) -> tuple[dict, np.ndarray]:
    base_m = AB.evaluate(df, tau, ev=ev)
    leads = _event_leads(df, tau, ev)
    if ev.empty or "routine" not in ev.columns:
        base_m["n_nonroutine_with_ev"] = 0
        base_m["prewarn_nonroutine_with_ev"] = np.nan
        base_m["n_nonroutine_no_ev"] = 0
        base_m["prewarn_nonroutine_no_ev"] = np.nan
        return base_m, leads

    nr_mask = ev["routine"].to_numpy() == 0
    ef_mask = ev["has_event_flag"].to_numpy(dtype=bool) if "has_event_flag" in ev.columns else np.zeros(len(ev), dtype=bool)
    m_with = nr_mask & ef_mask
    m_no = nr_mask & (~ef_mask)

    base_m["n_nonroutine_with_ev"] = int(m_with.sum())
    base_m["prewarn_nonroutine_with_ev"] = round(float((leads[m_with] > 0).mean()), 4) if m_with.any() else np.nan
    base_m["n_nonroutine_no_ev"] = int(m_no.sum())
    base_m["prewarn_nonroutine_no_ev"] = round(float((leads[m_no] > 0).mean()), 4) if m_no.any() else np.nan
    return base_m, leads


def _paired_cluster_ci(
    hits_a: np.ndarray,
    hits_ref: np.ndarray | None,
    cluster_labels: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster bootstrap over event start dates via src/metrics.py (rate if hits_ref is None, else paired delta)."""
    if len(hits_a) == 0:
        return np.nan, np.nan, np.nan
    vals = hits_a.astype(float) if hits_ref is None else (hits_a.astype(float) - hits_ref.astype(float))
    codes, uniq = pd.factorize(cluster_labels)
    if len(uniq) < 2:
        m = float(vals.mean())
        return m, m, m
    draws = bootstrap_draws(len(uniq), n_boot=n_boot, seed=seed)
    return cluster_ratio_ci(vals, np.ones(len(vals), dtype=float), codes, draws)


def _fmt_ci(lo: float, hi: float, signed: bool = False) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return f"[{lo:+.3f}, {hi:+.3f}]" if signed else f"[{lo:.3f}, {hi:.3f}]"


def _make_row(period: str, policy: str, variant: str, tau: float, met: dict,
              nr_hits: np.ndarray, nr_hits_base: np.ndarray | None, nr_dates: np.ndarray) -> dict:
    _, lo, hi = _paired_cluster_ci(nr_hits, None, nr_dates)
    if nr_hits_base is None:
        d_pt, d_ci = 0.0, "[+0.000, +0.000]"
    else:
        dp, dlo, dhi = _paired_cluster_ci(nr_hits, nr_hits_base, nr_dates)
        d_pt, d_ci = round(dp, 4), _fmt_ci(dlo, dhi, signed=True)
    return {
        "period": period, "policy": policy, "variant": variant,
        "tau_star": tau, "n_events": int(met["n_events"]), "prewarn_rate": round(float(met["prewarn_rate"]), 4),
        "mean_lead_h": round(float(met["mean_lead_h"]), 3), "missed_events": int(met["missed_events"]),
        "fa_per_station_day": round(float(met["fa_per_station_day"]), 4),
        "n_nonroutine": int(met["n_nonroutine"]),
        "prewarn_nonroutine": round(float(met["prewarn_nonroutine"]), 4),
        "nonroutine_ci95": _fmt_ci(lo, hi, signed=False),
        "delta_nr_vs_base": d_pt,
        "delta_nr_ci95": d_ci,
        "n_nonroutine_with_ev": int(met["n_nonroutine_with_ev"]),
        "prewarn_nr_with_ev": met["prewarn_nonroutine_with_ev"],
        "n_nonroutine_no_ev": int(met["n_nonroutine_no_ev"]),
        "prewarn_nr_no_ev": met["prewarn_nonroutine_no_ev"],
    }


def _summarize_pooled(bundles: list[dict]) -> list[dict]:
    """Pool raw event outcomes across all backtest months and cluster-bootstrap by event start date."""
    dates = np.concatenate([b["dates"] for b in bundles])
    routine = np.concatenate([b["routine"] for b in bundles])
    has_ev = np.concatenate([b["has_ev"] for b in bundles])
    tot_sd = float(sum(b["station_days"] for b in bundles))
    nr_m = routine == 0
    nr_dates = dates[nr_m]

    leads_b = np.concatenate([b["leads_base"] for b in bundles])
    nr_hits_b = (leads_b[nr_m] > 0).astype(float)

    def _pool_met(leads: np.ndarray, fa_hours: float) -> dict:
        hits = leads > 0
        m_w = nr_m & has_ev
        m_n = nr_m & (~has_ev)
        return {
            "n_events": len(leads),
            "prewarn_rate": float(hits.mean()) if len(leads) else np.nan,
            "mean_lead_h": float(leads[hits].mean()) if hits.any() else 0.0,
            "missed_events": int((~hits).sum()),
            "fa_per_station_day": fa_hours / max(tot_sd, 1.0),
            "n_nonroutine": int(nr_m.sum()),
            "prewarn_nonroutine": float(hits[nr_m].mean()) if nr_m.any() else np.nan,
            "n_nonroutine_with_ev": int(m_w.sum()),
            "prewarn_nonroutine_with_ev": round(float(hits[m_w].mean()), 4) if m_w.any() else np.nan,
            "n_nonroutine_no_ev": int(m_n.sum()),
            "prewarn_nonroutine_no_ev": round(float(hits[m_n].mean()), 4) if m_n.any() else np.nan,
        }

    leads_mc = np.concatenate([b["leads_mc"] for b in bundles])
    leads_iso = np.concatenate([b["leads_iso"] for b in bundles])
    fa_b = float(sum(b["fa_hours_base"] for b in bundles))
    fa_mc = float(sum(b["fa_hours_mc"] for b in bundles))
    fa_iso = float(sum(b["fa_hours_iso"] for b in bundles))

    return [
        _make_row("2026-pooled", "min_cost_10:1", "D-fair-base", np.nan, _pool_met(leads_b, fa_b), nr_hits_b, None, nr_dates),
        _make_row("2026-pooled", "min_cost_10:1", "I-unlisted-surge", np.nan, _pool_met(leads_mc, fa_mc), (leads_mc[nr_m] > 0).astype(float), nr_hits_b, nr_dates),
        _make_row("2026-pooled", "same_fa_budget", "I-unlisted-surge", np.nan, _pool_met(leads_iso, fa_iso), (leads_iso[nr_m] > 0).astype(float), nr_hits_b, nr_dates),
    ]


def run_month_pair(
    panel_main: pd.DataFrame,
    panel_hist: pd.DataFrame,
    ym: str,
    ev_lookup: set[tuple[str, pd.Timestamp]],
    events_mode: str = "auto",
    threads: int = 0,
    use_cache: bool = False,
) -> tuple[list[dict], dict]:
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

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ck = f"{ym}_{events_mode}"
    c_files = {k: CACHE_DIR / f"{ck}_{k}.parquet" for k in ("va_b", "te_b", "va_s", "te_s")}
    if use_cache and all(f.exists() for f in c_files.values()):
        va_b = pd.read_parquet(c_files["va_b"])
        te_b = pd.read_parquet(c_files["te_b"])
        va_s = pd.read_parquet(c_files["va_s"])
        te_s = pd.read_parquet(c_files["te_s"])
    else:
        thr = lib.crowd_thresholds(src_panel, train_end=train_end)
        scores_by_var = {"D-fair-base": {}, "I-unlisted-surge": {}}

        orig_clf = dict(lib.LGB_CLF)
        lib.LGB_CLF.update({"learning_rate": 0.05, "num_threads": threads})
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
        va_b.to_parquet(c_files["va_b"], index=False)
        te_b.to_parquet(c_files["te_b"], index=False)
        va_s.to_parquet(c_files["va_s"], index=False)
        te_s.to_parquet(c_files["te_s"], index=False)

    ev_va_b, ev_te_b = _events_with_flag(va_b, ev_lookup), _events_with_flag(te_b, ev_lookup)
    ev_va_s, ev_te_s = _events_with_flag(va_s, ev_lookup), _events_with_flag(te_s, ev_lookup)
    assert len(ev_te_b) == len(ev_te_s), "Mismatch in test event counts between baseline and surge"
    assert (ev_te_b["station"].to_numpy() == ev_te_s["station"].to_numpy()).all()
    assert (ev_te_b["start"].to_numpy() == ev_te_s["start"].to_numpy()).all()

    best_tau_b, best_cost_b = 0.2, float("inf")
    for tau in AB.TAUS:
        r_v = AB.evaluate(va_b, tau, ev=ev_va_b)
        c = 10 * r_v["missed_events"] + r_v["false_alarm_hours"]
        if c < best_cost_b:
            best_cost_b, best_tau_b = c, float(tau)
    r_te_b, leads_b = _eval_with_subsets(te_b, best_tau_b, ev_te_b)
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
    r_te_s, leads_mc = _eval_with_subsets(te_s, best_tau_s, ev_te_s)

    if iso_cands:
        iso_cands.sort(key=lambda x: (x[0], x[1], -x[2]))
        tau_iso = iso_cands[0][2]
    else:
        tau_iso = best_tau_s
    r_te_s_iso, leads_iso = _eval_with_subsets(te_s, tau_iso, ev_te_s)

    nr_m = ev_te_b["routine"].to_numpy() == 0
    dates_str = pd.to_datetime(ev_te_b["start"]).dt.strftime("%Y-%m-%d").to_numpy()
    nr_dates = dates_str[nr_m]
    nr_hits_b = (leads_b[nr_m] > 0).astype(float)
    nr_hits_mc = (leads_mc[nr_m] > 0).astype(float)
    nr_hits_iso = (leads_iso[nr_m] > 0).astype(float)

    n_st_days = (
        float(r_te_b["false_alarm_hours"]) / float(r_te_b["fa_per_station_day"])
        if r_te_b["fa_per_station_day"] > 0
        else float(te_b["station"].nunique() * pd.to_datetime(te_b["ts_target"]).dt.normalize().nunique())
    )
    bundle = {
        "period": ym,
        "dates": dates_str,
        "routine": ev_te_b["routine"].to_numpy(),
        "has_ev": ev_te_b["has_event_flag"].to_numpy(dtype=bool),
        "leads_base": leads_b,
        "leads_mc": leads_mc,
        "leads_iso": leads_iso,
        "fa_hours_base": float(r_te_b["false_alarm_hours"]),
        "fa_hours_mc": float(r_te_s["false_alarm_hours"]),
        "fa_hours_iso": float(r_te_s_iso["false_alarm_hours"]),
        "station_days": n_st_days,
    }
    tag = f" ({events_mode})" if events_mode != "auto" else ""
    rows = [
        _make_row(ym, f"min_cost_10:1{tag}", "D-fair-base", best_tau_b, r_te_b, nr_hits_b, None, nr_dates),
        _make_row(ym, f"min_cost_10:1{tag}", "I-unlisted-surge", best_tau_s, r_te_s, nr_hits_mc, nr_hits_b, nr_dates),
        _make_row(ym, f"same_fa_budget{tag}", "I-unlisted-surge", tau_iso, r_te_s_iso, nr_hits_iso, nr_hits_b, nr_dates),
    ]
    return rows, bundle


def plot_all_months(df: pd.DataFrame, months_chron: list[str], out_fig: Path):
    """Plot non-routine prewarn rate & FA/station/day across all months + pooled for both policies."""
    labels = list(months_chron) + (["2026-pooled"] if "2026-pooled" in set(df["period"]) else [])
    disp = [lb.replace("2026-pooled", "Pooled") for lb in labels]
    x = np.arange(len(labels))
    w = 0.36

    def _vals(policy: str, variant: str, col: str) -> list[float]:
        out = []
        for lb in labels:
            r = df[(df["period"] == lb) & (df["policy"] == policy) & (df["variant"] == variant)]
            out.append(float(r[col].iloc[0]) if len(r) else np.nan)
        return out

    b_nr = _vals("min_cost_10:1", "D-fair-base", "prewarn_nonroutine")
    iso_nr = _vals("same_fa_budget", "I-unlisted-surge", "prewarn_nonroutine")
    mc_nr = _vals("min_cost_10:1", "I-unlisted-surge", "prewarn_nonroutine")
    b_fa = _vals("min_cost_10:1", "D-fair-base", "fa_per_station_day")
    iso_fa = _vals("same_fa_budget", "I-unlisted-surge", "fa_per_station_day")
    mc_fa = _vals("min_cost_10:1", "I-unlisted-surge", "fa_per_station_day")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.2), sharex=True)
    for col_i, (s_nr, s_fa, s_lbl, s_col, title_pol) in enumerate((
        (iso_nr, iso_fa, "I-unlisted-surge (同誤報預算)", "#1b7837", "同誤報預算 (same_fa_budget)"),
        (mc_nr, mc_fa, "I-unlisted-surge (最低成本 10:1)", "#762a83", "最低成本比 10:1 (min_cost_10:1)"),
    )):
        ax_top = axes[0, col_i]
        ax_top.bar(x - w / 2, b_nr, width=w, label="D-fair-base", color="#9aa5b1")
        ax_top.bar(x + w / 2, s_nr, width=w, label=s_lbl, color=s_col)
        for xi, bv, sv in zip(x, b_nr, s_nr):
            if np.isfinite(bv) and np.isfinite(sv):
                ax_top.text(xi, max(bv, sv) + 0.018, f"{(sv - bv) * 100:+.1f}pp", ha="center", va="bottom", fontsize=7.5)
        ax_top.set_ylim(0.50, 1.09)
        ax_top.set_ylabel("非例行事件提前偵測率")
        ax_top.set_title(f"非例行事件提前偵測率 — {title_pol}", fontsize=10)
        ax_top.grid(axis="y", alpha=0.25)
        ax_top.legend(fontsize=8, loc="lower right")

        ax_bot = axes[1, col_i]
        ax_bot.bar(x - w / 2, b_fa, width=w, label="D-fair-base", color="#9aa5b1")
        ax_bot.bar(x + w / 2, s_fa, width=w, label=s_lbl, color="#2166ac")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(disp, fontsize=8.8)
        ax_bot.set_ylabel("每站每日誤報時數")
        ax_bot.set_title(f"每站每日誤報率（越低越好） — {title_pol}", fontsize=10)
        ax_bot.grid(axis="y", alpha=0.25)
        ax_bot.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)


def build_markdown(df: pd.DataFrame, months: list[str], threads: int) -> str:
    def _get(period: str, policy: str, variant: str):
        r = df[(df["period"] == period) & (df["policy"] == policy) & (df["variant"] == variant)]
        return r.iloc[0] if len(r) else None

    delta_items = []
    for ym in months:
        rb = _get(ym, "min_cost_10:1", "D-fair-base")
        ri = _get(ym, "same_fa_budget", "I-unlisted-surge")
        if rb is not None and ri is not None:
            delta_items.append(f"`{ym[5:]}`: {ri.delta_nr_vs_base * 100:+.1f} pp")

    pb = _get("2026-pooled", "min_cost_10:1", "D-fair-base")
    pi = _get("2026-pooled", "same_fa_budget", "I-unlisted-surge")
    pm = _get("2026-pooled", "min_cost_10:1", "I-unlisted-surge")
    nb = _get("2026-09", "min_cost_10:1 (none)", "D-fair-base")
    ni = _get("2026-09", "same_fa_budget (none)", "I-unlisted-surge")
    j_b = _get("2026-07", "min_cost_10:1", "D-fair-base")
    j_m = _get("2026-07", "min_cost_10:1", "I-unlisted-surge")
    j_i = _get("2026-07", "same_fa_budget", "I-unlisted-surge")

    lines = [
        "# 工作流 I：未登錄活動與即時異常溢流特徵回測（多月回測，成本比 10:1 與同誤報預算）\n",
        "無需事前活動清單，僅使用 $\\le t$ 已觀測資料計算同站同日別同小時訓練期基準殘差與突增特徵（`exits_rel_ha_t`、`exits_entry_asym_t`、`od_ratio_resid_z_24h`、`od_ratio_resid_z_168h`、`surge_step_1h_t`、`surge_consec_h`），並在同一腳本中以相同超參數（`num_threads="
        f"{threads}`）重跑無／有 surge 對照。成對差異信賴區間 `delta_nr_ci95`（`hit_surge − hit_base`）呼叫 `src/metrics.py::bootstrap_draws` 與 `cluster_ratio_ci`，以事件起始日（合併列為跨月之「年月日」）為群集抽樣 `n_boot={N_BOOT}` 次。\n",
        "## 結論（負面結果）\n",
        "**加入即時異常溢流（surge）特徵沒有改善非例行事件的提前偵測，Issue #13 的驗收標準（不拉高誤報率的前提下提升非例行事件偵測率）未達成。** 具體證據如下：",
        f"- **各月同誤報預算差異（`I-unlisted-surge − D-fair-base`）**：" + "、".join(delta_items) + "，正負互見且各月成對 95% CI 多跨越 0。",
    ]
    if pb is not None and pi is not None and pm is not None:
        lines.append(
            f"- **6 個月合併（`2026-pooled`，共 {int(pb.n_events):,} 件事件、{int(pb.n_nonroutine):,} 件非例行事件）**：同誤報預算下，基準非例行偵測率 **{pb.prewarn_nonroutine:.3f}** vs surge **{pi.prewarn_nonroutine:.3f}**（成對 `Δ = {pi.delta_nr_vs_base:+.4f}`，`95% CI {pi.delta_nr_ci95}`）；漏報事件 **{int(pb.missed_events)}** vs **{int(pi.missed_events)}** 件；合併誤報率 **{pb.fa_per_station_day:.3f}** vs **{pi.fa_per_station_day:.3f}**／站／日。最低成本 10:1 下 surge 非例行偵測率 **{pm.prewarn_nonroutine:.3f}**（`Δ = {pm.delta_nr_vs_base:+.4f}`，`95% CI {pm.delta_nr_ci95}`），誤報率 **{pm.fa_per_station_day:.3f}**／站／日。"
        )
    if j_b is not None and j_m is not None and j_i is not None:
        lines.append(
            f"- **2026-07 策略對比**：`min_cost_10:1` 下 `{j_m.delta_nr_vs_base * 100:+.1f} pp` 的差異（{j_b.prewarn_nonroutine:.3f} → {j_m.prewarn_nonroutine:.3f}）伴隨較高誤報率（{j_b.fa_per_station_day:.3f} → {j_m.fa_per_station_day:.3f}／站／日）；改採 `same_fa_budget` 控制驗證期誤報預算後，差異縮減為 **{j_i.delta_nr_vs_base * 100:+.1f} pp**（{j_i.prewarn_nonroutine:.3f}，誤報 {j_i.fa_per_station_day:.3f}／站／日，成對 `95% CI {j_i.delta_nr_ci95}`）。"
        )
    if nb is not None and ni is not None:
        lines.append(
            f"- **移除活動清單消融（2026-09，`events=None`）**：同誤報預算下，基準與 surge 非例行偵測率分別為 **{nb.prewarn_nonroutine:.3f}** vs **{ni.prewarn_nonroutine:.3f}**（`Δ = {ni.delta_nr_vs_base:+.4f}`，`95% CI {ni.delta_nr_ci95}`），顯示這組即時溢流特徵也無法替代事前活動清單。"
        )
    lines.append(f"- **特徵建構與候選事件註記**：`od_ratio_resid_z_24h` 與 `od_ratio_resid_z_168h` 先扣除僅於訓練期估計之 `(station, daytype, hour)` `od_ratio_t` 基準（主實驗 `spatial=True` 採 `src/41_spatial_features.py` 的實際出站對 OD 預期出站比 `(x + 10) / (od_t + 10)`，僅於缺少空間特徵時退回進出站比）再計算殘差，並進行嚴格因果的 trailing 滾動標準化（已通過起點後擾動檢查）；另檢視 `results/eda_event_candidates_unlisted.csv`（全期 37 筆場館尖峰候選），落於本次 6 個測試月內者共 6 筆（`2026-01` 5 筆：`2026-01-16/23/24` 南港展覽館、`2026-01-17` 昆陽、`2026-01-31` 台北小巨蛋；`2026-02` 1 筆：`2026-02-07` 昆陽），樣本量不足以單獨建立統計子集，故主表仍以未標記活動之非例行擁擠事件{f'（`n_nonroutine_no_ev` = {int(pb.n_nonroutine_no_ev):,}）' if pb is not None else ''}及 6 個月合併列評估。")
    lines.append("- **樣本數提醒**：下表已補上 `n_nonroutine_with_ev` 與 `n_nonroutine_no_ev`；多數月份有標記 `event_flag` 的非例行事件件數極少（個位數至二十餘件），單月比率波動大，解讀應以無活動標記組及 6 個月合併列為主。\n")
    lines.append("## 完整回測對照表\n")
    cols = [
        "period", "policy", "variant", "tau_star", "n_events", "prewarn_rate", "mean_lead_h",
        "missed_events", "fa_per_station_day", "n_nonroutine", "prewarn_nonroutine",
        "nonroutine_ci95", "delta_nr_vs_base", "delta_nr_ci95",
        "n_nonroutine_with_ev", "prewarn_nr_with_ev", "n_nonroutine_no_ev", "prewarn_nr_no_ev",
    ]
    lines.append(R.md_table(df[cols], "{:.4g}"))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="run 2026-09 and 2026-07 only")
    ap.add_argument("--threads", type=int, default=0, help="LightGBM num_threads (0 matches 40_crowd_lib.py default)")
    ap.add_argument("--use-cache", action="store_true", help="reuse cached validation/test score parquets in /tmp")
    args = ap.parse_args()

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
    bundles = []
    for ym in months:
        print(f"[SURGE] running fair comparison for {ym} (threads={args.threads})...", flush=True)
        m_rows, bnd = run_month_pair(
            panel_main, panel_hist, ym, ev_lookup, events_mode="auto", threads=args.threads, use_cache=args.use_cache
        )
        rows.extend(m_rows)
        bundles.append(bnd)
        s_row = [r for r in m_rows if r["policy"] == "min_cost_10:1" and r["variant"] == "I-unlisted-surge"][0]
        b_row = [r for r in m_rows if r["policy"] == "min_cost_10:1" and r["variant"] == "D-fair-base"][0]
        iso_row = [r for r in m_rows if r["policy"] == "same_fa_budget"][0]
        print(
            f"   {ym}: base_nr={b_row['prewarn_nonroutine']:.4f} | surge_nr={s_row['prewarn_nonroutine']:.4f} "
            f"| same_fa_nr={iso_row['prewarn_nonroutine']:.4f} (Δ={iso_row['delta_nr_vs_base']:+.4f} {iso_row['delta_nr_ci95']}, "
            f"fa/st/d={iso_row['fa_per_station_day']:.4f}, n_with_ev={iso_row['n_nonroutine_with_ev']})",
            flush=True,
        )

    rows.extend(_summarize_pooled(bundles))

    print("[SURGE] running events=None ablation on 2026-09...", flush=True)
    none_rows, _ = run_month_pair(
        panel_main, panel_hist, "2026-09", ev_lookup, events_mode="none", threads=args.threads, use_cache=args.use_cache
    )
    rows.extend(none_rows)

    df = pd.DataFrame(rows)
    out_csv = RESULTS / ("unlisted_surge_quick.csv" if args.quick else "unlisted_surge.csv")
    out_md = RESULTS / ("unlisted_surge_quick.md" if args.quick else "unlisted_surge.md")
    out_fig = FIGURES / ("unlisted_surge_quick.png" if args.quick else "unlisted_surge.png")
    df.to_csv(out_csv, index=False)

    plot_all_months(df, list(reversed(months)), out_fig)
    out_md.write_text(build_markdown(df, months, args.threads), encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {out_csv}, {out_md}, {out_fig}", flush=True)


if __name__ == "__main__":
    main()
