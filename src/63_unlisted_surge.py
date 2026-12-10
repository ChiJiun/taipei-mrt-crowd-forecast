"""Workstream I (Issue #13): Real-time Unlisted Surge / Non-routine Event Detection Features.

Reuses src/40_crowd_lib.py, src/41_spatial_features.py, and src/43_alert_backtest.py
without modifying shared files. Builds strictly causal (<= t) real-time overflow/surge
signals without any pre-announced event list:
  - od_ratio_z_24h: rolling z-score of od_ratio_t over past 24h per station
  - od_ratio_z_168h: rolling z-score of od_ratio_t over past 168h per station
  - surge_consec_h: consecutive hours at <= t where od_ratio_t > 1.25 or exits_t / (hist_avg_t + 10) > 1.35
  - exits_entry_asym: (exits_t - entries_t) / (entries_t + 20.0) arrival-minus-departure asymmetry
  - surge_step_1h: 1-hour jump in exits_t / (hist_avg_t + 10) from t-1 to t

Evaluates event-level replay backtest (cost ratio 10:1) on 2026-09 and 2026-07,
comparing against D-baseline (results/clf_backtest.csv).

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
from features import load_panel  # noqa: E402
from plotting import plt  # noqa: E402

lib = importlib.import_module("40_crowd_lib")
SP = importlib.import_module("41_spatial_features")
AB = importlib.import_module("43_alert_backtest")


def add_surge_features(fr: pd.DataFrame, panel: pd.DataFrame, h: int, train_end: str) -> pd.DataFrame:
    """Attach strictly causal (<= origin t) unlisted surge & overflow signals."""
    fr = fr.copy()
    p_map = panel.set_index(["ts", "station"])
    # Ensure origin entries/exits are aligned with fr['ts']
    idx = pd.MultiIndex.from_frame(fr[["ts", "station"]])
    e_t = pd.to_numeric(p_map["entries"].reindex(idx), errors="coerce").to_numpy(dtype="float64")
    x_t = pd.to_numeric(p_map["exits"].reindex(idx), errors="coerce").to_numpy(dtype="float64")
    fr["orig_entries_t"] = e_t
    fr["orig_exits_t"] = x_t

    if "od_ratio_t" not in fr.columns:
        fr["od_ratio_t"] = (x_t + 10.0) / (e_t + 10.0)

    ha_ref = np.maximum(fr["hist_avg"].to_numpy(dtype="float64"), 10.0)
    ex_rel = (x_t + 10.0) / (ha_ref + 10.0)
    fr["exits_rel_ha"] = ex_rel.astype("float32")
    fr["exits_entry_asym"] = ((x_t - e_t) / (e_t + 20.0)).astype("float32")

    # Sort by station, ts to compute strictly causal rolling & consecutive features
    orig_order = np.arange(len(fr))
    fr["_ord"] = orig_order
    fr = fr.sort_values(["station", "ts"], kind="stable").reset_index(drop=True)

    g_odr = fr.groupby("station", observed=True)["od_ratio_t"]
    m24 = g_odr.transform(lambda s: s.rolling(24, min_periods=3).mean())
    sd24 = g_odr.transform(lambda s: s.rolling(24, min_periods=3).std()).replace(0, np.nan)
    fr["od_ratio_z_24h"] = ((fr["od_ratio_t"] - m24) / sd24).fillna(0.0).clip(-5.0, 8.0).astype("float32")

    m168 = g_odr.transform(lambda s: s.rolling(168, min_periods=6).mean())
    sd168 = g_odr.transform(lambda s: s.rolling(168, min_periods=6).std()).replace(0, np.nan)
    fr["od_ratio_z_168h"] = ((fr["od_ratio_t"] - m168) / sd168).fillna(0.0).clip(-5.0, 8.0).astype("float32")

    fr["surge_step_1h"] = fr.groupby("station", observed=True)["exits_rel_ha"].diff().fillna(0.0).clip(-3.0, 5.0).astype("float32")

    is_surge = ((fr["od_ratio_t"] > 1.25) | (fr["exits_rel_ha"] > 1.35)).astype(int)
    grp_break = (is_surge != is_surge.groupby(fr["station"], observed=True).shift(1)).cumsum()
    run_len = is_surge.groupby([fr["station"], grp_break], observed=True).cumsum()
    fr["surge_consec_h"] = (run_len * is_surge).astype("float32")

    fr = fr.sort_values("_ord", kind="stable").drop(columns=["_ord"]).reset_index(drop=True)
    return fr


def run_month_backtest(
    panel_main: pd.DataFrame,
    panel_hist: pd.DataFrame,
    ym: str,
    use_surge: bool,
    base_bt: pd.DataFrame,
    lgb_clf_params: dict,
) -> dict:
    """Run 10:1 event-level replay backtest for a target test month (2026-09 or 2026-07)."""
    if ym == "2026-09":
        src_panel = panel_main
        train_end = TRAIN_END
        valid_bounds = (VALID_START, VALID_END)
        test_bounds = (TEST_START, TEST_END)
        od_start = None
        cache_name = "tot"
    else:
        src_panel = panel_hist
        p = pd.Period(ym, "M")
        train_end = str((p - 2).end_time.floor("h"))
        valid_bounds = AB.month_bounds(str(p - 1))
        test_bounds = AB.month_bounds(ym)
        od_start = "202510"
        cache_name = None

    thr = lib.crowd_thresholds(src_panel, train_end=train_end)
    out = {}
    orig_params = dict(lib.LGB_CLF)
    lib.LGB_CLF.update(lgb_clf_params)
    try:
        for h in (1, 2):
            fr = lib.total_frame(
                src_panel, h=h, spatial=True, train_end=train_end, od_start_ym=od_start, cache=cache_name
            )
            if use_surge:
                fr = add_surge_features(fr, src_panel, h=h, train_end=train_end)
            fr["crowd_thr"] = fr["station"].map(thr).astype(float)
            fr["label"] = (fr["y"] >= fr["crowd_thr"]).astype(int)
            tr, va, te = lib.split(fr, train_end=train_end, valid=valid_bounds, test=test_bounds)
            cols = lib.base_cols(fr) + lib.spatial_cols(fr)
            if use_surge:
                surge_cols = [
                    "orig_entries_t", "orig_exits_t", "exits_rel_ha", "exits_entry_asym",
                    "od_ratio_z_24h", "od_ratio_z_168h", "surge_step_1h", "surge_consec_h",
                ]
                cols = cols + [c for c in surge_cols if c in fr.columns and c not in cols]

            m = lib.fit_clf(tr, va, cols, mode=AB.CLF_MODE)
            for part, d in (("valid", va), ("test", te)):
                s = d[["station", "ts_target", "label"]].copy()
                s[f"p{h}"] = lib.pred_clf(m, d, cols)
                if h == 1:
                    s["routine"] = (d["hist_avg"] >= d["crowd_thr"]).astype(int).to_numpy()
                out[(part, h)] = s
    finally:
        lib.LGB_CLF.clear()
        lib.LGB_CLF.update(orig_params)

    va_df = out[("valid", 1)].merge(
        out[("valid", 2)][["station", "ts_target", "p2"]], on=["station", "ts_target"], how="inner"
    ).sort_values(["station", "ts_target"]).reset_index(drop=True)
    te_df = out[("test", 1)].merge(
        out[("test", 2)][["station", "ts_target", "p2"]], on=["station", "ts_target"], how="inner"
    ).sort_values(["station", "ts_target"]).reset_index(drop=True)

    ev_va, ev_te = AB.events_of(va_df), AB.events_of(te_df)
    best_tau, best_cost = 0.2, float("inf")
    for tau in AB.TAUS:
        r_va = AB.evaluate(va_df, tau, ev=ev_va)
        c = 10 * r_va["missed_events"] + r_va["false_alarm_hours"]
        if c < best_cost:
            best_cost, best_tau = c, float(tau)
    r_te = AB.evaluate(te_df, best_tau, ev=ev_te)

    # Also grab baseline row from committed results/clf_backtest.csv
    b_sub = base_bt[(base_bt["period"] == ym) & (base_bt["policy"] == "min cost 10:1 (valid)")]
    base_nonroutine = float(b_sub["prewarn_nonroutine"].iloc[0]) if len(b_sub) else np.nan
    base_prewarn = float(b_sub["prewarn_rate"].iloc[0]) if len(b_sub) else np.nan
    base_fa = float(b_sub["fa_per_station_day"].iloc[0]) if len(b_sub) else np.nan
    base_tau = float(b_sub["tau1"].iloc[0]) if len(b_sub) else np.nan

    return {
        "period": ym,
        "variant": "I-unlisted-surge" if use_surge else "D-spatial-ref",
        "tau_star": best_tau,
        "base_tau": base_tau,
        "n_events": r_te["n_events"],
        "prewarn_rate": r_te["prewarn_rate"],
        "base_prewarn_rate": base_prewarn,
        "mean_lead_h": r_te["mean_lead_h"],
        "missed_events": r_te["missed_events"],
        "fa_per_station_day": r_te["fa_per_station_day"],
        "base_fa_per_station_day": base_fa,
        "n_nonroutine": r_te["n_nonroutine"],
        "prewarn_nonroutine": r_te["prewarn_nonroutine"],
        "base_prewarn_nonroutine": base_nonroutine,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="run 2026-09 only")
    args = ap.parse_args()

    t0 = time.time()
    panel_main = load_panel(hist=False)
    panel_hist = load_panel(hist=True) if not args.quick else panel_main
    base_bt = pd.read_csv(RESULTS / "clf_backtest.csv")

    lgb_clf_fast = {
        "learning_rate": 0.08,
        "num_leaves": 63,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbose": -1,
        "num_threads": 4,
    }

    months = ["2026-09"] if args.quick else ["2026-09", "2026-07"]
    rows = []
    for ym in months:
        print(f"[SURGE] running {ym} with real-time surge features...", flush=True)
        r_surge = run_month_backtest(panel_main, panel_hist, ym, use_surge=True, base_bt=base_bt, lgb_clf_params=lgb_clf_fast)
        rows.append(r_surge)
        print(f"   {ym}: prewarn={r_surge['prewarn_rate']:.4f} (base={r_surge['base_prewarn_rate']:.4f}) | "
              f"nonroutine={r_surge['prewarn_nonroutine']:.4f} (base={r_surge['base_prewarn_nonroutine']:.4f}) | "
              f"fa/st/d={r_surge['fa_per_station_day']:.4f} (base={r_surge['base_fa_per_station_day']:.4f})", flush=True)

    df = pd.DataFrame(rows)
    out_csv = RESULTS / ("unlisted_surge_quick.csv" if args.quick else "unlisted_surge.csv")
    out_md = RESULTS / ("unlisted_surge_quick.md" if args.quick else "unlisted_surge.md")
    out_fig = FIGURES / ("unlisted_surge_quick.png" if args.quick else "unlisted_surge.png")

    df.to_csv(out_csv, index=False)

    # Plot comparison vs D-baseline (cost ratio 10:1)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.arange(len(df))
    w = 0.35
    axes[0].bar(x - w / 2, df["base_prewarn_nonroutine"], width=w, label="D-baseline 非例行偵測率", color="#9aa5b1")
    axes[0].bar(x + w / 2, df["prewarn_nonroutine"], width=w, label="I-unlisted-surge 非例行偵測率", color="#1b7837")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["period"])
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("非例行事件提前偵測率")
    axes[0].set_title("非例行事件提前偵測率對比（成本比 10:1）")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w / 2, df["base_fa_per_station_day"], width=w, label="D-baseline 誤報／站／日", color="#9aa5b1")
    axes[1].bar(x + w / 2, df["fa_per_station_day"], width=w, label="I-unlisted-surge 誤報／站／日", color="#2166ac")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["period"])
    axes[1].set_ylabel("每站每日誤報時數")
    axes[1].set_title("每站每日誤報率對比（越低越好）")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)

    md_lines = [
        "# 工作流 I：未登錄活動與即時異常溢流特徵回測（2026-09 與 2026-07，成本比 10:1）\n",
        "無需事前活動清單，僅使用 $\\le t$ 已觀測資料建構 `od_ratio_z_24h`、`od_ratio_z_168h`、`surge_consec_h`、`exits_entry_asym` 與 `surge_step_1h`。\n",
        lib.to_md(df),
    ]
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {out_csv}, {out_md}, {out_fig}", flush=True)


if __name__ == "__main__":
    main()
