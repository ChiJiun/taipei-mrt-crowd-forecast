"""Service-hour and scale-free regression metrics with day-block bootstrap confidence intervals.

Why: the panel fills closed hours (01-05) with 0, about 19% of test rows, which every method predicts
almost perfectly, so the headline MAE understates the error during service. This script re-scores the
saved test predictions:
  * MAE on all hours (as in reg_main.csv) and on service hours only (hour not in 1-5);
  * RMSE, WAPE (= sum|e| / sum y) and MASE (MAE / in-sample MAE of last week's value, training period,
    service hours, pooled over stations) on service hours;
  * peak MAE (weekday 7, 8, 17, 18) and rain MAE (precip >= 1 mm) on service hours;
  * 95% CIs by resampling whole test days (cluster bootstrap, 2000 draws; hours of a day are correlated,
    so hour-level resampling would be too narrow);
  * paired MAE difference of every method minus LightGBM-B with the same day resamples: a CI that
    excludes 0 means the difference is not explained by which days happen to be in the test month.

Input: results/pred_reg_h{h}_{target}.parquet written by src/20_regression.py (gitignored, rerun it first).
       Optional: results/pred_ts_test_h{h}_{target}.parquet from src/30_timeseries.py (SARIMAX / Prophet),
       merged on (station, ts_target) when present.
Usage: python src/20_metrics_ci.py [--n-boot 2000]
Writes results/reg_metrics_ci.csv and results/reg_metrics_ci.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import PEAK_HOURS, RAIN_MM, RESULTS, TRAIN_END  # noqa: E402
from features import load_panel  # noqa: E402
from metrics import bootstrap_draws, cluster_ratio_ci, mase_scale, service_mask  # noqa: E402

REF = "LightGBM-B"
META = {"ts", "ts_target", "station", "y", "hour", "dow", "is_holiday", "daytype", "scale", "precip",
        "precip_prev1", "rain_onset", "rain_run", "event_flag"}
ORDER = ["Last Value", "Seasonal Naive", "Historical Average", "Prophet", "Prophet+AR", "SARIMAX", "LightGBM",
         "LightGBM-scaled", "LightGBM-B", "LightGBM-B (no weather)", "LightGBM-B (no events)",
         "LightGBM-B (L1 loss)"]


def load_preds(target: str, h: int) -> pd.DataFrame | None:
    f = RESULTS / f"pred_reg_h{h}_{target}.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    d["station"] = d["station"].astype(str)
    ft = RESULTS / f"pred_ts_test_h{h}_{target}.parquet"
    if ft.exists():
        ts = pd.read_parquet(ft)
        ts["station"] = ts["station"].astype(str)
        tcols = [c for c in ts.columns if c not in ("ts_target", "station", "y") and c not in d.columns]
        d = d.merge(ts[["ts_target", "station"] + tcols], on=["ts_target", "station"], how="left")
    return d


def fmt(p, lo, hi, nd=1, pct=False):
    if pct:
        return f"{100 * p:.{nd}f}% [{100 * lo:.{nd}f}, {100 * hi:.{nd}f}]"
    return f"{p:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def score(d: pd.DataFrame, target: str, h: int, scale: float, n_boot: int) -> list[dict]:
    methods = [m for m in ORDER if m in d.columns] + \
        [c for c in d.columns if c not in META and c not in ORDER]
    day_all = d["ts_target"].dt.normalize()
    codes_all, days = pd.factorize(day_all, sort=True)
    draws = bootstrap_draws(len(days), n_boot)          # one resample matrix for every method -> paired
    svc = service_mask(d)
    peak = svc & d["hour"].isin(PEAK_HOURS).to_numpy() & (d["is_holiday"] == 0).to_numpy()
    rain = svc & (d["precip"] >= RAIN_MM).to_numpy() if "precip" in d else np.zeros(len(d), bool)
    y = d["y"].to_numpy(float)
    ones = np.ones(len(d))
    ae_ref = np.abs(d[REF].to_numpy(float) - y) if REF in d else None
    rows = []
    for m in methods:
        p = d[m].to_numpy(float)
        if np.isnan(p).any():          # e.g. TS predictions only for a subset of stations
            continue
        e = p - y
        ae = np.abs(e)
        r = {"target": target, "horizon": h, "method": m}
        r["MAE_all"], r["MAE_all_lo"], r["MAE_all_hi"] = cluster_ratio_ci(ae, ones, codes_all, draws)
        s = svc
        r["MAE"], r["MAE_lo"], r["MAE_hi"] = cluster_ratio_ci(ae[s], ones[s], codes_all[s], draws)
        mse = cluster_ratio_ci(e[s] ** 2, ones[s], codes_all[s], draws)
        r["RMSE"], r["RMSE_lo"], r["RMSE_hi"] = (float(np.sqrt(v)) for v in mse)
        r["WAPE"], r["WAPE_lo"], r["WAPE_hi"] = cluster_ratio_ci(ae[s], y[s], codes_all[s], draws)
        r["MASE"], r["MASE_lo"], r["MASE_hi"] = (v / scale for v in (r["MAE"], r["MAE_lo"], r["MAE_hi"]))
        r["peak_MAE"], r["peak_MAE_lo"], r["peak_MAE_hi"] = cluster_ratio_ci(ae[peak], ones[peak], codes_all[peak],
                                                                             draws)
        if rain.any():
            r["rain_MAE"], r["rain_MAE_lo"], r["rain_MAE_hi"] = cluster_ratio_ci(ae[rain], ones[rain],
                                                                                 codes_all[rain], draws)
            r["rain_hours"] = int(d.loc[rain, "ts_target"].nunique())
            r["rain_days"] = int(np.unique(codes_all[rain]).size)
        if ae_ref is not None and m != REF:
            diff = ae[s] - ae_ref[s]
            r["dMAE_vs_B"], r["dMAE_lo"], r["dMAE_hi"] = cluster_ratio_ci(diff, ones[s], codes_all[s], draws)
            r["dMAE_significant"] = bool(r["dMAE_lo"] > 0 or r["dMAE_hi"] < 0)
            r["share_days_B_better"] = float(np.mean(
                np.bincount(codes_all[s], weights=diff, minlength=len(days)) > 0))
            for name, msk in (("peak", peak), ("rain", rain)):     # paired difference on the subsets too
                if msk.any():
                    dd = ae[msk] - ae_ref[msk]
                    r[f"{name}_dMAE_vs_B"], r[f"{name}_dMAE_lo"], r[f"{name}_dMAE_hi"] = \
                        cluster_ratio_ci(dd, ones[msk], codes_all[msk], draws)
        r["n_rows_service"] = int(s.sum())
        r["n_days"] = len(days)
        rows.append(r)
    return rows


def to_md(df: pd.DataFrame) -> str:
    out = []
    for (tgt, h), g in df.groupby(["target", "horizon"], sort=False):
        out.append(f"### {'進站' if tgt == 'entries' else '出站'} t+{h}（測試集 2026-09，營運時段）\n")
        out.append("| 方法 | MAE（全部時段） | MAE（營運時段） | WAPE | MASE | 尖峰 MAE | 雨天 MAE | 相對 LightGBM-B 的 ΔMAE |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in g.itertuples():
            dm = "—" if pd.isna(getattr(r, "dMAE_vs_B", np.nan)) else \
                fmt(r.dMAE_vs_B, r.dMAE_lo, r.dMAE_hi, 2) + (" *" if r.dMAE_significant else "")
            rain = fmt(r.rain_MAE, r.rain_MAE_lo, r.rain_MAE_hi) if "rain_MAE" in g and not pd.isna(r.rain_MAE) else "—"
            out.append(f"| {r.method} | {r.MAE_all:.1f} | {fmt(r.MAE, r.MAE_lo, r.MAE_hi)} | "
                       f"{fmt(r.WAPE, r.WAPE_lo, r.WAPE_hi, 1, pct=True)} | {fmt(r.MASE, r.MASE_lo, r.MASE_hi, 3)} | "
                       f"{fmt(r.peak_MAE, r.peak_MAE_lo, r.peak_MAE_hi)} | {rain} | {dm} |")
        out.append("")
        if "rain_dMAE_vs_B" in g:
            out.append(f"相對 LightGBM-B 的成對 ΔMAE（尖峰／雨天子集；雨天 {int(g.rain_hours.iloc[0])} 小時、"
                       f"分布在 {int(g.rain_days.iloc[0])} 天）：\n")
            out.append("| 方法 | 尖峰 ΔMAE | 雨天 ΔMAE |")
            out.append("|---|---:|---:|")
            for r in g.itertuples():
                if r.method == REF:
                    continue
                cells = []
                for name in ("peak", "rain"):
                    v, lo, hi = (getattr(r, f"{name}_dMAE{suf}") for suf in ("_vs_B", "_lo", "_hi"))
                    sig = " *" if (lo > 0 or hi < 0) else ""
                    cells.append(fmt(v, lo, hi, 2) + sig)
                out.append(f"| {r.method} | {cells[0]} | {cells[1]} |")
            out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    panel = load_panel()
    rows, scales = [], {}
    for target in ("entries", "exits"):
        scales[target] = mase_scale(panel, target, TRAIN_END)
        for h in (1, 2):
            d = load_preds(target, h)
            if d is None:
                print(f"!! pred_reg_h{h}_{target}.parquet missing: run `python src/20_regression.py` first")
                continue
            rows += score(d, target, h, scales[target], a.n_boot)
            print(f"{target} h={h}: {len(d)} rows", flush=True)
    if not rows:
        sys.exit("no predictions found")
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RESULTS / "reg_metrics_ci.csv", index=False)
    hdr = [
        "# 迴歸指標：營運時段、尺度無關指標與以日為單位的 bootstrap 信賴區間", "",
        "- 資料：`results/pred_reg_h{h}_{target}.parquet`（`src/20_regression.py` 的測試集預測，2026-09）。",
        "- **營運時段**＝目標小時不在 1–5 時。面板把停駛時段補 0，約占測試列的 19%，任何方法都幾乎猜中，"
        "會讓「全部時段」MAE 偏低約 20%；相對改善比例不受影響。",
        "- **WAPE**＝Σ|誤差| ÷ Σ實際值；**MASE**＝MAE ÷ 訓練期「上週同時段」預測的 MAE（營運時段、全站合併；"
        f"進站 {scales.get('entries', float('nan')):.1f}、出站 {scales.get('exits', float('nan')):.1f} 人次），"
        "< 1 代表優於上週同時段。",
        "- 尖峰＝平日 7、8、17、18 時；雨天＝目標小時降雨 ≥ 1 mm（測試月雨天小時很少且集中在少數幾天，區間很寬）。",
        f"- 方括號為 95% 信賴區間：以「測試日」為單位重抽 {a.n_boot} 次（cluster bootstrap），"
        "同一組重抽套用到所有方法，因此 ΔMAE 是成對比較；`*` 表示區間不含 0。",
        "- ΔMAE = 該方法 − LightGBM-B（營運時段），正值代表比 LightGBM-B 差。", ""]
    (RESULTS / "reg_metrics_ci.md").write_text("\n".join(hdr) + to_md(df), encoding="utf-8")
    cols = ["target", "horizon", "method", "MAE_all", "MAE", "MAE_lo", "MAE_hi", "WAPE", "MASE", "dMAE_vs_B",
            "dMAE_lo", "dMAE_hi"]
    print(df[[c for c in cols if c in df]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
