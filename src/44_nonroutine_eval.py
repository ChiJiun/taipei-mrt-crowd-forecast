"""Crowd warning: scores on non-routine crowding and the network-wide alert load.

About 90% of crowded station-hours are recurring peaks that the historical average (HA) already flags,
so AUC / AP / Precision over all hours mostly measure "the peak comes every weekday". This script
separates the two (it does not overwrite the results of 42 / 43):

Part A, hour level (t+1, test 2026-09, same features / models / threshold rule as 42_crowd_main):
  routine hour     = HA alone would flag it (HA score >= the label's threshold, i.e. HA ratio >= 1)
  non-routine hour = everything else; positives here are crowding the HA cannot foresee.
  For HistAvg, LightGBM regression / threshold and the LightGBM classifier (relative and dual labels):
  AP, Precision, Recall, F1 and alert counts on all / routine / non-routine hours. The decision threshold
  is still chosen once on the whole validation month (Recall >= 0.7), as deployed.

Part B, alert replay (policies of 43_alert_backtest: hour Recall >= 0.7 and min cost 5/10/20:1, tau chosen
  on the validation month): network-wide alert load per day instead of per station-day:
  alert hours, false-alarm hours (median / P90 / max over days), alert episodes (consecutive flagged hours
  of a station) and false episodes (no crowded hour inside), and the same for non-routine alerts (hours the
  HA would not flag), with their precision. Main split by default; --full adds the rolling folds of 43
  (2026-01, -02, -04, -06, -07).

Usage: python src/44_nonroutine_eval.py [--full] [--skip-hour]
Outputs results/clf_nonroutine.csv, results/clf_alert_load.csv, results/clf_nonroutine.md
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import RESULTS, TEST_END, TEST_START, TRAIN_END, VALID_END, VALID_START  # noqa: E402
from features import load_panel  # noqa: E402
from metrics import pick_threshold  # noqa: E402

lib = importlib.import_module("40_crowd_lib")
C42 = importlib.import_module("42_crowd_main")
B43 = importlib.import_module("43_alert_backtest")
LABELS = {"relative": "label", "dual": "label_dual"}


# --------------------------------------------------------------------------- Part A
def subset_metrics(y, s, thr):
    m = C42.safe_metrics(y, s, thr)
    pred = s >= thr
    m.update(positives=int(y.sum()), n=int(len(y)), n_alerts=int(pred.sum()),
             true_alerts=int((pred & (y == 1)).sum()))
    return m


def part_a(panel) -> pd.DataFrame:
    thr_rel, A = lib.crowd_thresholds(panel), lib.abs_threshold(panel)
    fr = C42.add_labels(lib.total_frame(panel, h=1, spatial=True, cache="tot"), thr_rel, A)
    tr, va, te = lib.split(fr)
    cols = lib.base_cols(fr) + lib.spatial_cols(fr)
    reg = lib.fit_scaled_reg(tr, va, cols)
    reg_va, reg_te = lib.pred_scaled(reg, va, cols), lib.pred_scaled(reg, te, cols)
    rows = []
    for name, col in LABELS.items():
        clf = lib.fit_clf(tr, va, cols, label=col, mode="none")
        S_va = {"HistAvg": C42.ratio_score(va.hist_avg.to_numpy(), va, name, A),
                "LGB-reg/thr": C42.ratio_score(reg_va, va, name, A), "LGB-clf": lib.pred_clf(clf, va, cols)}
        S_te = {"HistAvg": C42.ratio_score(te.hist_avg.to_numpy(), te, name, A),
                "LGB-reg/thr": C42.ratio_score(reg_te, te, name, A), "LGB-clf": lib.pred_clf(clf, te, cols)}
        routine = S_te["HistAvg"] >= 1.0          # HA alone exceeds this label's threshold
        yv, yt = va[col].to_numpy(), te[col].to_numpy()
        for meth in S_te:
            t = pick_threshold(yv, S_va[meth], 0.7)
            for subset, mk in (("全部", np.ones(len(te), bool)), ("例行（HA 會超過門檻）", routine),
                               ("非例行（HA 不會超過門檻）", ~routine)):
                rows.append({"label": name, "method": meth, "subset": subset,
                             **subset_metrics(yt[mk], S_te[meth][mk], t)})
        print(pd.DataFrame([r for r in rows if r["label"] == name]).to_string(index=False), flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Part B
def alert_load(df: pd.DataFrame, t1: float, t2: float) -> dict:
    """Network-wide alert load of the policy flag(k) = p1(k-1) >= t1 or p2(k-2) >= t2."""
    df = df.sort_values(["station", "ts_target"]).reset_index(drop=True)
    flag = (df["p1"].to_numpy() >= t1) | (df["p2"].to_numpy() >= t2)
    y = df["label"].to_numpy() == 1
    rt = df["routine"].to_numpy() == 1
    day = df["ts_target"].dt.normalize()
    n_days, n_st = day.nunique(), df["station"].nunique()
    fa_day = pd.Series(flag & ~y).groupby(day).sum()
    # episodes: consecutive flagged hours of a station
    st = df["station"].astype(str).to_numpy()
    cont = np.r_[False, (st[1:] == st[:-1]) & (np.diff(df["ts_target"].to_numpy()) == np.timedelta64(1, "h"))]
    start = flag & ~(np.r_[False, flag[:-1]] & cont)
    eid = np.cumsum(start)[flag]
    ep = pd.DataFrame({"eid": eid, "y": y[flag], "rt": rt[flag]}).groupby("eid").agg(hit=("y", "max"),
                                                                                     any_rt=("rt", "max"))
    nr_ep = ep[~ep.any_rt]
    nr = flag & ~rt
    return {"n_days": n_days, "n_stations": n_st,
            "alert_hours_per_day": round(flag.sum() / n_days, 1),
            "fa_hours_per_day": round((flag & ~y).sum() / n_days, 1),
            "fa_hours_day_median": float(fa_day.median()), "fa_hours_day_p90": float(fa_day.quantile(0.9)),
            "fa_hours_day_max": int(fa_day.max()),
            "alert_episodes_per_day": round(len(ep) / n_days, 1),
            "fa_episodes_per_day": round(int((~ep.hit).sum()) / n_days, 1),
            "episode_precision": round(float(ep.hit.mean()), 4) if len(ep) else np.nan,
            "routine_alert_share": round(float((flag & rt).sum() / max(flag.sum(), 1)), 4),
            "nonroutine_alert_hours_per_day": round(nr.sum() / n_days, 1),
            "nonroutine_fa_hours_per_day": round((nr & ~y).sum() / n_days, 1),
            "nonroutine_hour_precision": round(float((nr & y).sum() / max(nr.sum(), 1)), 4),
            "nonroutine_hour_recall": round(float((nr & y).sum() / max((~rt & y).sum(), 1)), 4),
            "nonroutine_episodes_per_day": round(len(nr_ep) / n_days, 1),
            "nonroutine_episode_precision": round(float(nr_ep.hit.mean()), 4) if len(nr_ep) else np.nan}


def policies(va: pd.DataFrame) -> list[tuple[str, float, float]]:
    """Same tau selection as 43_alert_backtest.run_period (on the validation month)."""
    pols = [("hour Recall≥0.7 (valid)", pick_threshold(va.label, va.p1, 0.7), pick_threshold(va.label, va.p2, 0.7))]
    ev_va = B43.events_of(va)
    sweep = {tau: B43.evaluate(va, tau, ev=ev_va) for tau in B43.TAUS}
    for ratio in B43.RATIOS:
        costs = {tau: ratio * r["missed_events"] + r["false_alarm_hours"] for tau, r in sweep.items()}
        tau = min(costs, key=costs.get)
        pols.append((f"min cost {ratio}:1 (valid)", tau, tau))
    return pols


def part_b_period(name, va, te) -> list[dict]:
    ev_te = B43.events_of(te)
    rows = []
    for pol, t1, t2 in policies(va):
        r = B43.evaluate(te, t1, t2, ev=ev_te)
        keep = {k: r[k] for k in ("n_events", "prewarn_rate", "n_nonroutine", "prewarn_nonroutine",
                                  "false_alarm_hours", "fa_per_station_day", "hour_precision", "hour_recall")}
        rows.append({"period": name, "policy": pol, "tau1": t1, "tau2": t2, **keep, **alert_load(te, t1, t2)})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    return rows


def part_b(panel, full: bool) -> pd.DataFrame:
    rows = []
    va, te = B43.fold_scores(panel, TRAIN_END, (VALID_START, VALID_END), (TEST_START, TEST_END), cache="tot")
    rows += part_b_period("2026-09", va, te)
    if full:
        hist = load_panel(hist=True)
        for ym in ("2026-01", "2026-02", "2026-04", "2026-06", "2026-07"):
            p = pd.Period(ym, "M")
            train_end = str((p - 2).end_time.floor("h"))
            print(f"period {ym}: train <= {train_end}", flush=True)
            va, te = B43.fold_scores(hist, train_end, B43.month_bounds(str(p - 1)), B43.month_bounds(ym),
                                     od_start_ym="202510")
            rows += part_b_period(ym, va, te)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- report
def md(a: pd.DataFrame | None, b: pd.DataFrame) -> str:
    out = ["# 擁擠預警：非例行擁擠與全網預警負擔", "",
           "- **例行／非例行**：Historical Average（站 × 日別 × 小時的訓練期平均）單獨就會超過門檻的小時為「例行」，"
           "其餘為「非例行」。非例行的正類是歷史平均預料不到的擁擠（活動、天氣、連假前後等）。",
           "- 決策門檻與 `42_crowd_main`／`43_alert_backtest` 相同：都在驗證月（2026-08 或各折前一個月）選定，"
           "只是把測試集拆成子集計分。", ""]
    if a is not None:
        out += ["## A. 小時層級（t+1，測試集 2026-09；門檻＝驗證集 Recall ≥ 0.7）", "",
                "| 標籤 | 方法 | 子集 | 正類 | 預警數 | AP | Precision | Recall | F1 |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in a.itertuples():
            f = lambda v: "—" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
            out.append(f"| {r.label} | {r.method} | {r.subset} | {r.positives} | {r.n_alerts} | {f(r.AP)} | "
                       f"{f(r.Precision)} | {f(r.Recall)} | {f(r.F1)} |")
        out.append("")
    out += ["## B. 預警回放：全網每日預警負擔", "",
            "預警規則同 `43_alert_backtest`：目標小時 k 只要 p₁(k−1) ≥ τ₁ 或 p₂(k−2) ≥ τ₂ 就發出預警。"
            "「預警段」＝同站連續預警的小時合併為一段；段內沒有任何擁擠小時即為誤報段。", "",
            "| 測試月 | 規則 | 事件偵測率 | 非例行事件偵測率 | 預警小時／日 | 誤報小時／日（中位數／P90／最大） | "
            "預警段／日 | 誤報段／日 | 預警段 Precision | 例行預警占比 | 非例行預警小時／日 | 非例行 Precision | 非例行 Recall |",
            "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in b.itertuples():
        out.append(f"| {r.period} | {r.policy} | {r.prewarn_rate:.1%} | {r.prewarn_nonroutine:.1%} | "
                   f"{r.alert_hours_per_day:.0f} | {r.fa_hours_per_day:.0f}（{r.fa_hours_day_median:.0f}／"
                   f"{r.fa_hours_day_p90:.0f}／{r.fa_hours_day_max}） | {r.alert_episodes_per_day:.0f} | "
                   f"{r.fa_episodes_per_day:.0f} | {r.episode_precision:.3f} | {r.routine_alert_share:.1%} | "
                   f"{r.nonroutine_alert_hours_per_day:.0f} | {r.nonroutine_hour_precision:.3f} | "
                   f"{r.nonroutine_hour_recall:.3f} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also the rolling folds of 43_alert_backtest")
    ap.add_argument("--skip-hour", action="store_true", help="skip part A (reuse results/clf_nonroutine.csv)")
    args = ap.parse_args()
    panel = load_panel()
    if args.skip_hour and (RESULTS / "clf_nonroutine.csv").exists():
        a = pd.read_csv(RESULTS / "clf_nonroutine.csv")
    else:
        a = part_a(panel)
        a.to_csv(RESULTS / "clf_nonroutine.csv", index=False)
    b = part_b(panel, args.full)
    b.to_csv(RESULTS / "clf_alert_load.csv", index=False)
    (RESULTS / "clf_nonroutine.md").write_text(md(a, b), encoding="utf-8")


if __name__ == "__main__":
    main()
