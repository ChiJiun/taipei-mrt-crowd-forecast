"""Build dashboard/index.html: a single self-contained offline HTML (Issue #19, v2-I, v1 demo data).

Everything the page needs (CSS, JS, SVG drawing code and data) is inlined; the page makes no network
request. Large numeric arrays are stored as gzip + base64 typed arrays and decoded in the browser
with the built-in DecompressionStream API.

Data actually embedded (no value is synthesised; periods without hourly model output show observed
values only and say so):
  * 2026-09 (v1 test month): observed entries / exits, LightGBM-B t+1 / t+2 predictions
    (results/pred_reg_h{h}_{target}.parquet), historical-average profile, crowd classifier scores
    p1 / p2 with label and routine flag (results/clf_backtest_scores_2026-09.parquet), the four
    validation-selected alert thresholds (results/clf_backtest.csv), quantile intervals when
    results/pred_quantile_h{h}_{target}.parquet exists, and the Link Load assignment of observed and
    predicted entries (results/link_load_2026-09.parquet).
  * 2026-07 (typhoon 7/10-11) and New Year 2025-12-30..2026-01-03: observed values, the fold's crowd
    thresholds and historical average, and the event-level replay outcome of
    results/clf_backtest_events.parquet (hourly scores were not saved by 43_alert_backtest).
  * Listed events (data/external/events.csv + events_station_hour.csv) and summary tables
    (results/reg_metrics_ci.csv, clf_backtest.csv, clf_alert_load.csv, clf_nonroutine.csv).

Usage:
  python src/20_regression.py           # once, writes the gitignored results/pred_reg_*.parquet
  python dashboard/build_dashboard.py   # -> dashboard/index.html
"""
from __future__ import annotations

import base64
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import EXTERNAL, RESULTS, TRAIN_END  # noqa: E402
from features import load_calendar, load_panel  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template.html"
OUT = HERE / "index.html"

LINE_COLORS = {"BL": "#0a6fc2", "BR": "#a8722a", "R": "#d7263d", "R-XB": "#f07b8a", "G": "#13875c",
               "G-XB": "#62b98f", "O": "#f2a20c", "O-LZ": "#f6c35a", "Y": "#c9a900"}
LINE_ORDER = ["BL", "BR", "R", "R-XB", "G", "G-XB", "O", "O-LZ", "Y"]
SCORE_SCALE = 10000          # classifier scores stored as uint16 = round(p * 10000)


# --------------------------------------------------------------------------- encoding helpers
def pack(arr: np.ndarray, dtype: str) -> dict:
    """gzip + base64 a numeric array (C order) for the browser; NaN -> sentinel (max value)."""
    a = np.asarray(arr, dtype="float64")
    info = np.iinfo(dtype)
    sentinel = info.max
    out = np.where(np.isfinite(a), np.clip(np.rint(a), info.min, info.max - 1), sentinel).astype(dtype)
    raw = gzip.compress(out.tobytes(order="C"), compresslevel=9, mtime=0)
    return {"dtype": dtype, "shape": list(out.shape), "missing": int(sentinel),
            "b64": base64.b64encode(raw).decode("ascii")}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------------- network
def network(stations: list[str]) -> dict:
    sl = pd.read_csv(EXTERNAL / "station_line_seq.csv")
    phys_of = {}
    for r in sl.drop_duplicates("station").itertuples():
        for p in str(r.panel_stations).split(";"):
            phys_of[p] = r.station
    missing = [s for s in stations if s not in phys_of]
    if missing:
        raise SystemExit(f"stations missing from station_line_seq.csv: {missing}")
    lines = []
    for code in LINE_ORDER:
        g = sl[sl.line == code].sort_values("seq")
        lines.append({"code": code, "name": g.line_name.iloc[0], "color": LINE_COLORS[code],
                      "stations": g.station.tolist()})
    phys_names = sorted(set(phys_of[s] for s in stations) | set(sl.station))
    idx = {s: i for i, s in enumerate(stations)}
    phys = []
    for p in phys_names:
        rows = sl[sl.station == p]
        phys.append({"name": p, "panel": [idx[s] for s in stations if phys_of[s] == p],
                     "lines": sorted(rows.line.unique().tolist(), key=LINE_ORDER.index),
                     "transfer": int(rows.is_transfer.max())})
    return {"lines": lines, "phys": phys, "phys_of_panel": [phys_of[s] for s in stations]}


# --------------------------------------------------------------------------- per-scenario arrays
def hist_avg(panel: pd.DataFrame, train_end: str, col: str) -> pd.DataFrame:
    """Training-only mean by (station, is_holiday, hour) -- same definition as features.make_features."""
    cal = load_calendar().set_index("date")["is_holiday"]
    m = panel["ts"] <= train_end
    d = pd.DataFrame({"station": panel.loc[m, "station"].astype(str),
                      "hol": panel.loc[m, "ts"].dt.normalize().map(cal).fillna(False).astype(int),
                      "hour": panel.loc[m, "ts"].dt.hour, "v": panel.loc[m, col].astype(float)})
    return d.groupby(["station", "hol", "hour"])["v"].mean().rename(f"ha_{col}").reset_index()


def crowd_thr(panel: pd.DataFrame, train_end: str) -> pd.Series:
    m = panel["ts"] <= train_end
    tot = panel.loc[m, "entries"] + panel.loc[m, "exits"]
    return tot.groupby(panel.loc[m, "station"].astype(str)).quantile(0.95)


def grid(stations: list[str], start: str, end: str) -> tuple[pd.DatetimeIndex, pd.MultiIndex]:
    ts = pd.date_range(start, end, freq="h")
    return ts, pd.MultiIndex.from_product([stations, ts], names=["station", "ts"])


def wide(df: pd.DataFrame, col: str, mi: pd.MultiIndex, ts_col: str = "ts") -> np.ndarray:
    s = df.assign(station=df["station"].astype(str)).set_index(["station", ts_col])[col]
    s = s[~s.index.duplicated()]
    return s.reindex(mi).to_numpy(dtype="float64").reshape(len(mi.levels[0]), -1)


def observed_block(panel, stations, start, end, train_end):
    ts, mi = grid(stations, start, end)
    p = panel[(panel.ts >= ts[0]) & (panel.ts <= ts[-1])]
    obs_e, obs_x = wide(p, "entries", mi), wide(p, "exits", mi)
    cal = load_calendar().set_index("date")["is_holiday"]
    key = pd.DataFrame({"station": np.repeat(stations, len(ts)), "ts": np.tile(ts, len(stations))})
    key["hol"] = key.ts.dt.normalize().map(cal).fillna(False).astype(int)
    key["hour"] = key.ts.dt.hour
    for col in ("entries", "exits"):
        key = key.merge(hist_avg(panel, train_end, col), on=["station", "hol", "hour"], how="left")
    S = len(stations)
    ha_e = key["ha_entries"].to_numpy().reshape(S, -1)
    ha_x = key["ha_exits"].to_numpy().reshape(S, -1)
    thr = crowd_thr(panel, train_end).reindex(stations).to_numpy()
    hol_days = sorted({str(d.date()) for d in ts.normalize().unique() if bool(cal.get(d, False))})
    return ts, mi, {"obs_e": obs_e, "obs_x": obs_x, "ha_e": ha_e, "ha_x": ha_x}, thr, hol_days


def listed_events(start: str, end: str) -> list[dict]:
    ev = pd.read_csv(EXTERNAL / "events.csv")
    ev["date"] = pd.to_datetime(ev["date"])
    ev = ev[(ev.date >= pd.Timestamp(start).normalize()) & (ev.date <= pd.Timestamp(end))]
    esh = pd.read_csv(EXTERNAL / "events_station_hour.csv", parse_dates=["ts"])
    esh = esh[(esh.ts >= start) & (esh.ts <= end) & (esh.event_flag > 0)]
    vmap = pd.read_csv(EXTERNAL / "venue_station_map.csv")
    venue_st = vmap.sort_values("weight", ascending=False).groupby("venue")["station"].agg(list).to_dict()
    out = []
    for r in ev.sort_values(["date", "start_time"]).itertuples():
        out.append({"name": r.name, "venue": r.venue, "date": str(r.date.date()),
                    "start": "" if pd.isna(r.start_time) else str(r.start_time),
                    "end": "" if pd.isna(r.end_time) else str(r.end_time),
                    "scale": None if pd.isna(r.scale_estimate) else int(r.scale_estimate),
                    "url": "" if pd.isna(r.source_url) else str(r.source_url),
                    "stations": venue_st.get(r.venue, [])})
    flags = esh.assign(station=esh.station.astype(str))[["station", "ts"]]
    return out, flags


def event_flags_array(flags: pd.DataFrame, stations, ts) -> np.ndarray:
    a = np.zeros((len(stations), len(ts)), dtype="uint8")
    si = {s: i for i, s in enumerate(stations)}
    t0 = ts[0]
    for r in flags.itertuples():
        if r.station in si:
            k = int((r.ts - t0) / pd.Timedelta(hours=1))
            if 0 <= k < len(ts):
                a[si[r.station], k] = 1
    return a


def backtest_events(period: str, stations, ts) -> list[list]:
    ev = pd.read_parquet(RESULTS / "clf_backtest_events.parquet")
    ev = ev[(ev.period == period) & (ev.start >= ts[0]) & (ev.start <= ts[-1])]
    si = {s: i for i, s in enumerate(stations)}
    t0 = ts[0]
    return [[si[r.station], int((r.start - t0) / pd.Timedelta(hours=1)), int(r.length), int(r.routine),
             int(r.lead_h), int(bool(r.any_alert))] for r in ev.itertuples() if r.station in si]


def policies(period: str) -> list[dict]:
    bt = pd.read_csv(RESULTS / "clf_backtest.csv")
    b = bt[bt.period == period]
    names = {"min cost 10:1 (valid)": "最低成本（漏報:誤報＝10:1）", "min cost 5:1 (valid)": "最低成本（5:1）",
             "min cost 20:1 (valid)": "最低成本（20:1）", "hour Recall≥0.7 (valid)": "小時 Recall ≥ 0.7"}
    order = ["min cost 10:1 (valid)", "min cost 5:1 (valid)", "min cost 20:1 (valid)", "hour Recall≥0.7 (valid)"]
    out = []
    for p in order:
        r = b[b.policy == p]
        if len(r):
            r = r.iloc[0]
            out.append({"id": p, "label": names[p], "tau1": float(r.tau1), "tau2": float(r.tau2),
                        "prewarn_rate": float(r.prewarn_rate), "fa_per_station_day": float(r.fa_per_station_day),
                        "hour_precision": float(r.hour_precision), "prewarn_nonroutine": float(r.prewarn_nonroutine)})
    return out


def scenario_sep(panel, stations) -> dict:
    start, end = "2026-09-01 00:00", "2026-09-30 23:00"
    ts, mi, arr, thr, hol_days = observed_block(panel, stations, start, end, TRAIN_END)
    S = len(stations)
    for h in (1, 2):
        for tgt, k in (("entries", "e"), ("exits", "x")):
            f = RESULTS / f"pred_reg_h{h}_{tgt}.parquet"
            if not f.exists():
                raise SystemExit(f"{f} missing: run `python src/20_regression.py` first")
            d = pd.read_parquet(f)
            arr[f"pred{h}_{k}"] = wide(d, "LightGBM-B", mi, ts_col="ts_target")
            obs_check = wide(d, "y", mi, ts_col="ts_target")
            assert np.allclose(obs_check, arr[f"obs_{k}"], equal_nan=True), "prediction file y != panel"
            if h == 1:   # sanity: our HA equals the one stored with the predictions
                ha_file = wide(d, "Historical Average", mi, ts_col="ts_target")
                assert np.allclose(ha_file, arr[f"ha_{k}"], atol=1e-3, equal_nan=True), "HA mismatch"
            fq = RESULTS / f"pred_quantile_h{h}_{tgt}.parquet"
            if fq.exists():
                q = pd.read_parquet(fq)
                lo, hi = ("lo_cqr_group", "hi_cqr_group") if "lo_cqr_group" in q else ("p10", "p90")
                arr[f"q{h}_{k}_lo"], arr[f"q{h}_{k}_hi"] = wide(q, lo, mi, "ts_target"), wide(q, hi, mi, "ts_target")
    sc = pd.read_parquet(RESULTS / "clf_backtest_scores_2026-09.parquet")
    for c in ("p1", "p2"):
        arr[c] = wide(sc, c, mi, ts_col="ts_target") * SCORE_SCALE
    label = wide(sc, "label", mi, ts_col="ts_target")
    routine = wide(sc, "routine", mi, ts_col="ts_target")
    tot = arr["obs_e"] + arr["obs_x"]
    lab_check = (tot >= thr[:, None]).astype(float)
    ok = np.isfinite(label)
    assert (lab_check[ok] == label[ok]).mean() > 0.999, "label != (total >= P95 threshold)"
    evs, flags = listed_events(start, end)

    ll = pd.read_parquet(RESULTS / "link_load_2026-09.parquet")
    links = ll[["u", "v", "line"]].drop_duplicates().astype(str).sort_values(["line", "u", "v"])
    links = [list(r) for r in links.itertuples(index=False)]
    lmi = pd.MultiIndex.from_tuples([(u, v, ln) for u, v, ln in links])
    obs_col = "link_load_assigned_obs_entries" if "link_load_assigned_obs_entries" in ll else "link_load_obs"
    l2 = ll.assign(u=ll.u.astype(str), v=ll.v.astype(str), line=ll.line.astype(str)).set_index(["u", "v", "line", "ts"])
    full = pd.MultiIndex.from_tuples([(u, v, ln, t) for (u, v, ln) in links for t in ts])
    lobs = l2[obs_col].reindex(full).to_numpy().reshape(len(links), -1)
    lpred = l2["link_load_pred"].reindex(full).to_numpy().reshape(len(links), -1)

    data = {k: pack(v, "uint16") for k, v in arr.items()}
    data["label"] = pack(label, "uint8")
    data["routine"] = pack(routine, "uint8")
    data["evflag"] = pack(event_flags_array(flags, stations, ts), "uint8")
    return {"id": "sep", "label": "2026-09 測試月（含預測與預警分數）", "start": str(ts[0]), "n": len(ts),
            "has_pred": True, "has_quantile": any(k.startswith("q") for k in arr), "thr": np.round(thr, 1).tolist(),
            "holidays": hol_days, "policies": policies("2026-09"), "arrays": data, "events": evs,
            "backtest_events": backtest_events("2026-09", stations, ts),
            "link": {"links": links, "obs": pack(lobs, "uint16"), "pred": pack(lpred, "uint16"),
                     "obs_col": obs_col},
            "note": "v1 測試月：LightGBM-B 迴歸預測、LightGBM 擁擠分類分數與驗證月選定的門檻。"}


def scenario_observed(hist, stations, sid, label, start, end, period, note) -> dict:
    p = pd.Period(period, "M")
    train_end = str((p - 2).end_time.floor("h"))       # same fold definition as 43_alert_backtest
    ts, mi, arr, thr, hol_days = observed_block(hist, stations, start, end, train_end)
    evs, flags = listed_events(start, end)
    data = {k: pack(v, "uint16") for k, v in arr.items()}
    data["evflag"] = pack(event_flags_array(flags, stations, ts), "uint8")
    typh = pd.read_csv(EXTERNAL / "typhoon_days.csv")
    typh_days = [d for d in typh["date"].astype(str) if start[:10] <= d <= end[:10]]
    return {"id": sid, "label": label, "start": str(ts[0]), "n": len(ts), "has_pred": False, "has_quantile": False,
            "thr": np.round(thr, 1).tolist(), "train_end": train_end, "holidays": hol_days,
            "typhoon_days": typh_days, "policies": policies(period), "arrays": data, "events": evs,
            "backtest_events": backtest_events(period, stations, ts), "note": note}


# --------------------------------------------------------------------------- summary tables
def tables() -> dict:
    out = {}
    f = RESULTS / "reg_metrics_ci.csv"
    if f.exists():
        d = pd.read_csv(f)
        keep = ["target", "horizon", "method", "MAE_all", "MAE", "MAE_lo", "MAE_hi", "WAPE", "MASE",
                "peak_MAE", "rain_MAE", "dMAE_vs_B", "dMAE_lo", "dMAE_hi"]
        out["reg"] = d[[c for c in keep if c in d]].round(4).to_dict(orient="records")
    bt = pd.read_csv(RESULTS / "clf_backtest.csv")
    out["backtest"] = bt[["period", "policy", "tau1", "tau2", "n_events", "prewarn_rate", "n_nonroutine",
                          "prewarn_nonroutine", "mean_lead_h", "fa_per_station_day", "hour_precision",
                          "hour_recall"]].round(4).to_dict(orient="records")
    for name in ("clf_alert_load", "clf_nonroutine"):
        f = RESULTS / f"{name}.csv"
        if f.exists():
            out[name] = pd.read_csv(f).round(4).to_dict(orient="records")
    return out


def main():
    panel = load_panel()
    hist = load_panel(hist=True)
    stations = [str(s) for s in panel["station"].cat.categories]
    payload = {
        "meta": {"version": "v1 demo", "git": git_sha(), "built": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                 "score_scale": SCORE_SCALE},
        "stations": stations,
        "network": network(stations),
        "scenarios": [
            scenario_sep(panel, stations),
            scenario_observed(hist, stations, "jul", "2026-07 巴威颱風停班停課（實際觀測＋事件級回測）",
                              "2026-07-01 00:00", "2026-07-31 23:00", "2026-07",
                              "43_alert_backtest 未保存 2026-07 的逐時預警分數，因此此期間只顯示實際觀測、"
                              "該折門檻與歷史平均，以及事件級回測結果（小時 Recall ≥ 0.7 規則）。"),
            scenario_observed(hist, stations, "ny", "跨年 2025-12-30～2026-01-03（實際觀測＋事件級回測）",
                              "2025-12-30 00:00", "2026-01-03 23:00", "2026-01",
                              "跨年期間無逐時預測輸出；門檻與歷史平均採 2026-01 回測折（訓練至 2025-11）。"
                              "事件級回測只涵蓋 1 月的部分。"),
        ],
        "tables": tables(),
    }
    js = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", js)
    if "/*__DATA__*/" in html:
        raise SystemExit("template placeholder not replaced")
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
