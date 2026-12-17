"""Propagate the published September r2 entry forecasts through the Link Load assignment (PR #14).

Reuses src/60_link_load.py unchanged: the 118-node physical network, near-optimal multi-path Logit
routing (slack 4.4 min, theta 0.5) and training-period OD probabilities (months <= 2026-07). For each
model and horizon, observed and predicted September entries on the same F-3 rows are assigned with the
same weights; the difference measures how entry-forecast error propagates to directional link and
transfer loads. There is no measured section-load counter, so neither assignment is ground truth.
Rows outside the F-3 cohort (01-05 target hours, stations without valid entries) are zero in both.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import TRAIN_END
from .j_bundle import CALENDAR
from .j_final import RUN_ID, read_json, write_json

FINAL = Path("results/v2/final") / RUN_ID
OUT = Path("results/v2/final-analysis") / RUN_ID / "link_load"
MODELS = {"G5": ["G-G5-s42"], "G3": ["G-G3-s42"], "G0b": ["G-G0b-s42"],
          "H4 STGCN OD": [f"H1-H4-s{s}" for s in (42, 123, 2026)],
          "H7 Graph WaveNet adaptive": [f"H2-H7-s{s}" for s in (42, 123, 2026)]}


def entries_matrix(frame: pd.DataFrame, value: str, p2n: dict, stations: list, index) -> np.ndarray:
    part = frame.assign(phys=frame["station_id"].astype(str).map(p2n))
    if part["phys"].isna().any():
        missing = sorted(part.loc[part.phys.isna(), "station_id"].astype(str).unique())
        raise ValueError(f"stations without a physical node: {missing}")
    wide = part.groupby(["target_ts", "phys"])[value].sum().unstack("phys")
    return wide.reindex(index=index, columns=stations, fill_value=0.0).fillna(0.0).to_numpy(float)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root.resolve()
    ll = importlib.import_module("60_link_load")
    from features import classify_daytype

    stations, p2n, adj, station_lines, links, link_idx, transfers = ll.build_physical_network()
    routes, stats = ll.compute_multipath_routing(stations, adj, station_lines, links, link_idx, transfers,
                                                 theta=0.5, mode="time_logit", slack=ll.DEFAULT_SLACK_TIME)
    P = ll.build_physical_od_probs(stations, p2n, ym_max=TRAIN_END.strftime("%Y%m"))
    w_link, w_tr = ll.precompute_origin_to_link_transfer(P, routes, len(links), len(transfers))
    calendar = pd.read_csv(root / CALENDAR, parse_dates=["date"])
    rows = []
    for model, runs in MODELS.items():
        frames = [pd.read_parquet(root / FINAL / f"{run}.parquet",
                                  columns=["station_id", "target_ts", "horizon", "direction", "y_true", "y_pred"])
                  for run in runs]
        pred = frames[0].loc[frames[0].direction.eq("entries")].copy()
        pred["y_pred"] = np.mean([f.loc[f.direction.eq("entries"), "y_pred"].to_numpy() for f in frames], axis=0)
        for h in (1, 2):
            part = pred.loc[pred.horizon.eq(h)]
            index = pd.DatetimeIndex(sorted(part.target_ts.unique()))
            hours = index.hour.to_numpy()
            obs = entries_matrix(part, "y_true", p2n, stations, index)
            est = entries_matrix(part, "y_pred", p2n, stations, index)
            l_obs, t_obs = ll.assign_hourly(obs, hours, w_link, w_tr)
            l_est, t_est = ll.assign_hourly(est, hours, w_link, w_tr)
            workday = np.asarray(classify_daytype(pd.Series(index), calendar)) == 0
            for subset, mask in (("all scored hours", np.ones(len(index), bool)),
                                 ("workday 08:00", workday & (hours == 8)),
                                 ("workday 18:00", workday & (hours == 18))):
                el, et = np.abs(l_est[mask] - l_obs[mask]), np.abs(t_est[mask] - t_obs[mask])
                rows.append({"model": model, "seeds": len(runs), "horizon": h, "subset": subset,
                             "hours": int(mask.sum()),
                             "station_entries_mae": float(np.abs(est[mask] - obs[mask]).sum()
                                                          / max((obs[mask] != 0).sum(), 1)),
                             "link_mae": float(el.mean()), "link_wape": float(el.sum() / l_obs[mask].sum()),
                             "transfer_mae": float(et.mean()),
                             "transfer_wape": float(et.sum() / t_obs[mask].sum()),
                             "mean_link_load": float(l_obs[mask].mean())})
    out = root / OUT
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "propagation.csv", index=False, lineterminator="\n", float_format="%.6g")
    write_json(out / "run.json", {
        "source_run": RUN_ID, "assignment": "src/60_link_load.py (PR #14), time_logit, slack 4.4 min, theta 0.5",
        "od_probabilities": f"months <= {TRAIN_END:%Y%m}", "physical_nodes": len(stations),
        "directed_links": len(links), "transfer_stations": len(transfers),
        "multi_path_od_share": stats["multi_od_pct"],
        "deep_models": "three-seed mean entry prediction",
        "note": "assigned loads are model-based estimates; no measured section-load counter exists"})
    print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
