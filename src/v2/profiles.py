"""Train-only three-day-type historical profiles."""
from __future__ import annotations

import pandas as pd

from features import classify_daytype
from .contracts import validate_fit_cutoff


def fit_profile(panel: pd.DataFrame, calendar: pd.DataFrame, target: str, fit_cutoff, *,
                legacy_daytype: bool = False) -> pd.DataFrame:
    cutoff = validate_fit_cutoff(fit_cutoff)
    p = panel.loc[pd.to_datetime(panel["ts"]).le(cutoff)].copy()
    p["daytype"] = classify_daytype(p["ts"], calendar, legacy=legacy_daytype)
    p["hour"] = p["ts"].dt.hour.astype("int8")
    return (p.groupby(["station", "daytype", "hour"], observed=True)[target]
             .mean().rename("hist_dt").reset_index())


def attach_profile(rows: pd.DataFrame, profile: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["daytype"] = classify_daytype(out["target_ts"], calendar, legacy=False)
    out["hour"] = out["target_ts"].dt.hour.astype("int8")
    return out.merge(profile, left_on=["station_id", "daytype", "hour"],
                     right_on=["station", "daytype", "hour"], how="left").drop(columns="station")
