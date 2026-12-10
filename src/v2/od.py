"""Training-only OD fitting and declared availability modes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import ContractError, validate_fit_cutoff

OD_MODES = {"full_oracle", "delayed_1h", "delayed_2h", "entries_only"}
OD_NAME_ALIASES = {
    "臺北車站": "台北車站", "臺大醫院": "台大醫院", "臺電大樓": "台電大樓",
    "臺北101/世貿": "台北101/世貿", "台北101世貿": "台北101/世貿",
    "臺北小巨蛋": "台北小巨蛋", "臺北橋": "台北橋",
}


def fit_od_probabilities(od: pd.DataFrame, station_order: list[str], fit_cutoff,
                         time_column: str = "date") -> np.ndarray:
    if time_column not in od:
        raise ContractError(f"OD table has no {time_column} column")
    cutoff = validate_fit_cutoff(fit_cutoff)
    raw_time = od[time_column].astype(str)
    # A monthly aggregate contains all trips through its last hour.
    observed_time = (pd.to_datetime(raw_time, format="%Y%m").dt.to_period("M").dt.end_time.dt.floor("h")
                     if time_column == "ym" else pd.to_datetime(od[time_column]))
    x = od.loc[observed_time.le(cutoff)].copy()
    for column in ("origin", "dest"):
        x[column] = x[column].astype(str).str.strip().replace(OD_NAME_ALIASES)
    idx = {s: i for i, s in enumerate(station_order)}
    x = x[x["origin"].isin(idx) & x["dest"].isin(idx)]
    n = len(station_order)
    hourly = "hour" in x.columns
    mat = np.zeros((24, n, n), dtype="float64") if hourly else np.zeros((n, n), dtype="float64")
    if not x.empty:
        keys = ["hour", "origin", "dest"] if hourly else ["origin", "dest"]
        g = x.groupby(keys, observed=True)["trips"].sum().reset_index()
        if hourly:
            mat[g["hour"].to_numpy(int), g["origin"].map(idx), g["dest"].map(idx)] = g["trips"].to_numpy(float)
        else:
            mat[g["origin"].map(idx), g["dest"].map(idx)] = g["trips"].to_numpy(float)
    denom = mat.sum(axis=-1, keepdims=True)
    return np.divide(mat, denom, out=np.zeros_like(mat), where=denom > 0)


def od_available_at(frame: pd.DataFrame, mode: str) -> pd.Series:
    """Timestamp of the latest OD-derived observation allowed at each origin."""
    if mode not in OD_MODES:
        raise ContractError(f"unknown OD mode: {mode}")
    origin = pd.to_datetime(frame["origin_ts"])
    if mode == "full_oracle":
        return origin
    if mode == "delayed_1h":
        return origin - pd.Timedelta(hours=1)
    if mode == "delayed_2h":
        return origin - pd.Timedelta(hours=2)
    return pd.Series(pd.NaT, index=frame.index)


def od_observations(panel: pd.DataFrame, requests: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Materialize the observation snapshot used to recompute OD-derived features.

    ``requests`` has ``station`` and ``origin_ts``. Delayed modes keep current
    entries and retrieve destinations from t-1/t-2. ``entries_only`` withholds
    destination/exit information. The full mode is explicitly named oracle because
    same-hour destination totals may not be operationally available at t.
    """
    if mode not in OD_MODES:
        raise ContractError(f"unknown OD mode: {mode}")
    out = requests[["station", "origin_ts"]].copy()
    lag = {"full_oracle": 0, "delayed_1h": 1, "delayed_2h": 2, "entries_only": 0}[mode]
    out["od_observation_ts"] = pd.to_datetime(out["origin_ts"]) - pd.Timedelta(hours=lag)
    current_entries = panel[["station", "ts", "entries"]].rename(columns={
        "ts": "origin_ts", "entries": "od_entries"})
    exit_source = panel[["station", "ts", "exits"]].rename(columns={
        "ts": "od_observation_ts", "exits": "od_exits"})
    out = out.merge(current_entries, on=["station", "origin_ts"], how="left", validate="many_to_one")
    out = out.merge(exit_source, on=["station", "od_observation_ts"], how="left", validate="many_to_one")
    if mode == "entries_only":
        out["od_exits"] = np.nan
    out["od_information_mode"] = mode
    return out
