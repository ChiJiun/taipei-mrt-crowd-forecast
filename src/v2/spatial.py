"""Causal spatial features from fixed graph/OD fits and observations through t."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features import classify_daytype

from .contracts import (ContractError, filter_panel_for_stage, target_split, validate_fit_cutoff,
                        validate_panel)
from .od import OD_MODES


def causal_spatial_features(panel: pd.DataFrame, calendar: pd.DataFrame, adjacency: np.ndarray,
                            od_probabilities: np.ndarray, *, horizon: int, fit_cutoff,
                            od_information_mode: str = "entries_only", legacy_daytype: bool = False,
                            split: str = "validation", locked_manifest: Path | None = None) -> pd.DataFrame:
    """Build features on the requested split's target times using its allowed history."""
    if split not in {"train", "validation", "test"} or horizon not in {1, 2}:
        raise ContractError("spatial features require a model split and horizon 1 or 2")
    cutoff = validate_fit_cutoff(fit_cutoff)
    panel = filter_panel_for_stage(panel, split, locked_manifest=locked_manifest)
    validate_panel(panel)
    stations = (list(panel["station"].cat.categories)
                if isinstance(panel["station"].dtype, pd.CategoricalDtype)
                else list(dict.fromkeys(panel["station"].astype(str))))
    n = len(stations)
    a = np.asarray(adjacency, float)
    p_od = np.asarray(od_probabilities, float)
    if a.shape != (n, n) or p_od.shape != (n, n):
        raise ContractError("spatial matrices do not match station order")
    if od_information_mode not in OD_MODES:
        raise ContractError(f"unknown OD information mode: {od_information_mode}")
    e = panel.pivot(index="ts", columns="station", values="entries").reindex(columns=stations)
    x = panel.pivot(index="ts", columns="station", values="exits").reindex(index=e.index, columns=stations)
    ts = e.index
    ev, xv = e.to_numpy(float), x.to_numpy(float)
    lag = {"full_oracle": 0, "delayed_1h": 1, "delayed_2h": 2, "entries_only": 0}[od_information_mode]
    available_exits = xv.copy()
    if lag:
        available_exits[:lag] = np.nan
        available_exits[lag:] = xv[:-lag]
    elif od_information_mode == "entries_only":
        available_exits[:] = np.nan
    day = classify_daytype(pd.Series(ts), calendar, legacy=legacy_daytype)
    hour = ts.hour.to_numpy()
    train = ts <= cutoff
    table = np.full((3, 24, n), np.nan)
    for d in range(3):
        for h in range(24):
            mask = train & (day == d) & (hour == h)
            if mask.any():
                table[d, h] = ev[mask].mean(axis=0)
    hist = table[day, hour]
    target_ts = ts + pd.Timedelta(hours=horizon)
    target_day = classify_daytype(pd.Series(target_ts), calendar, legacy=legacy_daytype)
    target_hist = table[target_day, target_ts.hour]
    no_self = a.copy()
    np.fill_diagonal(no_self, 0)
    anomaly = np.clip((ev + 10) / (hist + 10), 0, 5)
    features = {
        "sp_neighbor_entries_t": ev @ no_self.T,
        "sp_network_entries_t": np.repeat(ev.sum(axis=1, keepdims=True), n, axis=1),
        "sp_od_expected_t": ev @ p_od,
        "sp_od_expected_target": (anomaly * target_hist) @ p_od,
        "sp_hist_residual_t": ev - hist,
        "sp_exits_t": available_exits,
        "sp_od_exit_ratio": (available_exits + 10) / (ev @ p_od + 10),
        "sp_exits_available": np.isfinite(available_exits).astype(float),
    }
    keep = target_split(target_ts).eq(split).to_numpy()
    out = pd.DataFrame({
        "origin_ts": np.tile(ts[keep].to_numpy(), n),
        "station_id": pd.Categorical(np.repeat(stations, keep.sum()), categories=stations),
        "spatial_od_information_mode": od_information_mode,
        "spatial_fit_cutoff": cutoff,
        "spatial_horizon": horizon,
        "spatial_legacy_daytype": legacy_daytype,
        "spatial_split": split,
    })
    for name, values in features.items():
        out[name] = values[keep].T.ravel().astype("float32")
    return out
