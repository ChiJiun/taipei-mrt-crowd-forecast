"""Common leakage-safe row and sequence inputs for G/H/I."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from features import classify_daytype

from .availability import asof_information_join
from .contracts import (ContractError, filter_panel_for_stage, select_split, target_split,
                        validate_fit_cutoff, validate_panel)
from .mapping import direction_mask
from .od import OD_MODES, od_observations
from .profiles import fit_profile


def build_tabular_input(panel: pd.DataFrame, calendar: pd.DataFrame, mapping: pd.DataFrame, *,
                        direction: str, horizon: int, split: str = "validation",
                        fit_cutoff="2026-07-31 23:00", information_mode: str = "past_only",
                        forecast_weather: pd.DataFrame | None = None,
                        events: pd.DataFrame | None = None,
                        typhoon: pd.DataFrame | None = None,
                        spatial_features: pd.DataFrame | None = None,
                        od_information_mode: str = "entries_only",
                        locked_manifest: Path | None = None) -> pd.DataFrame:
    """Build one row per (station, origin, horizon, direction), split by target time.

    Lags and rolling values use observations through origin t. Historical profiles
    are fit at or before ``fit_cutoff``. Target weather/events are added only via an
    as-of release timestamp; missing release time becomes an explicit unknown status.
    """
    cutoff = validate_fit_cutoff(fit_cutoff)
    panel = filter_panel_for_stage(panel, split, locked_manifest=locked_manifest)
    validate_panel(panel)
    if direction not in {"entries", "exits"} or horizon not in {1, 2}:
        raise ContractError("invalid direction or horizon")
    p = panel.sort_values(["station", "ts"], kind="stable").copy()
    group = p.groupby("station", observed=True)[direction]
    out = p[["station", "ts"]].rename(columns={"station": "station_id", "ts": "origin_ts"})
    out["target_ts"] = out["origin_ts"] + pd.Timedelta(hours=horizon)
    out["horizon"] = horizon
    out["direction"] = direction
    out["y"] = group.shift(-horizon).to_numpy()
    for lag in (0, 1, 2, 24 - horizon, 168 - horizon):
        name = "lag_origin" if lag == 0 else f"lag_{lag}"
        out[name] = group.shift(lag).to_numpy() if lag else p[direction].to_numpy(float)
    out["roll_24"] = group.transform(lambda x: x.rolling(24, min_periods=12).mean()).to_numpy()
    out["roll_168"] = group.transform(lambda x: x.rolling(168, min_periods=84).mean()).to_numpy()

    cal = calendar.copy()
    if "date" not in cal:
        cal = cal.reset_index().rename(columns={cal.index.name or "index": "date"})
    out["daytype"] = classify_daytype(out["target_ts"], cal, legacy=False)
    out["hour"] = out["target_ts"].dt.hour.astype("int8")
    profile = fit_profile(p, cal, direction, cutoff).rename(columns={"station": "station_id"})
    out = out.merge(profile, on=["station_id", "daytype", "hour"], how="left", validate="many_to_one")

    valid_col = f"{direction}_valid"
    valid = mapping.set_index("panel_station")[valid_col]
    out["valid_mask"] = out["station_id"].astype(str).map(valid).astype(bool)
    out["information_mode"] = information_mode
    requests = out[["station_id", "origin_ts"]].rename(columns={"station_id": "station"})
    od_view = od_observations(p, requests, od_information_mode).rename(columns={"station": "station_id"})
    out = out.merge(od_view[["station_id", "origin_ts", "od_observation_ts", "od_entries", "od_exits",
                             "od_information_mode"]], on=["station_id", "origin_ts"], how="left",
                    validate="one_to_one")

    if spatial_features is not None:
        out = out.merge(spatial_features, left_on=["origin_ts", "station_id"],
                        right_on=["origin_ts", "station_id"], how="left", validate="one_to_one")

    if forecast_weather is not None:
        weather = forecast_weather.rename(columns={"ts": "target_ts", "release_ts": "released_at"})
        wcols = [c for c in weather.columns if c not in {"target_ts", "released_at"}]
        out = asof_information_join(out, weather, on=["target_ts"], value_columns=wcols,
                                    mode="oracle" if information_mode == "oracle" else "deployable",
                                    status_column="weather_availability")
    if events is not None:
        event = events.rename(columns={"ts": "target_ts", "station": "station_id",
                                       "release_ts": "released_at"})
        ecols = [c for c in event.columns if c not in {"target_ts", "station_id", "released_at"}]
        out = asof_information_join(out, event, on=["target_ts", "station_id"], value_columns=ecols,
                                    mode="oracle" if information_mode == "oracle" else "deployable",
                                    status_column="event_availability")
    if typhoon is not None:
        out["target_date"] = out["target_ts"].dt.normalize()
        storm = typhoon.rename(columns={"date": "target_date", "released_at": "released_at"}).copy()
        storm["is_typhoon_day"] = 1
        out = asof_information_join(out, storm, on=["target_date"], value_columns=["is_typhoon_day"],
                                    mode="oracle" if information_mode == "oracle" else "deployable",
                                    status_column="typhoon_availability")
        out["is_typhoon_day"] = out["is_typhoon_day"].fillna(0).astype("int8")

    out["split"] = target_split(out["target_ts"]).to_numpy()
    return select_split(out, split, locked_manifest=locked_manifest).reset_index(drop=True)


def build_sequence_input(panel: pd.DataFrame, mapping: pd.DataFrame, *, split: str = "validation",
                         lookback: int = 24, horizons: tuple[int, ...] = (1, 2),
                         od_information_mode: str = "entries_only",
                         known_future_rows: pd.DataFrame | None = None,
                         known_future_columns: tuple[str, ...] = (),
                         locked_manifest: Path | None = None) -> dict[str, np.ndarray | list[str]]:
    """Return H tensors X[S,L,N,2], y[S,H,N,2], and fixed direction mask."""
    panel = filter_panel_for_stage(panel, split, locked_manifest=locked_manifest)
    validate_panel(panel)
    if not horizons or set(horizons) - {1, 2}:
        raise ContractError("horizons must be a non-empty subset of (1, 2)")
    if od_information_mode not in OD_MODES:
        raise ContractError(f"unknown OD information mode: {od_information_mode}")
    station_order = (list(panel["station"].cat.categories)
                     if isinstance(panel["station"].dtype, pd.CategoricalDtype)
                     else list(dict.fromkeys(panel["station"].astype(str))))
    e = panel.pivot(index="ts", columns="station", values="entries").reindex(columns=station_order)
    x = panel.pivot(index="ts", columns="station", values="exits").reindex(index=e.index, columns=station_order)
    entries = e.to_numpy(float)
    exits = x.to_numpy(float)
    lag = {"full_oracle": 0, "delayed_1h": 1, "delayed_2h": 2, "entries_only": 0}[od_information_mode]
    effective_exits = exits.copy()
    if lag:
        effective_exits[:lag] = np.nan
        effective_exits[lag:] = exits[:-lag]
    elif od_information_mode == "entries_only":
        effective_exits[:] = np.nan
    values = np.stack([entries, effective_exits], axis=-1)
    observed = np.isfinite(values)
    fixed_mask = direction_mask(mapping, station_order)
    observed &= fixed_mask[None, :, :]
    values = np.where(observed, values, 0.0)
    index = e.index
    samples_x, samples_x_mask, samples_y, origins, targets = [], [], [], [], []
    for i in range(lookback - 1, len(index) - max(horizons)):
        target_times = pd.DatetimeIndex([index[i] + pd.Timedelta(hours=h) for h in horizons])
        labels = target_split(target_times)
        if not labels.eq(split).all():
            continue
        samples_x.append(values[i - lookback + 1:i + 1])
        samples_x_mask.append(observed[i - lookback + 1:i + 1])
        samples_y.append(np.stack([np.stack([entries[i + h], exits[i + h]], axis=-1) for h in horizons]))
        origins.append(index[i].to_datetime64())
        targets.append(target_times.to_numpy())
    if not samples_x:
        raise ContractError(f"no sequence samples for split={split}")
    result = {
        "x": np.stack(samples_x), "y": np.stack(samples_y),
        "x_observed_mask": np.stack(samples_x_mask), "valid_mask": fixed_mask,
        "origin_ts": np.asarray(origins), "target_ts": np.stack(targets),
        "station_order": station_order, "horizons": np.asarray(horizons, dtype="int8"),
        "od_information_mode": od_information_mode,
    }
    if known_future_rows is not None:
        result["known_future"] = known_future_tensor(
            known_future_rows, result["origin_ts"], station_order, horizons, known_future_columns)
        result["known_future_columns"] = list(known_future_columns)
    return result


def align_common_origins(frames: list[pd.DataFrame]) -> tuple[list[pd.DataFrame], pd.DatetimeIndex]:
    """Filter G task frames to the repeatable origin intersection used by joint H."""
    if not frames:
        raise ContractError("no frames supplied for common-origin alignment")
    common = set(pd.to_datetime(frames[0]["origin_ts"]).unique())
    for frame in frames[1:]:
        common &= set(pd.to_datetime(frame["origin_ts"]).unique())
    origins = pd.DatetimeIndex(sorted(common))
    return [f.loc[pd.to_datetime(f["origin_ts"]).isin(origins)].copy() for f in frames], origins


def align_common_evaluation_keys(frames: list[pd.DataFrame]) -> tuple[list[pd.DataFrame], pd.MultiIndex]:
    """Intersect exact station/target/task keys for fair same-task model comparison."""
    if not frames:
        raise ContractError("no frames supplied for common-key alignment")
    columns = ["station_id", "origin_ts", "target_ts", "horizon", "direction"]
    common = pd.MultiIndex.from_frame(frames[0][columns].drop_duplicates())
    for frame in frames[1:]:
        common = common.intersection(pd.MultiIndex.from_frame(frame[columns].drop_duplicates()), sort=False)
    common = common.sort_values()
    aligned = []
    for frame in frames:
        keys = pd.MultiIndex.from_frame(frame[columns])
        aligned.append(frame.loc[keys.isin(common)].copy())
    return aligned, common


def known_future_tensor(rows: pd.DataFrame, origins, station_order: list[str],
                        horizons: tuple[int, ...], columns: tuple[str, ...]) -> np.ndarray:
    """Tensorize the exact as-of-filtered G future covariates for H."""
    key = ["origin_ts", "horizon", "station_id"]
    if rows.duplicated(key).any():
        raise ContractError("known-future rows are not unique on origin/horizon/station")
    indexed = rows.set_index(key)
    blocks = []
    for origin in pd.to_datetime(origins):
        by_h = []
        for horizon in horizons:
            idx = pd.MultiIndex.from_product([[origin], [horizon], station_order], names=key)
            by_h.append(indexed.reindex(idx)[list(columns)].to_numpy(float))
        blocks.append(np.stack(by_h))
    return np.stack(blocks)
