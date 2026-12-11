"""Common leakage-safe row and sequence inputs for G/H/I."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from .contracts import (ContractError, filter_panel_for_stage, select_split, target_split,
                        validate_fit_cutoff, validate_panel)
from .future_covariates import (FUTURE_KEY, _KnownFutureCovariates, build_known_future_covariates,
                                validate_future_columns, validate_information_mode)
from .mapping import direction_mask
from .od import OD_MODES, od_available_at, od_observations
from .profiles import fit_profile


def build_tabular_input(panel: pd.DataFrame, calendar: pd.DataFrame, mapping: pd.DataFrame, *,
                        direction: str, horizon: int, split: str = "validation",
                        fit_cutoff="2026-07-31 23:00", information_mode: str = "past_only",
                        forecast_weather: pd.DataFrame | None = None,
                        events: pd.DataFrame | None = None,
                        typhoon: pd.DataFrame | None = None,
                        spatial_features: pd.DataFrame | None = None,
                        od_information_mode: str = "entries_only",
                        legacy_daytype: bool = False,
                        locked_manifest: Path | None = None) -> pd.DataFrame:
    """Build one row per (station, origin, horizon, direction), split by target time.

    Recent lags and rolling values use the latest available observation stream.
    Seasonal lags stay anchored at target-24h and target-168h. Historical profiles
    are fit at or before ``fit_cutoff``. Future covariates come from the shared
    builder, which keeps detailed availability statuses in a separate audit.
    """
    validate_information_mode(information_mode)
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
    for period in (24, 168):
        lag = period - horizon
        out[f"lag_{lag}"] = group.shift(lag).to_numpy()

    future = build_known_future_covariates(
        out, calendar, information_mode=information_mode, forecast_weather=forecast_weather,
        events=events, typhoon=typhoon, legacy_daytype=legacy_daytype,
    )
    out = out.merge(future.model_frame(), on=FUTURE_KEY, validate="one_to_one")
    profile = fit_profile(p, calendar, direction, cutoff, legacy_daytype=legacy_daytype)
    profile = profile.rename(columns={"station": "station_id"})
    out = out.merge(profile, on=["station_id", "daytype", "hour"], how="left", validate="many_to_one")

    out["information_mode"] = information_mode
    requests = out[["station_id", "origin_ts"]].rename(columns={"station_id": "station"})
    od_view = od_observations(p, requests, od_information_mode).rename(columns={"station": "station_id"})
    out = out.merge(od_view[["station_id", "origin_ts", "od_observation_ts", "od_entries", "od_exits",
                             "od_information_mode"]], on=["station_id", "origin_ts"], how="left",
                    validate="one_to_one")
    station_mask = mapping.set_index("panel_station")
    for flow in ("entries", "exits"):
        valid = out["station_id"].astype(str).map(station_mask[f"{flow}_valid"])
        if valid.isna().any():
            raise ContractError("panel contains stations absent from the direction mapping")
        out.loc[~valid.astype(bool), f"od_{flow}"] = np.nan
        if flow == direction:
            out["valid_mask"] = valid.astype(bool)

    available = out.groupby("station_id", observed=True)[f"od_{direction}"]
    out["lag_origin"] = out[f"od_{direction}"]
    for lag in (1, 2):
        out[f"lag_{lag}"] = available.shift(lag)
    out["roll_24"] = available.transform(lambda x: x.rolling(24, min_periods=12).mean())
    out["roll_168"] = available.transform(lambda x: x.rolling(168, min_periods=84).mean())
    latest_observation = (od_available_at(out, od_information_mode) if direction == "exits"
                          else out["origin_ts"])
    for period in (24, 168):
        reference = out["target_ts"] - pd.Timedelta(hours=period)
        available_at_origin = reference.le(latest_observation) & out["valid_mask"]
        out[f"lag_{period - horizon}"] = out[f"lag_{period - horizon}"].where(available_at_origin)

    if spatial_features is not None:
        expected = {"spatial_od_information_mode": od_information_mode,
                    "spatial_fit_cutoff": cutoff, "spatial_horizon": horizon,
                    "spatial_legacy_daytype": legacy_daytype, "spatial_split": split}
        for column, value in expected.items():
            if (column not in spatial_features or spatial_features.empty
                    or not spatial_features[column].eq(value).all()):
                raise ContractError(f"spatial feature {column} does not match the requested input")
        spatial_features = spatial_features.drop(columns=list(expected))
        out = out.merge(spatial_features, left_on=["origin_ts", "station_id"],
                        right_on=["origin_ts", "station_id"], how="left", validate="one_to_one")

    out["split"] = target_split(out["target_ts"]).to_numpy()
    return select_split(out, split, locked_manifest=locked_manifest).reset_index(drop=True)


def build_sequence_input(panel: pd.DataFrame, mapping: pd.DataFrame, *, split: str = "validation",
                         lookback: int = 24, horizons: tuple[int, ...] = (1, 2),
                         od_information_mode: str = "entries_only",
                         information_mode: str = "past_only",
                         known_future_rows: _KnownFutureCovariates | None = None,
                         known_future_columns: tuple[str, ...] = (),
                         locked_manifest: Path | None = None) -> dict[str, np.ndarray | list[str]]:
    """Return H tensors X[S,L,N,2], y[S,H,N,2], and fixed direction mask."""
    validate_information_mode(information_mode)
    validate_future_columns(known_future_columns)
    _validate_horizons(horizons)
    if known_future_rows is not None:
        _check_future_bundle(known_future_rows, information_mode)
        if not known_future_columns:
            raise ContractError("select at least one known-future feature column")
    elif known_future_columns:
        raise ContractError("known-future columns require checked covariates")
    if od_information_mode not in OD_MODES:
        raise ContractError(f"unknown OD information mode: {od_information_mode}")
    panel = filter_panel_for_stage(panel, split, locked_manifest=locked_manifest)
    validate_panel(panel)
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
        "od_information_mode": od_information_mode, "information_mode": information_mode,
    }
    if known_future_rows is not None:
        result["known_future"] = known_future_tensor(
            known_future_rows, result["origin_ts"], station_order, horizons, known_future_columns,
            information_mode=information_mode,
        )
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


def _validate_horizons(horizons: tuple[int, ...]) -> None:
    if tuple(horizons) not in ((1,), (2,), (1, 2)):
        raise ContractError("horizons must be (1,), (2,), or (1, 2), in that order")


def _check_future_bundle(rows: _KnownFutureCovariates, information_mode: str) -> None:
    if not isinstance(rows, _KnownFutureCovariates):
        raise ContractError("known-future rows must come from build_known_future_covariates")
    if rows.information_mode != information_mode:
        raise ContractError("known-future information_mode does not match the sequence information_mode")


def known_future_tensor(rows: _KnownFutureCovariates, origins, station_order: list[str],
                        horizons: tuple[int, ...], columns: tuple[str, ...], *,
                        information_mode: str = "past_only") -> np.ndarray:
    """Tensorize checked covariates in origin, horizon, station and feature order."""
    validate_information_mode(information_mode)
    validate_future_columns(columns)
    _validate_horizons(horizons)
    _check_future_bundle(rows, information_mode)
    indexed = rows.model_frame().set_index(FUTURE_KEY)
    missing = set(columns) - set(indexed.columns)
    if missing:
        raise ContractError(f"known-future columns are unavailable in this mode: {sorted(missing)}")
    keys = pd.MultiIndex.from_product([pd.to_datetime(origins), horizons, station_order], names=FUTURE_KEY)
    if not keys.isin(indexed.index).all():
        raise ContractError("known-future rows do not cover the requested origin/horizon/station grid")
    values = indexed.reindex(keys)[list(columns)].to_numpy(dtype=float, na_value=np.nan)
    return values.reshape(len(origins), len(horizons), len(station_order), len(columns))
