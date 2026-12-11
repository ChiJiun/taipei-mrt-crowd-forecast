"""Shared, allowlisted target-time covariates and separate availability audit."""
from __future__ import annotations

import pandas as pd

from features import classify_daytype

from .availability import asof_information_join
from .contracts import ContractError

FUTURE_KEY = ["origin_ts", "horizon", "station_id"]
WEATHER_FEATURES = ("temp", "precip", "rh")
EVENT_FEATURES = ("event_flag", "event_scale", "event_arrive", "event_depart", "n_events")
FUTURE_FEATURES = frozenset((
    "hour", "daytype", *WEATHER_FEATURES, *EVENT_FEATURES, "is_typhoon_day",
    "weather_known", "event_known", "typhoon_known",
))
INFORMATION_MODES = frozenset(("past_only", "deployable_asof", "oracle"))


def validate_information_mode(mode: str) -> None:
    if mode not in INFORMATION_MODES:
        raise ContractError(f"unknown information_mode: {mode}")


def validate_future_columns(columns: tuple[str, ...]) -> None:
    forbidden = set(columns) - FUTURE_FEATURES
    if forbidden:
        raise ContractError(f"not permitted as known-future features: {sorted(forbidden)}")
    if len(set(columns)) != len(columns):
        raise ContractError("duplicate known-future feature columns")


class _KnownFutureCovariates:
    """Created by build_known_future_covariates from calendar and source tables."""

    def __init__(self, mode: str, model: pd.DataFrame, audit: pd.DataFrame):
        self._mode = mode
        self._model = model
        self._audit = audit

    @property
    def information_mode(self) -> str:
        return self._mode

    def model_frame(self) -> pd.DataFrame:
        return self._model.copy()

    def audit_frame(self) -> pd.DataFrame:
        return self._audit.copy()


def build_known_future_covariates(
    keys: pd.DataFrame, calendar: pd.DataFrame, *, information_mode: str = "past_only",
    forecast_weather: pd.DataFrame | None = None, events: pd.DataFrame | None = None,
    typhoon: pd.DataFrame | None = None, legacy_daytype: bool = False,
) -> _KnownFutureCovariates:
    """Build model covariates from sources; retain detailed status only in the audit."""
    validate_information_mode(information_mode)
    if any(column not in keys for column in FUTURE_KEY):
        raise ContractError(f"known-future inputs require keys {FUTURE_KEY}")
    frame = keys[FUTURE_KEY].copy()
    if frame.isna().any().any() or frame.duplicated().any() or not frame["horizon"].isin([1, 2]).all():
        raise ContractError("known-future keys must be complete, unique and use horizon 1 or 2")
    frame["target_ts"] = frame["origin_ts"] + pd.to_timedelta(frame["horizon"], unit="h")
    frame["daytype"] = classify_daytype(frame["target_ts"], calendar, legacy=legacy_daytype)
    frame["hour"] = frame["target_ts"].dt.hour.astype("int8")
    audit_columns = []

    def attach(source, join_keys, allowed, name):
        nonlocal frame
        columns = [column for column in allowed if column in source]
        if not columns:
            return
        source = source.astype({column: "float64" for column in columns})
        status = f"{name}_availability"
        frame = asof_information_join(
            frame, source, on=join_keys, value_columns=columns,
            mode="oracle" if information_mode == "oracle" else "deployable",
            status_column=status,
        )
        frame[f"{name}_known"] = frame[status].isin(["known", "oracle"])
        audit_columns.append(status)

    aliases = {"ts": "target_ts", "release_ts": "released_at", "published_at": "released_at"}
    if forecast_weather is not None and information_mode != "past_only":
        attach(forecast_weather.rename(columns=aliases), ["target_ts"], WEATHER_FEATURES, "weather")
    if events is not None:
        event = events.rename(columns={**aliases, "station": "station_id"})
        attach(event, ["target_ts", "station_id"], EVENT_FEATURES, "event")
    if typhoon is not None:
        frame["target_date"] = frame["target_ts"].dt.normalize()
        storm = typhoon.rename(columns={**aliases, "date": "target_date"}).assign(is_typhoon_day=1)
        attach(storm, ["target_date"], ("is_typhoon_day",), "typhoon")
        frame["is_typhoon_day"] = frame["is_typhoon_day"].fillna(0).astype("int8")

    frame["station_id"] = frame["station_id"].astype(keys["station_id"].dtype)
    model = frame[FUTURE_KEY + [column for column in frame if column in FUTURE_FEATURES]]
    audit = frame[FUTURE_KEY + ["target_ts", *audit_columns]]
    return _KnownFutureCovariates(information_mode, model, audit)
