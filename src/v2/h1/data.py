"""Tensor preparation and prediction export on the v2-F regression cohort."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from ..common_input import build_sequence_input
from ..contracts import (TRAIN_END, PREDICTION_COLUMNS, ContractError, filter_panel_for_stage,
                         target_split)
from ..evaluation import build_regression_cohort, regression_mase_scales, service_mask
from ..fitting import fit_standardizer
from ..future_covariates import EVENT_FEATURES, FUTURE_KEY, WEATHER_FEATURES, build_known_future_covariates
from ..profiles import fit_profile

DIRECTIONS = ("entries", "exits")
HORIZONS = (1, 2)
LOOKBACK = 24
UNVERIFIED_ORIGIN_WEATHER = "origin_analysis_unverified_release"


@dataclass(frozen=True)
class ExternalFeatures:
    """Explicit external source policies. The G0-aligned default disables all three."""
    weather: str = "off"
    events: str = "off"
    typhoon: str = "off"

    def __post_init__(self) -> None:
        if self.weather not in {"off", UNVERIFIED_ORIGIN_WEATHER, "forecast_asof"}:
            raise ContractError(f"unknown external weather mode: {self.weather}")
        if self.events not in {"off", "asof"} or self.typhoon not in {"off", "asof"}:
            raise ContractError("external events and typhoon modes must be off or asof")

    @property
    def exploratory(self) -> bool:
        return self.weather == UNVERIFIED_ORIGIN_WEATHER

    def validate_sources(self, *, weather, forecast, events, typhoon, information_mode: str) -> None:
        if self.weather == "forecast_asof" and information_mode != "deployable_asof":
            raise ContractError("forecast_asof weather requires information_mode=deployable_asof")
        if information_mode == "oracle" and (self.events == "asof" or self.typhoon == "asof"):
            raise ContractError("asof events/typhoon require a non-oracle information_mode")
        sources = (
            ("origin weather", self.exploratory, weather, WEATHER_FEATURES),
            ("forecast weather", self.weather == "forecast_asof", forecast, WEATHER_FEATURES),
            ("events", self.events == "asof", events, EVENT_FEATURES),
            ("typhoon", self.typhoon == "asof", typhoon, ("date",)),
        )
        for name, enabled, table, columns in sources:
            if enabled != (table is not None):
                raise ContractError(f"{name} source must match the explicit external_features setting")
            if enabled and not set(columns).intersection(table.columns):
                raise ContractError(f"{name} source has no recognized feature columns")


@dataclass(frozen=True)
class Scale:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, *, axis: tuple[int, ...]) -> Scale:
        observed = np.isfinite(values)
        count = observed.sum(axis=axis).clip(min=1)
        mean = np.where(observed, values, 0).sum(axis=axis, dtype=np.float64) / count
        diff = np.where(observed, values - mean, 0)
        std = np.sqrt(np.square(diff).sum(axis=axis) / count)
        return cls(mean.astype("float32"), np.where(std > 0, std, 1).astype("float32"))

    def normalize(self, values: np.ndarray, observed: np.ndarray) -> np.ndarray:
        return np.where(observed, (values - self.mean) / self.std, 0).astype("float32")

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.maximum(values * self.std + self.mean, 0)

    def record(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


@dataclass(frozen=True)
class DeepSplit:
    tensors: TensorDataset
    origin_ts: np.ndarray
    target_ts: np.ndarray
    y_raw: np.ndarray


@dataclass(frozen=True)
class DeepData:
    train: DeepSplit
    validation: DeepSplit
    station_order: tuple[str, ...]
    static: torch.Tensor
    valid_mask: torch.Tensor
    flow_scale: Scale
    decoder_scale: Scale
    decoder_columns: tuple[str, ...]
    cohort: pd.DataFrame
    mase_scales: dict[str, float]
    panel_version: str
    information_mode: str
    od_information_mode: str
    external_features: ExternalFeatures = ExternalFeatures()

    @property
    def feature_sizes(self) -> tuple[int, int, int]:
        """Channel counts for history, decoder features and static features."""
        history, future, _ = self.train.tensors.tensors
        return history.shape[-1], future.shape[-1], self.static.shape[-1]


def _flow_cube(panel: pd.DataFrame, times, order: tuple[str, ...]) -> np.ndarray:
    frame = panel.pivot(index="ts", columns="station", values=list(DIRECTIONS))
    columns = pd.MultiIndex.from_product([DIRECTIONS, order])
    return frame.reindex(index=times, columns=columns).to_numpy(float).reshape(
        len(times), 2, len(order)).transpose(0, 2, 1)


def _build_raw_split(panel, mapping, calendar, order, times, flow, profiles, *,
                     split, weather, forecast, events, typhoon, information_mode, od_information_mode,
                     locked_manifest=None):
    origins = times[LOOKBACK - 1:-max(HORIZONS)]
    joint = np.logical_and.reduce([
        target_split(origins + pd.Timedelta(hours=horizon)).eq(split).to_numpy()
        for horizon in HORIZONS
    ])
    origins = origins[joint]
    keys = pd.MultiIndex.from_product([origins, HORIZONS, order], names=FUTURE_KEY).to_frame(index=False)
    bundle = build_known_future_covariates(
        keys, calendar, information_mode=information_mode, forecast_weather=forecast,
        events=events, typhoon=typhoon,
    )
    future_columns = tuple(c for c in bundle.model_frame() if c not in FUTURE_KEY)
    raw = build_sequence_input(
        panel, mapping, split=split, lookback=LOOKBACK, horizons=HORIZONS,
        known_future_rows=bundle, known_future_columns=future_columns,
        information_mode=information_mode, od_information_mode=od_information_mode,
        locked_manifest=locked_manifest,
    )
    if tuple(raw["station_order"]) != order or not pd.DatetimeIndex(raw["origin_ts"]).equals(origins):
        raise ContractError("F sequence axes differ from the predeclared axes")

    checked = dict(zip(future_columns, np.moveaxis(raw["known_future"], -1, 0)))
    hour, daytype = checked.pop("hour"), checked.pop("daytype")
    angle = hour * (2 * np.pi / 24)
    features = {"hour_sin": np.sin(angle), "hour_cos": np.cos(angle)}
    features.update({f"daytype_{i}": (daytype == i) for i in range(3)})
    features.update(checked)

    indices = times.get_indexer(pd.DatetimeIndex(raw["target_ts"].ravel())).reshape(-1, 2)
    origin_indices = times.get_indexer(origins)[:, None]
    exit_delay = {"entries_only": None, "delayed_1h": 1, "delayed_2h": 2, "full_oracle": 0}[
        od_information_mode]
    for period in (24, 168):
        source = indices - period
        for direction_index, direction in enumerate(DIRECTIONS):
            delay = 0 if direction == "entries" else exit_delay
            available = (source >= 0) & (source <= origin_indices - delay) if delay is not None else False
            values = flow[np.maximum(source, 0), :, direction_index]
            features[f"{direction}_target_minus_{period}h"] = np.where(
                np.asarray(available)[..., None], values, np.nan)

    for direction_index, direction in enumerate(DIRECTIONS):
        features[f"{direction}_train_profile"] = profiles[direction][
            daytype.astype(int), hour.astype(int), np.arange(len(order))[None, None, :]]

    if weather is not None:
        if weather["ts"].duplicated().any():
            raise ContractError("historical weather requires unique observation timestamps")
        past = weather.set_index("ts").reindex(origins)
        for column in WEATHER_FEATURES:
            if column in past:
                features[f"origin_{column}"] = np.broadcast_to(
                    past[column].to_numpy(float)[:, None, None], hour.shape)
    raw["decoder"] = np.stack(list(features.values()), axis=-1).astype("float32")
    raw["decoder_columns"] = tuple(features)
    return raw


def prepare_data(panel: pd.DataFrame, mapping: pd.DataFrame, calendar: pd.DataFrame, *,
                 panel_version: str, weather: pd.DataFrame | None = None,
                 forecast: pd.DataFrame | None = None, events: pd.DataFrame | None = None,
                 typhoon: pd.DataFrame | None = None, information_mode: str = "past_only",
                 od_information_mode: str = "entries_only",
                 external_features: ExternalFeatures = ExternalFeatures()) -> DeepData:
    """Fit only through July and prepare train/August batches for any H model."""
    external_features.validate_sources(weather=weather, forecast=forecast, events=events, typhoon=typhoon,
                                       information_mode=information_mode)
    panel = filter_panel_for_stage(panel, "validation")
    train_panel = filter_panel_for_stage(panel, "train")
    cohort = build_regression_cohort(
        panel, mapping, lookback=LOOKBACK, information_mode=information_mode,
        od_information_mode=od_information_mode,
    )
    times = pd.DatetimeIndex(panel["ts"].unique()).sort_values()
    station = panel["station"]
    order = tuple(station.cat.categories if isinstance(station.dtype, pd.CategoricalDtype)
                  else station.astype(str).unique())
    indexed = mapping.set_index("panel_station").reindex(order)
    mask = indexed[["entries_valid", "exits_valid"]]
    if mask.isna().any().any() or not mask.any(axis=0).all():
        raise ContractError("both directions require mapped valid stations")
    fixed_mask = mask.to_numpy(bool)
    flow = np.where(fixed_mask, _flow_cube(panel, times, order), np.nan)
    channels = [f"flow_{i}" for i in range(len(order) * len(DIRECTIONS))]
    reference = pd.DataFrame(flow.reshape(len(times), -1), columns=channels).assign(ts=times)
    fitted = fit_standardizer(reference, channels, time_column="ts", fit_cutoff=TRAIN_END)
    flow_scale = Scale(np.nan_to_num(fitted.mean, nan=0.).reshape(-1, 2).astype("float32"),
                       np.nan_to_num(fitted.scale, nan=1.).reshape(-1, 2).astype("float32"))
    profile_keys = pd.MultiIndex.from_product(
        [range(3), range(24), order], names=["daytype", "hour", "station"])
    profiles = {}
    for i, direction in enumerate(DIRECTIONS):
        profile = fit_profile(train_panel, calendar, direction, TRAIN_END)
        profile = profile.set_index(profile_keys.names)["hist_dt"].reindex(profile_keys)
        profiles[direction] = np.where(fixed_mask[:, i], profile.to_numpy().reshape(3, 24, -1), np.nan)

    def inputs(split):
        raw = _build_raw_split(
            panel, mapping, calendar, order, times, flow, profiles, split=split, weather=weather,
            forecast=forecast, events=events, typhoon=typhoon, information_mode=information_mode,
            od_information_mode=od_information_mode,
        )
        if not np.array_equal(fixed_mask, raw["valid_mask"]):
            raise ContractError("fixed mask differs from F sequence mask")
        return raw

    train_raw = inputs("train")
    if pd.DatetimeIndex(train_raw["target_ts"].ravel()).max() > TRAIN_END:
        raise ContractError("scaler inputs extend past the training cutoff")
    decoder_scale = Scale.fit(train_raw["decoder"], axis=(0, 1, 2))
    feature_columns = train_raw["decoder_columns"]

    def convert(raw):
        if raw["decoder_columns"] != feature_columns:
            raise ContractError("feature schema differs across train and validation")
        observed = raw["x_observed_mask"]
        history = np.concatenate((flow_scale.normalize(raw["x"], observed), observed), axis=-1)
        available = np.isfinite(raw["decoder"])
        decoder = np.concatenate((decoder_scale.normalize(raw["decoder"], available), available), axis=-1)
        if not np.isfinite(raw["y"][..., fixed_mask]).all():
            raise ContractError("valid targets must be finite")
        target = flow_scale.normalize(raw["y"], fixed_mask)
        return DeepSplit(TensorDataset(*(torch.from_numpy(a) for a in (history, decoder, target))),
                         raw["origin_ts"], raw["target_ts"], raw["y"])

    train = convert(train_raw)
    del train_raw
    valid = convert(inputs("validation"))
    service = service_mask(pd.DataFrame({"target_ts": pd.to_datetime(valid.target_ts.ravel())}))
    scored_origins = pd.DatetimeIndex(valid.origin_ts[service.reshape(-1, len(HORIZONS)).any(axis=1)])
    actual_origins = pd.DatetimeIndex(cohort["origin_ts"].unique()).sort_values()
    if not actual_origins.as_unit("ns").equals(scored_origins.as_unit("ns")):
        raise ContractError("F cohort and validation sequence use different origins")
    columns = feature_columns + tuple(f"{name}_present" for name in feature_columns)
    return DeepData(train, valid, order, torch.from_numpy(fixed_mask.astype("float32")),
                    torch.from_numpy(fixed_mask), flow_scale, decoder_scale, columns,
                    cohort, regression_mase_scales(train_panel, mapping, fit_cutoff=TRAIN_END),
                    panel_version, information_mode, od_information_mode, external_features)


def validation_predictions(data: DeepData, output: np.ndarray, *, model_id: str, seed: int) -> pd.DataFrame:
    """Export normalized validation output as nonnegative raw counts in F row order."""
    valid = data.validation
    if output.shape != valid.y_raw.shape:
        raise ContractError(f"prediction shape {output.shape} != {valid.y_raw.shape}")
    if not np.isfinite(output[..., data.valid_mask.numpy()]).all():
        raise ContractError("model predictions must be finite on all fixed-valid targets")
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(valid.origin_ts), HORIZONS, data.station_order, DIRECTIONS],
        names=["origin_ts", "horizon", "station_id", "direction"],
    )
    pred = index.to_frame(index=False)
    pred["target_ts"] = pred["origin_ts"] + pd.to_timedelta(pred["horizon"], unit="h")
    pred["y_true"] = valid.y_raw.ravel()
    pred["y_pred"] = data.flow_scale.inverse(output).ravel()
    pred["valid_mask"] = np.broadcast_to(data.valid_mask.numpy(), output.shape).ravel()
    return pred.assign(model_id=model_id, seed=seed, split="validation",
                       panel_version=data.panel_version, information_mode=data.information_mode,
                       od_information_mode=data.od_information_mode)[list(PREDICTION_COLUMNS)]
