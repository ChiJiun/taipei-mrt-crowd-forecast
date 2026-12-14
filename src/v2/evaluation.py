"""Shared v2 regression scoring on a fixed, model-independent sample."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import metrics as shared_metrics

from .contracts import (ContractError, filter_panel_for_stage, masked_mae,
                        target_split, validate_fit_cutoff, validate_panel,
                        validate_prediction_schema)
from .mapping import direction_mask

CLOSED_HOURS = shared_metrics.CLOSED_HOURS
EVALUATION_KEY = ["station_id", "origin_ts", "target_ts", "horizon", "direction"]


def service_mask(frame: pd.DataFrame) -> np.ndarray:
    """Apply PR #27's operating hours to v2's target timestamp."""
    hour = frame["hour"] if "hour" in frame else pd.to_datetime(frame["target_ts"]).dt.hour
    return shared_metrics.service_mask(pd.DataFrame({"hour": hour}))


def regression_cohort_keys(times, stations, mapping: pd.DataFrame, *, split: str,
                           lookback: int = 24) -> pd.DataFrame:
    """Construct the ordered scoring keys from known timestamps and masks alone."""
    if split not in {"validation", "test"} or lookback < 1:
        raise ContractError("regression cohort requires validation/test and a positive lookback")
    times = pd.DatetimeIndex(times).unique().sort_values()
    origins = times[lookback - 1:-2]
    joint = np.logical_and.reduce([target_split(origins + pd.Timedelta(hours=h)).eq(split).to_numpy()
                                  for h in (1, 2)])
    origins = origins[joint]
    stations = pd.Index(stations).unique().sort_values()
    mask = direction_mask(mapping, stations.tolist())
    tasks = []
    for horizon in (1, 2):
        targets = origins + pd.Timedelta(hours=horizon)
        in_service = service_mask(pd.DataFrame({"target_ts": targets}))
        for i, direction in enumerate(("entries", "exits")):
            keys = pd.MultiIndex.from_product(
                [targets[in_service], stations[mask[:, i]]], names=["target_ts", "station_id"],
            ).to_frame(index=False)
            keys["origin_ts"] = keys["target_ts"] - pd.Timedelta(hours=horizon)
            tasks.append(keys.assign(horizon=horizon, direction=direction)[EVALUATION_KEY])
    return pd.concat(tasks, ignore_index=True)


def build_regression_cohort(panel: pd.DataFrame, mapping: pd.DataFrame, *,
                            split: str = "validation", lookback: int = 24,
                            information_mode: str = "past_only",
                            od_information_mode: str = "entries_only",
                            locked_manifest: Path | None = None) -> pd.DataFrame:
    """Build both horizons' expected evaluation rows without using predictions.

    Joint August origins exclude the single-horizon targets 08-31 23:00 (h1)
    and 08-01 00:00 (h2) before filtering service hours.
    """
    if split not in {"validation", "test"} or lookback < 1:
        raise ContractError("regression cohort requires validation/test and a positive lookback")
    panel = filter_panel_for_stage(panel, split, locked_manifest=locked_manifest)
    validate_panel(panel)
    ordered = regression_cohort_keys(panel["ts"], panel["station"].astype(str), mapping,
                                     split=split, lookback=lookback)
    values = panel.assign(station_id=panel["station"].astype(str)).rename(columns={"ts": "target_ts"})
    tasks = []
    for horizon in (1, 2):
        for direction in ("entries", "exits"):
            keys = ordered.loc[ordered.horizon.eq(horizon) & ordered.direction.eq(direction)]
            task = keys.merge(values[["target_ts", "station_id", direction]],
                              on=["target_ts", "station_id"], how="left", validate="one_to_one")
            task = task.rename(columns={direction: "y_true"})
            if task.empty or not np.isfinite(task["y_true"].to_numpy(float)).all():
                raise ContractError(f"cohort lacks valid truths for {direction} h={horizon}")
            tasks.append(task.assign(split=split))
    cohort = pd.concat(tasks, ignore_index=True)[EVALUATION_KEY + ["y_true", "split"]]
    return cohort.assign(information_mode=information_mode, od_information_mode=od_information_mode)


def regression_mase_scales(panel: pd.DataFrame, mapping: pd.DataFrame, *,
                           fit_cutoff) -> dict[str, float]:
    """Fit seasonal-naive denominators on the same valid station directions."""
    cutoff = validate_fit_cutoff(fit_cutoff)
    train = panel.loc[panel["ts"].le(cutoff)]
    validate_panel(train)
    stations = pd.Index(train["station"].astype(str).unique())
    mask = direction_mask(mapping, stations.tolist())
    scales = {}
    for i, direction in enumerate(("entries", "exits")):
        sample = train.loc[train["station"].isin(stations[mask[:, i]])]
        if not sample.empty and sample.groupby("station", observed=True).size().min() > 168:
            scales[direction] = shared_metrics.mase_scale(sample, direction, cutoff)
        else:
            scales[direction] = np.nan
    return scales


def score_regression(cohort: pd.DataFrame, predictions: pd.DataFrame, *,
                     mase_scales: dict[str, float] | None = None) -> pd.DataFrame:
    """Score one model/seed. Rows outside the fixed sample are supplementary."""
    validate_prediction_schema(predictions)
    if predictions.empty or len(predictions[["model_id", "seed"]].drop_duplicates()) != 1:
        raise ContractError("score_regression expects exactly one model and seed")
    if cohort.empty or cohort.duplicated(EVALUATION_KEY).any() or cohort["split"].nunique() != 1:
        raise ContractError("cohort must contain unique keys from one split")
    for field in ("split", "information_mode", "od_information_mode"):
        if cohort[field].nunique() != 1 or not predictions[field].eq(cohort[field].iloc[0]).all():
            raise ContractError(f"prediction {field} does not match the cohort")
    observed = predictions[EVALUATION_KEY + ["y_true", "y_pred", "valid_mask"]]
    joined = cohort.merge(observed, on=EVALUATION_KEY, how="left", validate="one_to_one",
                          indicator=True, suffixes=("", "_exported"))
    missing = joined["_merge"].ne("both").sum()
    if missing:
        raise ContractError(f"predictions missing {missing} of {len(cohort)} expected evaluation rows")
    if not joined["valid_mask"].eq(True).all() or not joined["y_true"].eq(joined["y_true_exported"]).all():
        raise ContractError("prediction truth or validity disagrees with the fixed cohort")
    rows = []
    for (horizon, direction), task in joined.groupby(["horizon", "direction"], sort=True):
        y, p = task["y_true"].to_numpy(float), task["y_pred"].to_numpy(float)
        mae = masked_mae(y, p, np.ones(len(task), dtype=bool))
        scale = (mase_scales or {}).get(direction, np.nan)
        rows.append({"horizon": horizon, "direction": direction, "n": len(task), "mae": mae,
                     "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                     "wape": shared_metrics.wape(y, p) if y.sum() > 0 else np.nan,
                     "mase": mae / scale if np.isfinite(scale) and scale > 0 else np.nan})
    return pd.DataFrame(rows)
