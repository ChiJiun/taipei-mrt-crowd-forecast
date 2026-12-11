"""Small train-only fitting primitives shared by tabular and deep models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contracts import ContractError, validate_fit_cutoff


@dataclass(frozen=True)
class Standardizer:
    columns: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    fit_cutoff: pd.Timestamp

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return (frame[list(self.columns)].to_numpy(float) - self.mean) / self.scale


def fit_standardizer(frame: pd.DataFrame, columns: list[str], *, time_column: str, fit_cutoff) -> Standardizer:
    cutoff = validate_fit_cutoff(fit_cutoff)
    fit = frame.loc[pd.to_datetime(frame[time_column]).le(cutoff), columns]
    if fit.empty:
        raise ContractError("standardizer has no training rows")
    mean = fit.mean().to_numpy(float)
    scale = fit.std(ddof=0).replace(0, 1).to_numpy(float)
    return Standardizer(tuple(columns), mean, scale, cutoff)


def fit_crowd_thresholds(panel: pd.DataFrame, mapping: pd.DataFrame, *, fit_cutoff,
                         quantile: float = 0.95) -> pd.Series:
    """V2 total thresholds only for stations with both directions semantically valid."""
    cutoff = validate_fit_cutoff(fit_cutoff)
    complete = mapping.loc[mapping["entries_valid"].astype(bool) & mapping["exits_valid"].astype(bool),
                           "panel_station"].astype(str)
    fit = panel.loc[pd.to_datetime(panel["ts"]).le(cutoff) & panel["station"].astype(str).isin(complete)].copy()
    total = (fit["entries"] + fit["exits"]).rename("total")
    return total.groupby(fit["station"], observed=True).quantile(quantile).rename("crowd_threshold")
