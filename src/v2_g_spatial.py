"""G-only spatial features and frozen OD-SVD from the F-3 station order."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.utils.extmath import randomized_svd

from v2.contracts import ContractError, target_split, validate_fit_cutoff
from v2.graphs import physical_adjacency
from v2.od import OD_NAME_ALIASES, fit_od_probabilities
from v2.spatial import causal_spatial_features

KEY = ["station_id", "origin_ts"]


@dataclass
class SpatialFit:
    stations: tuple[str, ...]
    physical: np.ndarray
    same_line: np.ndarray
    od: np.ndarray
    source: np.ndarray
    destination: np.ndarray
    singular_values: np.ndarray
    entries_valid: pd.Series
    cutoff: pd.Timestamp
    months: tuple[str, ...]

    def embedding(self, total_dimensions: int) -> pd.DataFrame:
        dims = total_dimensions // 2
        if total_dimensions % 2 or not 0 < dims <= self.source.shape[1]:
            raise ContractError("OD-SVD dimension must give equal valid source and destination widths")
        columns = [f"svd_{role}_{i + 1:02d}" for role in ("out", "in") for i in range(dims)]
        table = pd.DataFrame(np.hstack((self.source[:, :dims], self.destination[:, :dims])), columns=columns)
        table["station_id"] = pd.Categorical(self.stations, categories=self.stations)
        return table


def fit_spatial(od, mapping, line_sequence, stations, *, cutoff, start_month, rank, seed):
    """Fit F's row-normalized OD matrix and one shared, seeded low-rank basis."""
    cutoff = validate_fit_cutoff(cutoff)
    if not 0 < rank <= len(stations):
        raise ContractError("invalid OD-SVD component count")
    authority = mapping.set_index("panel_station").reindex(stations)
    if authority[["entries_valid", "exits_valid", "lines"]].isna().any().any():
        raise ContractError("G spatial features require a complete station mapping")
    physical = physical_adjacency(mapping, line_sequence, list(stations), self_loops=False)
    memberships = [set(str(lines).split("|")) - {""} for lines in authority["lines"]]
    same_line = np.asarray([[bool(a & b) and i != j for j, b in enumerate(memberships)]
                            for i, a in enumerate(memberships)], dtype="float32")
    od = od[["ym", "origin", "dest", "trips"]].copy()
    months = od["ym"].astype(str)
    month_end = pd.to_datetime(months, format="%Y%m").dt.to_period("M").dt.end_time.dt.floor("h")
    od = od.loc[months.ge(start_month) & month_end.le(cutoff)].copy()
    for endpoint, direction in (("origin", "entries"), ("dest", "exits")):
        od[endpoint] = od[endpoint].astype(str).str.strip().replace(OD_NAME_ALIASES)
        od = od.loc[od[endpoint].isin(authority.index[authority[f"{direction}_valid"]])]
    matrix = fit_od_probabilities(od, list(stations), cutoff, time_column="ym")
    if not np.isfinite(matrix).all() or (matrix < 0).any() or not np.any(matrix):
        raise ContractError("OD-SVD requires a finite non-negative OD matrix with observed edges")
    u, sigma, vt = randomized_svd(matrix, n_components=rank, random_state=seed, flip_sign=True)
    source = u * np.sqrt(sigma)
    destination = vt.T * np.sqrt(sigma)
    source[matrix.sum(axis=1) == 0] = 0
    destination[matrix.sum(axis=0) == 0] = 0
    return SpatialFit(tuple(stations), physical, same_line, matrix, source, destination, sigma,
                      authority["entries_valid"], cutoff, tuple(sorted(od["ym"].astype(str).unique())))


def spatial_rows(panel, calendar, fit: SpatialFit, *, horizon, split, locked_manifest=None):
    """Use the F-3 spatial builder on entry observations available by issuance."""
    view = panel.copy()
    valid = view["station"].astype(str).map(fit.entries_valid)
    if valid.isna().any():
        raise ContractError("panel row lacks a fixed entries observation mask")
    view.loc[~valid, "entries"] = 0
    rows = causal_spatial_features(view, calendar, fit.physical, fit.od, horizon=horizon,
                                  fit_cutoff=fit.cutoff, od_information_mode="entries_only", split=split,
                                  locked_manifest=locked_manifest)
    times = pd.DatetimeIndex(rows["origin_ts"].unique())
    w = view.pivot(index="ts", columns="station", values="entries").reindex(index=times, columns=fit.stations)
    values = pd.DataFrame(w.to_numpy() @ fit.same_line.T, index=times,
                          columns=w.columns).rename_axis(index="origin_ts", columns="station_id")
    lines = values.stack().rename("sp_line_entries_t").reset_index()
    lines["station_id"] = pd.Categorical(lines["station_id"], categories=fit.stations)
    rows = rows[KEY + ["sp_neighbor_entries_t", "sp_network_entries_t",
                       "sp_od_expected_t", "sp_od_expected_target"]].merge(lines, on=KEY, validate="one_to_one")
    if not target_split(rows["origin_ts"] + pd.Timedelta(hours=horizon)).eq(split).all():
        raise ContractError("spatial target split mismatch")
    return rows


def attach_spatial(rows, spatial):
    before = len(rows)
    merged = rows.merge(spatial, on=KEY, validate="one_to_one")
    if len(merged) != before:
        raise ContractError("spatial keys differ from tabular inputs")
    for col in ("sp_od_expected_t", "sp_od_expected_target"):
        merged[f"{col}_rel"] = merged[col] / merged["scale"]
    return merged
