"""Authoritative 122-name mapping and fixed direction-mask utilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import ContractError

REQUIRED_MAPPING_COLUMNS = {
    "panel_station", "physical_station_id", "physical_station", "lines",
    "entries_valid", "exits_valid", "in_network_graph", "graph_node_index",
    "kmeans_included", "kmeans_unit", "mapping_reason", "direction_reason",
    "kmeans_reason", "source_records",
}


def load_mapping(path: Path) -> pd.DataFrame:
    mapping = pd.read_csv(path)
    missing = REQUIRED_MAPPING_COLUMNS - set(mapping.columns)
    if missing:
        raise ContractError(f"station mapping missing columns: {sorted(missing)}")
    if mapping["panel_station"].duplicated().any():
        raise ContractError("station mapping has duplicate panel names")
    if len(mapping) != 122:
        raise ContractError(f"station mapping must contain 122 names, got {len(mapping)}")
    return mapping


def direction_mask(mapping: pd.DataFrame, station_order: list[str]) -> np.ndarray:
    m = mapping.set_index("panel_station").reindex(station_order)
    if m.index.has_duplicates or m[["entries_valid", "exits_valid"]].isna().any().any():
        raise ContractError("station order cannot be aligned to direction mask")
    return m[["entries_valid", "exits_valid"]].astype(bool).to_numpy()


def aggregate_to_physical(panel: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Merge split names without filling structural missing directions."""
    before = panel[["entries", "exits"]].sum().astype("float64")
    cols = mapping[["panel_station", "physical_station_id", "physical_station"]]
    out = panel.merge(cols, left_on="station", right_on="panel_station", how="left", validate="many_to_one")
    if out["physical_station_id"].isna().any():
        missing = sorted(out.loc[out["physical_station_id"].isna(), "station"].astype(str).unique())
        raise ContractError(f"unmapped panel stations: {missing}")
    out = (out.groupby(["physical_station_id", "physical_station", "ts"], observed=True, as_index=False)
              [["entries", "exits"]].sum())
    after = out[["entries", "exits"]].sum().astype("float64")
    if not np.allclose(before.to_numpy(), after.to_numpy(), rtol=0, atol=1e-9):
        raise ContractError(f"physical aggregation is not conservative: before={before}, after={after}")
    return out
