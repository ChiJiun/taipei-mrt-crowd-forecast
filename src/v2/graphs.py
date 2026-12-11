"""Graph construction with an explicit station order and TWINS links."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import ContractError


def physical_adjacency(mapping: pd.DataFrame, station_line_seq: pd.DataFrame,
                       station_order: list[str], *, self_loops: bool = True) -> np.ndarray:
    m = mapping.set_index("panel_station").reindex(station_order)
    if m["physical_station"].isna().any():
        raise ContractError("graph station order contains unmapped names")
    physical_to_panel: dict[str, list[int]] = {}
    for i, physical in enumerate(m["physical_station"]):
        physical_to_panel.setdefault(physical, []).append(i)
    n = len(station_order)
    adj = np.zeros((n, n), dtype="float32")

    # Names sharing a physical station are the verified TWINS connection.
    for indices in physical_to_panel.values():
        for i in indices:
            for j in indices:
                if i != j:
                    adj[i, j] = 1.0
    for _, group in station_line_seq.sort_values(["line", "seq"]).groupby("line", observed=True):
        physical = group["station"].astype(str).tolist()
        for left, right in zip(physical[:-1], physical[1:]):
            for i in physical_to_panel.get(left, []):
                for j in physical_to_panel.get(right, []):
                    adj[i, j] = adj[j, i] = 1.0
    if self_loops:
        np.fill_diagonal(adj, 1.0)
    validate_adjacency(adj, n, self_loops=self_loops)
    return adj


def validate_adjacency(adjacency: np.ndarray, n_stations: int, *, self_loops: bool) -> None:
    a = np.asarray(adjacency)
    if a.shape != (n_stations, n_stations):
        raise ContractError(f"graph shape {a.shape} != {(n_stations, n_stations)}")
    if not np.isfinite(a).all() or (a < 0).any():
        raise ContractError("adjacency must be finite and non-negative")
    if self_loops and not np.all(np.diag(a) > 0):
        raise ContractError("declared self-loops are missing")
