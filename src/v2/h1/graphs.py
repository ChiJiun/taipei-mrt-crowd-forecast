"""Fixed H1 support matrices on the authoritative panel station order."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..contracts import TRAIN_END, ContractError
from ..graphs import physical_adjacency, validate_adjacency
from ..od import OD_NAME_ALIASES, fit_od_probabilities

SELF_WEIGHT = 0.5


def _od_neighbors(od: pd.DataFrame, mapping: pd.DataFrame, order: tuple[str, ...],
                  top_k: int) -> tuple[np.ndarray, dict]:
    physical = mapping.set_index("panel_station")["physical_station_id"].reindex(order)
    if physical.isna().any():
        raise ContractError("OD graph station order contains unmapped names")
    indices, station_ids = pd.factorize(physical, sort=True)
    # Collapse both OD endpoints through F's authoritative mapping, then sum
    # across training months and hours before fitting physical probabilities.
    trips = od[["ym", "origin", "dest", "trips"]].copy()
    for endpoint in ("origin", "dest"):
        trips[endpoint] = trips[endpoint].astype(str).str.strip().replace(OD_NAME_ALIASES).map(physical)
    trips = trips.dropna(subset=["origin", "dest"])
    outgoing = fit_od_probabilities(trips, station_ids.tolist(), TRAIN_END, time_column="ym")
    np.fill_diagonal(outgoing, 0)

    # A row receives messages from origins serving that destination. Stations
    # with no measured non-self arrivals use their measured departures as a
    # reverse-direction proxy. No undirected symmetrization is performed.
    incoming = outgoing.T.copy()
    use_proxy = (incoming.sum(axis=1) == 0) & (outgoing.sum(axis=1) > 0)
    incoming[use_proxy] = outgoing[use_proxy]
    k = min(top_k, len(station_ids) - 1)
    keep = np.argsort(-incoming, axis=1, kind="stable")[:, :k]
    limited = np.zeros_like(incoming)
    np.put_along_axis(limited, keep, np.take_along_axis(incoming, keep, axis=1), axis=1)

    # Panel aliases share their receiver's physical context. Split each
    # physical sender's weight evenly across its panel aliases. Physical
    # self-trips are excluded, so this creates no separate TWINS edge.
    aliases_per_sender = np.bincount(indices)[indices]
    expanded = limited[np.ix_(indices, indices)] / aliases_per_sender
    return expanded, {
        "direction": "origin_to_destination",
        "symmetrization": "none",
        "node_mapping": "F physical_station_id, equal split across sender aliases",
        "training_window_end": str(TRAIN_END),
        "physical_nodes": len(station_ids),
        "top_k_physical_senders": k,
        "incoming_proxy_rule": "measured outgoing OD probabilities used in reverse for no incoming edges",
        "incoming_proxy_receiver_ids": station_ids[use_proxy].tolist(),
        "incoming_proxy_panel_stations": [name for name, proxy in zip(order, use_proxy[indices]) if proxy],
    }


def build_support(graph: str, order: tuple[str, ...], *, mapping: pd.DataFrame,
                  line_sequence: pd.DataFrame | None = None, od: pd.DataFrame | None = None,
                  top_k: int = 8) -> tuple[np.ndarray, dict]:
    """Build A[receiver, sender] and report its edge sources and self-loop policy.

    Physical and OD give self and neighbors half the mass each. A receiver
    with neither measured incoming nor proxy neighbors uses the identity
    row. Identity is an independent all-self control.
    """
    n = len(order)
    audit = {}
    if graph == "identity":
        return np.eye(n, dtype="float32"), {"connected_self_weight": None, "identity_receivers": n}
    if graph == "physical" and line_sequence is not None:
        neighbors = physical_adjacency(mapping, line_sequence, list(order), self_loops=False)
    elif graph == "od" and od is not None and top_k > 0:
        neighbors, audit = _od_neighbors(od, mapping, order, top_k)
    else:
        raise ContractError(f"missing or invalid data/configuration for graph {graph}")
    totals = neighbors.sum(axis=1, keepdims=True)
    connected = totals[:, 0] > 0
    support = np.divide(neighbors, totals, out=np.zeros_like(neighbors), where=totals > 0)
    support *= 1 - SELF_WEIGHT
    np.fill_diagonal(support, np.where(connected, SELF_WEIGHT, 1))
    validate_adjacency(support, n, self_loops=True)
    audit.update(connected_self_weight=SELF_WEIGHT,
                 isolated_panel_receivers=[name for name, has_neighbors in zip(order, connected)
                                           if not has_neighbors])
    return support.astype("float32"), audit


def fixed_support(graph: str, order: tuple[str, ...], *, mapping: pd.DataFrame,
                  line_sequence: pd.DataFrame | None = None, od: pd.DataFrame | None = None,
                  top_k: int = 8) -> np.ndarray:
    """Return the fixed support matrix alone for existing graph consumers."""
    return build_support(graph, order, mapping=mapping, line_sequence=line_sequence, od=od, top_k=top_k)[0]
