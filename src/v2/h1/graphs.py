"""Fixed H1 support matrices on the authoritative panel station order."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..contracts import TRAIN_END, ContractError
from ..graphs import physical_adjacency, validate_adjacency
from ..od import fit_od_probabilities


def fixed_support(graph: str, order: tuple[str, ...], *, mapping: pd.DataFrame,
                  line_sequence: pd.DataFrame | None = None, od: pd.DataFrame | None = None,
                  top_k: int = 8) -> np.ndarray:
    """Return row-normalized A[receiver, sender] for left multiplication A @ X."""
    n = len(order)
    if graph == "identity":
        raw = np.eye(n)
    elif graph == "physical" and line_sequence is not None:
        raw = physical_adjacency(mapping, line_sequence, list(order))
    elif graph == "od" and od is not None and 0 < top_k < n:
        # F returns P(destination | origin), weighted by summed train trips.
        # Reverse the axes for origin-to-destination message passing.
        probability = fit_od_probabilities(od, list(order), TRAIN_END, time_column="ym").T
        np.fill_diagonal(probability, 0)
        keep = np.argsort(-probability, axis=1, kind="stable")[:, :top_k]
        raw = np.zeros_like(probability)
        np.put_along_axis(raw, keep, np.take_along_axis(probability, keep, axis=1), axis=1)
        np.fill_diagonal(raw, 1)
    else:
        raise ContractError(f"missing or invalid data/configuration for graph {graph}")
    validate_adjacency(raw, n, self_loops=True)
    return (raw / raw.sum(axis=1, keepdims=True)).astype("float32")
