"""Traceable fixed and adaptive graph providers for Graph WaveNet."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..contracts import ContractError

SUPPORT_COUNT = 2


def bidirectional_supports(adjacency: torch.Tensor) -> torch.Tensor:
    """Return receiving-row forward/backward random-walk supports.

    ``adjacency[receiver, sender]`` follows the shared H graph convention.
    The reverse diffusion is its transpose normalized again by receiver row.
    """
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ContractError("Graph WaveNet adjacency must be square")
    if not torch.isfinite(adjacency).all() or torch.any(adjacency < 0):
        raise ContractError("Graph WaveNet adjacency must be finite and nonnegative")

    def normalize(values: torch.Tensor) -> torch.Tensor:
        totals = values.sum(dim=-1, keepdim=True)
        if torch.any(totals <= 0):
            raise ContractError("Graph WaveNet adjacency cannot contain empty receiver rows")
        return values / totals

    return torch.stack((normalize(adjacency), normalize(adjacency.transpose(0, 1))), dim=0)


class FixedODGraph(nn.Module):
    """Two fixed diffusion directions derived from the training-only OD graph."""

    def __init__(self, adjacency: torch.Tensor):
        super().__init__()
        supports = bidirectional_supports(adjacency.detach().float())
        self.register_buffer("seed_adjacency", supports[0].clone())
        self.register_buffer("fixed_supports", supports)

    def supports(self) -> torch.Tensor:
        return self.fixed_supports

    def adjacency(self) -> torch.Tensor:
        return self.seed_adjacency


class AdaptiveGraph(nn.Module):
    """Seed-specific learned adjacency with the same two diffusion directions."""

    def __init__(self, nodes: int, embedding_dim: int):
        super().__init__()
        if nodes < 1 or embedding_dim < 1:
            raise ContractError("adaptive graph requires positive node and embedding dimensions")
        self.source = nn.Parameter(torch.empty(nodes, embedding_dim))
        self.target = nn.Parameter(torch.empty(embedding_dim, nodes))
        nn.init.xavier_uniform_(self.source)
        nn.init.xavier_uniform_(self.target)

    def adjacency(self) -> torch.Tensor:
        return torch.softmax(torch.relu(self.source @ self.target), dim=-1)

    def supports(self) -> torch.Tensor:
        return bidirectional_supports(self.adjacency())


def adjacency_numpy(graph: FixedODGraph | AdaptiveGraph) -> np.ndarray:
    """Detach the current seed adjacency for a per-run audit artifact."""
    return graph.adjacency().detach().cpu().numpy().astype("float32", copy=False)
