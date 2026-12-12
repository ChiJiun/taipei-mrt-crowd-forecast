"""Graph WaveNet with interchangeable fixed-OD and adaptive graph providers."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..contracts import ContractError
from ..h1.models import ForecastHead
from .graphs import AdaptiveGraph, FixedODGraph, SUPPORT_COUNT


class DiffusionGraphConv(nn.Module):
    """Graph WaveNet diffusion convolution over two directed supports."""

    def __init__(self, channels: int, order: int, dropout: float):
        super().__init__()
        if order < 1:
            raise ContractError("diffusion order must be positive")
        self.order = order
        self.project = nn.Conv2d(channels * (1 + SUPPORT_COUNT * order), channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _propagate(values: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nm,bcmt->bcnt", support, values)

    def forward(self, values: torch.Tensor, supports: torch.Tensor) -> torch.Tensor:
        if supports.ndim != 3 or supports.shape[0] != SUPPORT_COUNT:
            raise ContractError(f"Graph WaveNet requires {SUPPORT_COUNT} supports")
        terms = [values]
        for support in supports:
            diffused = values
            for _ in range(self.order):
                diffused = self._propagate(diffused, support)
                terms.append(diffused)
        return self.dropout(self.project(torch.cat(terms, dim=1)))


class WaveNetBlock(nn.Module):
    def __init__(self, residual_channels: int, skip_channels: int, dilation: int,
                 diffusion_order: int, dropout: float):
        super().__init__()
        self.dilation = dilation
        kernel = (1, 2)
        dilation_2d = (1, dilation)
        self.filter = nn.Conv2d(residual_channels, residual_channels, kernel,
                                dilation=dilation_2d)
        self.gate = nn.Conv2d(residual_channels, residual_channels, kernel,
                              dilation=dilation_2d)
        self.skip = nn.Conv2d(residual_channels, skip_channels, kernel_size=1)
        self.spatial = DiffusionGraphConv(residual_channels, diffusion_order, dropout)
        self.residual = nn.Conv2d(residual_channels, residual_channels, kernel_size=1)
        self.norm = nn.BatchNorm2d(residual_channels)

    def forward(self, values: torch.Tensor, supports: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = values
        padded = F.pad(values, (self.dilation, 0, 0, 0))
        temporal = torch.tanh(self.filter(padded)) * torch.sigmoid(self.gate(padded))
        skip = self.skip(temporal)
        values = self.residual(self.spatial(temporal, supports))
        return self.norm(values + residual[..., -values.shape[-1]:]), skip


class GraphWaveNet(nn.Module):
    """Common H6/H7 architecture; only the graph provider differs.

    Input and output exactly match ``v2.h1.trainer.fit``. Both graph modes use
    two directed supports and the same diffusion layers. H7 additionally owns
    the node embeddings from which its per-seed adjacency is learned.
    """

    DILATIONS = (1, 2, 4, 8, 1, 2, 4, 8)

    def __init__(self, features: tuple[int, int, int], hidden: int, *, nodes: int,
                 fixed_adjacency: torch.Tensor | None = None, adaptive: bool = False,
                 residual_channels: int = 16, skip_channels: int = 32,
                 diffusion_order: int = 2, embedding_dim: int = 10, dropout: float = 0.1):
        super().__init__()
        history, decoder, static = features
        if (fixed_adjacency is None) == (not adaptive):
            raise ContractError("select exactly one fixed or adaptive graph mode")
        if min(nodes, hidden, residual_channels, skip_channels) < 1 or not 0 <= dropout < 1:
            raise ContractError("invalid Graph WaveNet dimensions or dropout")
        if fixed_adjacency is not None and tuple(fixed_adjacency.shape) != (nodes, nodes):
            raise ContractError("fixed adjacency does not match the authoritative station order")
        self.nodes = nodes
        self.input = nn.Conv2d(history, residual_channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            WaveNetBlock(residual_channels, skip_channels, dilation, diffusion_order, dropout)
            for dilation in self.DILATIONS
        )
        # Keep the last block's spatial/residual path connected to the head;
        # otherwise only its temporal skip branch would receive gradients.
        self.final_skip = nn.Conv2d(residual_channels, skip_channels, kernel_size=1)
        self.output = nn.Sequential(nn.ReLU(), nn.Conv2d(skip_channels, hidden, kernel_size=1), nn.ReLU())
        self.head = ForecastHead(hidden, decoder, static)
        # Draw graph-specific parameters after the shared layers so paired
        # H6/H7 runs start from the same non-graph weights.
        self.graph = (AdaptiveGraph(nodes, embedding_dim) if adaptive
                      else FixedODGraph(fixed_adjacency))
        self.receptive_field = 1 + sum(self.DILATIONS)

    def forward(self, history: torch.Tensor, decoder: torch.Tensor,
                static: torch.Tensor) -> torch.Tensor:
        if history.ndim != 4 or history.shape[2] != self.nodes:
            raise ContractError("history station axis differs from the authoritative station order")
        values = history.permute(0, 3, 2, 1)
        if values.shape[-1] < self.receptive_field:
            values = F.pad(values, (self.receptive_field - values.shape[-1], 0, 0, 0))
        values = self.input(values)
        total_skip = None
        supports = self.graph.supports()
        for block in self.blocks:
            values, skip = block(values, supports)
            total_skip = skip if total_skip is None else total_skip[..., -skip.shape[-1]:] + skip
        total_skip = total_skip[..., -values.shape[-1]:] + self.final_skip(values)
        encoded = self.output(total_skip)[..., -1].transpose(1, 2)
        return self.head(encoded, decoder, static)
