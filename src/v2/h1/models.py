"""H0–H4 baselines with a common per-station, per-horizon prediction head."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ForecastHead(nn.Module):
    """Fuse each station encoding with its own decoder covariates and flags."""

    def __init__(self, hidden: int, decoder_features: int, static_features: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden + decoder_features + static_features + 2, hidden),
                                 nn.GELU(), nn.Linear(hidden, 2))
        self.register_buffer("horizon", torch.eye(2))

    def forward(self, encoded, decoder, static):
        batch, horizons, stations, _ = decoder.shape
        shape = (batch, horizons, stations, -1)
        return self.net(torch.cat((encoded[:, None].expand(*shape), decoder,
                                   static[None, None].expand(*shape),
                                   self.horizon[None, :, None].expand(*shape)), dim=-1))


class GRU(nn.Module):
    def __init__(self, features: tuple[int, int, int], hidden: int):
        super().__init__()
        history, decoder, static = features
        self.encoder = nn.GRU(history, hidden, batch_first=True)
        self.head = ForecastHead(hidden, decoder, static)

    def forward(self, history, decoder, static):
        batch, steps, stations, channels = history.shape
        sequences = history.transpose(1, 2).reshape(batch * stations, steps, channels)
        _, hidden = self.encoder(sequences)
        return self.head(hidden[-1].reshape(batch, stations, -1), decoder, static)


class CausalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.padding = 2 * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation, padding=self.padding)

    def forward(self, values):
        return values + F.gelu(self.conv(values)[..., :-self.padding])


class TCN(nn.Module):
    """Shared-station dilated causal convolution, receptive field 31."""

    def __init__(self, features: tuple[int, int, int], hidden: int):
        super().__init__()
        history, decoder, static = features
        self.project = nn.Linear(history, hidden)
        self.temporal = nn.Sequential(*(CausalBlock(hidden, d) for d in (1, 2, 4, 8)))
        self.head = ForecastHead(hidden, decoder, static)

    def forward(self, history, decoder, static):
        batch, steps, stations, _ = history.shape
        sequences = self.project(history).permute(0, 2, 3, 1).reshape(batch * stations, -1, steps)
        encoded = self.temporal(sequences)[..., -1].reshape(batch, stations, -1)
        return self.head(encoded, decoder, static)


class STGCN(nn.Module):
    """Temporal–spatial–temporal blocks with one fixed receiving-row support."""

    def __init__(self, features: tuple[int, int, int], hidden: int, support: torch.Tensor):
        super().__init__()
        history, decoder, static = features
        self.register_buffer("support", support)
        self.project = nn.Linear(history, hidden)
        self.temporal_in = nn.ModuleList(CausalBlock(hidden, d) for d in (1, 4))
        self.temporal_out = nn.ModuleList(CausalBlock(hidden, d) for d in (2, 8))
        self.spatial = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(2))
        self.head = ForecastHead(hidden, decoder, static)

    def forward(self, history, decoder, static):
        batch, steps, stations, _ = history.shape
        values = self.project(history).permute(0, 2, 3, 1).reshape(batch * stations, -1, steps)
        for temporal_in, spatial, temporal_out in zip(self.temporal_in, self.spatial, self.temporal_out):
            temporal = temporal_in(values)
            across_nodes = temporal.reshape(batch, stations, -1, steps).permute(0, 3, 1, 2)
            propagated = spatial(self.support @ across_nodes).permute(0, 2, 3, 1).reshape_as(values)
            values = temporal_out(temporal + F.gelu(propagated))
        return self.head(values[..., -1].reshape(batch, stations, -1), decoder, static)
