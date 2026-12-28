"""ShallowFBCSPNet (Schirrmeister et al., Hum. Brain Mapp. 2017), sized in seconds."""
from __future__ import annotations

import torch
import torch.nn as nn

from baselines.common.layers import LongTemporalConv


class ShallowConvNet(nn.Module):
    """Temporal and spatial filters followed by log band power, as filter-bank CSP computes it.

    Parameters
    ----------
    n_channels, n_samples, n_classes : int
        Input and output sizes.
    sampling_rate : float
        Hz.
    filters : int
        Temporal and spatial filters (40 in the paper).
    temporal_s, pool_s, stride_s : float
        Temporal filter, pooling window and pooling stride in seconds (25, 75 and 15 samples at
        250 Hz in the paper).
    dropout : float
        Dropout before the classifier.
    """

    def __init__(self, n_channels: int, n_samples: int, sampling_rate: float, n_classes: int,
                 filters: int, temporal_s: float, pool_s: float, stride_s: float, dropout: float):
        super().__init__()
        self.convolution = nn.Sequential(
            LongTemporalConv(filters, round(temporal_s * sampling_rate), same=False, bias=True),
            nn.Conv2d(filters, filters, (n_channels, 1), bias=False), nn.BatchNorm2d(filters))
        self.pool = nn.AvgPool2d((1, round(pool_s * sampling_rate)),
                                 (1, max(1, round(stride_s * sampling_rate))))
        self.dropout = nn.Dropout(dropout)
        length = n_samples - round(temporal_s * sampling_rate) + 1
        steps = (length - round(pool_s * sampling_rate)) // max(1, round(stride_s * sampling_rate))
        self.classifier = nn.Linear(filters * (steps + 1), n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class logits of every window.

        Parameters
        ----------
        x : torch.Tensor
            ``[..., C, samples]``.

        Returns
        -------
        torch.Tensor
            ``[..., n_classes]``.
        """
        lead = x.shape[:-2]
        power = self.pool(self.convolution(x.reshape(-1, 1, *x.shape[-2:])).square())
        return self.classifier(self.dropout(power.clamp(min=1e-6).log().flatten(1))).view(*lead, -1)
