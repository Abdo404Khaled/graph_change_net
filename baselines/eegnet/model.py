"""EEGNet (Lawhern et al., J. Neural Eng. 2018), sized in seconds so it fits any sampling rate."""
from __future__ import annotations

import torch
import torch.nn as nn

from baselines.common.layers import LongTemporalConv


def limit_norm(module: nn.Module, largest: float) -> None:
    """Keep every filter's norm at or below a limit, as the paper's max-norm constraint does.

    Parameters
    ----------
    module : nn.Module
        Layer with a ``weight``; its filters are the first dimension.
    largest : float
        Largest norm.
    """
    def renormalise(layer: nn.Module, _inputs: tuple) -> None:
        with torch.no_grad():
            layer.weight.copy_(torch.renorm(layer.weight, 2, 0, largest))

    module.register_forward_pre_hook(renormalise)


class EEGNet(nn.Module):
    """EEGNet-8,2: temporal filters, a spatial filter per band, a separable convolution.

    The paper gives sizes in samples at 128 Hz; here they are durations, so the first pooling
    always brings the signal to about 32 Hz.

    Parameters
    ----------
    n_channels, n_samples, n_classes : int
        Input and output sizes.
    sampling_rate : float
        Hz.
    temporal_filters, depth, separable_filters : int
        ``F1``, ``D`` and ``F2``.
    temporal_s : float
        Length of the temporal filters in seconds (half a second in the paper).
    reduced_hz : float
        Rate after the first pooling (32 Hz in the paper).
    separable_kernel, second_pool : int
        Sizes at the reduced rate (16 and 8 in the paper).
    dropout : float
        Dropout after both blocks.
    """

    def __init__(self, n_channels: int, n_samples: int, sampling_rate: float, n_classes: int,
                 temporal_filters: int, depth: int, separable_filters: int, temporal_s: float,
                 reduced_hz: float, separable_kernel: int, second_pool: int, dropout: float):
        super().__init__()
        kernel = max(3, round(temporal_s * sampling_rate))
        pool = max(1, round(sampling_rate / reduced_hz))
        spatial = nn.Conv2d(temporal_filters, temporal_filters * depth, (n_channels, 1),
                            groups=temporal_filters, bias=False)
        limit_norm(spatial, 1.0)
        width = temporal_filters * depth
        self.features = nn.Sequential(
            LongTemporalConv(temporal_filters, kernel, same=True, bias=False),
            nn.BatchNorm2d(temporal_filters), spatial, nn.BatchNorm2d(width), nn.ELU(),
            nn.AvgPool2d((1, pool)), nn.Dropout(dropout),
            nn.Conv2d(width, width, (1, separable_kernel), padding="same", groups=width,
                      bias=False),
            nn.Conv2d(width, separable_filters, 1, bias=False), nn.BatchNorm2d(separable_filters),
            nn.ELU(), nn.AvgPool2d((1, second_pool)), nn.Dropout(dropout), nn.Flatten())
        self.features.eval()
        with torch.no_grad():
            size = self.features(torch.zeros(1, 1, n_channels, n_samples)).shape[1]
        self.features.train()
        self.classifier = nn.Linear(size, n_classes)
        limit_norm(self.classifier, 0.25)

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
        return self.classifier(self.features(x.reshape(-1, 1, *x.shape[-2:]))).view(*lead, -1)
