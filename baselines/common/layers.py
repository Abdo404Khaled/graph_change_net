"""Layers shared by the convolutional baselines."""
from __future__ import annotations

import torch
import torch.nn as nn


class LongTemporalConv(nn.Conv2d):
    """A ``1 x K`` convolution from one map, computed with an FFT.

    Same parameters, initialisation and output as ``nn.Conv2d(1, filters, (1, K))``. A filter of
    half a second has 2,000 taps at 4 kHz, which the direct sum makes very slow.

    Parameters
    ----------
    filters, kernel : int
        Output maps and filter length in samples.
    same : bool
        Zero-pad so that the output keeps the input's length, as ``padding="same"`` does.
    bias : bool
        Add a bias.
    """

    def __init__(self, filters: int, kernel: int, same: bool, bias: bool):
        super().__init__(1, filters, (1, kernel), bias=bias)
        self.same = same

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Filter every channel in time.

        Parameters
        ----------
        x : torch.Tensor
            ``[B, 1, C, samples]``.

        Returns
        -------
        torch.Tensor
            ``[B, filters, C, samples]``, or ``samples - K + 1`` without padding.
        """
        kernel, samples = self.weight.shape[-1], x.shape[-1]
        with torch.autocast(x.device.type, enabled=False):
            size = samples + kernel - 1
            taps = torch.fft.rfft(self.weight.float().flip(-1), size).squeeze(1)
            out = torch.fft.irfft(torch.fft.rfft(x.float(), size) * taps, size)
        first = kernel - 1 - (kernel - 1) // 2 if self.same else kernel - 1
        length = samples if self.same else samples - kernel + 1
        out = out[..., first:first + length]
        return out if self.bias is None else out + self.bias.view(1, -1, 1, 1)
