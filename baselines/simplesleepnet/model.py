"""SimpleSleepNet (Guillot et al., IEEE TNSRE 2020) on our runs of epochs.

Written after ``dreem-learning-open`` (commit 39286e2, MIT): ``SimpleSpectrogramEncoder``,
``Attention``, ``AttentionReducer`` and ``ResidualGRUSequenceEncoder`` with the sizes of
``scripts/base_experiments/simple_sleep_net/net.json``. The spectrogram is computed from our
signal at its own rate, over the band our filter keeps, instead of from a 100 Hz copy.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualGRU(nn.Module):
    """A bidirectional GRU averaged with a linear map of its input.

    Parameters
    ----------
    size, cells : int
        Input width and GRU width per direction.
    dropout : float
        Dropout of the output.
    """

    def __init__(self, size: int, cells: int, dropout: float):
        super().__init__()
        self.shortcut = nn.Linear(size, 2 * cells)
        self.gru = nn.GRU(size, cells, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Read a sequence.

        Parameters
        ----------
        x : torch.Tensor
            ``[B, S, size]``.

        Returns
        -------
        torch.Tensor
            ``[B, S, 2 * cells]``.
        """
        return self.dropout((self.shortcut(x) + self.gru(x)[0]) / 2)


class SimpleSleepNet(nn.Module):
    """Log spectrogram, learned filter bank and channel mixing, two levels of recurrence.

    Parameters
    ----------
    n_channels, n_samples, n_classes : int
        Input and output sizes.
    sampling_rate : float
        Hz.
    window_s, hop_s : float
        Spectrogram window and hop in seconds.
    fft_s : float
        FFT length in seconds (2.56 in the released code: 256 points at 100 Hz).
    band : list of float
        Lowest and highest frequency kept, in Hz.
    bands : int
        Width of the learned filter bank.
    cells : int
        GRU width per direction, at both levels.
    attention : int
        Width of the attention that pools an epoch.
    layers : int
        Residual GRU layers over the epochs.
    dropout : float
        Dropout.
    """

    def __init__(self, n_channels: int, n_samples: int, sampling_rate: float, n_classes: int,
                 window_s: float, hop_s: float, fft_s: float, band: list, bands: int, cells: int,
                 attention: int, layers: int, dropout: float):
        super().__init__()
        self.size, self.hop = round(fft_s * sampling_rate), round(hop_s * sampling_rate)
        window = torch.zeros(self.size)
        length = round(window_s * sampling_rate)
        first = (self.size - length) // 2
        window[first:first + length] = torch.hann_window(length)
        frequency = torch.fft.rfftfreq(self.size, 1 / sampling_rate)
        self.register_buffer("window", window, persistent=False)
        self.register_buffer("kept", (frequency >= band[0]) & (frequency <= band[1]),
                             persistent=False)
        n_bins = int(self.kept.sum())
        self.norm = nn.BatchNorm1d(n_channels * n_bins, affine=False)
        self.filter_bank = nn.Linear(n_bins, bands)
        self.mix = nn.Linear(n_channels, n_channels)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(bands * n_channels, cells, bidirectional=True, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(2 * cells, attention), nn.Tanh(),
                                       nn.Linear(attention, 1, bias=False))
        self.sequence = nn.Sequential(*[ResidualGRU(2 * cells, cells, dropout)
                                        for _ in range(layers)])
        self.classifier = nn.Linear(2 * cells, n_classes)

    def spectrogram(self, x: torch.Tensor) -> torch.Tensor:
        """Standardised log power.

        Parameters
        ----------
        x : torch.Tensor
            ``[N, C, samples]``.

        Returns
        -------
        torch.Tensor
            ``[N, frames, C, bins]``. The mean and deviation of every channel and bin are running
            statistics of the training epochs.
        """
        with torch.autocast(x.device.type, enabled=False):
            spectrum = torch.stft(x.float().flatten(0, 1), self.size, self.hop, window=self.window,
                                  center=False, return_complex=True)
            power = torch.view_as_real(spectrum[:, self.kept]).square().sum(-1)
            power = power.clamp(min=1e-20).log10().view(*x.shape[:2], *power.shape[1:])
            return self.norm(power.flatten(1, 2)).view_as(power).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Stage logits of every epoch of every run.

        Parameters
        ----------
        x : torch.Tensor
            ``[B, S, C, samples]``.

        Returns
        -------
        torch.Tensor
            ``[B, S, n_classes]``.
        """
        batch, steps = x.shape[:2]
        maps = self.filter_bank(self.spectrogram(x.flatten(0, 1)))
        maps = self.dropout(self.mix(maps.transpose(2, 3)).flatten(2))
        states = self.dropout(self.gru(maps)[0])
        epochs = (self.attention(states).softmax(1) * states).sum(1).view(batch, steps, -1)
        return self.classifier(self.sequence(epochs))
