"""Runner shared by the baselines that are one network in our unified configuration."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn

import data
from baselines.common.ours import run_ours
from baselines.common.reference import load_reference_config


def run_network(build: Callable[..., nn.Module], spec: dict, settings: dict, out_dir: Path,
                quick: bool) -> dict:
    """Build a network for the reference data, train it with our trainer and score it.

    Parameters
    ----------
    build : callable
        ``(n_channels, n_samples, sampling_rate, n_classes, **spec["network"])`` to a network that
        maps ``[B, C, samples]`` or ``[B, S, C, samples]`` to logits and has a ``classifier``.
    spec : dict
        Contents of ``ours.yaml``: ``seed``, ``network`` and ``overrides``.
    settings : dict
        Contents of ``baselines/settings.yaml``.
    out_dir : Path
        Output folder.
    quick : bool
        Smoke test.

    Returns
    -------
    dict
        The scores of :func:`baselines.common.ours.run_ours`.
    """
    cfg = load_reference_config(Path(settings["reference_run"]))
    channels, _ = data.load_montage(cfg)
    torch.manual_seed(spec["seed"])
    network = build(len(channels), int(round(cfg.data.window_s * cfg.data.sfreq)), cfg.data.sfreq,
                    len(cfg.data.stages), **spec["network"])
    return run_ours(network, settings, spec["overrides"], out_dir, quick)
