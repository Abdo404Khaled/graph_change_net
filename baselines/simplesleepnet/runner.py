from __future__ import annotations

from pathlib import Path

from baselines.common.networks import run_network
from baselines.simplesleepnet.model import SimpleSleepNet


def run(spec: dict, settings: dict, out_dir: Path, quick: bool) -> dict:
    """Train and score SimpleSleepNet in our unified configuration.

    Parameters
    ----------
    spec : dict
        Contents of ``ours.yaml``.
    settings : dict
        Contents of ``baselines/settings.yaml``.
    out_dir : Path
        Output folder.
    quick : bool
        Smoke test.

    Returns
    -------
    dict
        Scores and parameter count.
    """
    return run_network(SimpleSleepNet, spec, settings, out_dir, quick)
